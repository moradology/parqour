//! Lossless per-row-group, per-leaf JSON oracle (schema version 2).
//! Level arrays contain one entry per slot, including implicit zero levels.
//! Values are packed: only slots at the maximum definition level consume a value.

use std::{env, error::Error, fs, process::ExitCode};

use mini_parquet::{
    DecodeOptions, LeafColumn, ParquetError, ParquetFile, TypedValues, Unbounded, Unsupported,
};
use serde_json::{Value, json};

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn encode_values(leaf: &LeafColumn, values: &TypedValues) -> Result<Value, ParquetError> {
    Ok(match values {
        TypedValues::Boolean(v) => json!(v),
        TypedValues::Int32(v) if leaf.is_unsigned_int() => {
            v.iter().map(|&x| json!(x as u32)).collect()
        }
        TypedValues::Int64(v) if leaf.is_unsigned_int() => {
            v.iter().map(|&x| json!(x as u64)).collect()
        }
        TypedValues::Int32(v) => json!(v),
        TypedValues::Int64(v) => json!(v),
        TypedValues::Int96(v) => v
            .iter()
            .map(|x| json!({"int96_hex": hex_encode(x)}))
            .collect(),
        TypedValues::Float(v) => v.iter().map(|x| json!({"f32_bits": x.to_bits()})).collect(),
        TypedValues::Double(v) => v.iter().map(|x| json!({"f64_bits": x.to_bits()})).collect(),
        TypedValues::ByteArray(v) => v
            .iter()
            .map(|x| {
                if leaf.is_string()
                    && let Ok(s) = std::str::from_utf8(x)
                {
                    return json!(s);
                }
                json!({"bytes_hex": hex_encode(x)})
            })
            .collect(),
        _ => return Err(Unsupported::Type(leaf.physical_type().to_string()).into()),
    })
}

fn dump_leaf(file: &ParquetFile, bytes: &[u8], rg: usize, leaf: &LeafColumn) -> Value {
    let index = leaf.leaf_index();
    let decode = || {
        let plan = file.plan(rg, &[index]).map_err(|e| ("plan", e))?;
        let admitted = plan.admit(&Unbounded).map_err(|e| ("admit", e))?;
        let group = admitted
            .decode_file_bytes(bytes, &DecodeOptions::default())
            .map_err(|e| ("decode", e))?;
        let col = group.column(index).ok_or_else(|| {
            (
                "decode",
                ParquetError::InvalidInput("missing planned leaf".into()),
            )
        })?;
        let levels = col.levels();
        let explicit = |levels: Option<&[u16]>| match levels {
            Some(v) => json!(v),
            None => json!(vec![0u16; col.num_slots()]),
        };
        Ok(json!({
            "leaf_index": index, "path": leaf.path(), "ok": true,
            "max_def_level": levels.max_def_level(), "max_rep_level": levels.max_rep_level(),
            "def_levels": explicit(levels.def_levels()), "rep_levels": explicit(levels.rep_levels()),
            "values": encode_values(leaf, col.values()).map_err(|e| ("serialize", e))?,
        }))
    };
    decode().unwrap_or_else(|(stage, e): (&str, ParquetError)| {
        json!({
            "leaf_index": index, "path": leaf.path(), "ok": false,
            "stage": e.stage().map_or_else(|| stage.to_owned(), |s| s.to_string()),
            "error_kind": format!("{:?}", e.kind()), "error": e.to_string(),
        })
    })
}

enum Projection {
    Index(usize),
    Path(String),
}

fn dump(bytes: &[u8], projection: Option<&Projection>) -> Result<Value, Box<dyn Error>> {
    let file = match ParquetFile::from_slice(bytes) {
        Ok(file) => file,
        Err(e) => {
            return Ok(json!({
                "schema_version": 2, "ok": false, "stage": "footer",
                "error_kind": format!("{:?}", e.kind()), "error": e.to_string(),
            }));
        }
    };
    let meta = file.metadata();
    let all = meta.leaves();
    let selected = match projection {
        None => all,
        Some(projection) => {
            let index = match projection {
                Projection::Index(i) => *i,
                Projection::Path(s) => file.leaf_index(&s.split('/').collect::<Vec<_>>())?,
            };
            std::slice::from_ref(
                all.get(index)
                    .ok_or_else(|| format!("unknown leaf index {index}"))?,
            )
        }
    };
    let leaves: Vec<_> = selected.iter().map(|l| json!({
        "leaf_index": l.leaf_index(), "path": l.path(), "physical_type": l.physical_type().to_string(),
        "decimal_params": l.decimal_params().map(|d| (d.precision, d.scale)), "type_length": l.type_length(), "logical_type": l.logical_type().map(|t| format!("{t:?}")),
        "converted_type": l.converted_type(), "max_def_level": l.max_def_level(), "max_rep_level": l.max_rep_level(),
    })).collect();
    let row_groups: Vec<_> = meta.row_groups().iter().enumerate().map(|(i, rg)| json!({
        "rg_index": i, "num_rows": rg.num_rows(),
        "leaves": selected.iter().map(|l| dump_leaf(&file, bytes, i, l)).collect::<Vec<_>>(),
    })).collect();
    Ok(json!({
        "schema_version": 2, "created_by": meta.created_by(), "num_rows": meta.num_rows(), "num_row_groups": row_groups.len(),
        "leaves": leaves, "row_groups": row_groups,
    }))
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let mut paths = Vec::new();
    let mut projection = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" if args.next().as_deref() == Some("v2") => (),
            "--leaf" | "--path" => {
                if projection.is_some() {
                    return Err("specify a single projection".into());
                }
                let value = args.next().ok_or("missing projection argument")?;
                projection = Some(if arg == "--leaf" {
                    Projection::Index(value.parse()?)
                } else {
                    Projection::Path(value)
                });
            }
            "--" => {
                paths.extend(args);
                break;
            }
            flag if flag.starts_with('-') => return Err(format!("invalid option {flag}").into()),
            _ => paths.push(arg),
        }
    }
    if paths.is_empty() {
        return Err(
            "usage: parquet_oracle_dump [--mode v2] [--leaf INDEX | --path SEG/SEG] FILE...".into(),
        );
    }
    let mut results = Vec::new();
    for path in paths {
        results.push(
            dump(&fs::read(&path)?, projection.as_ref()).map_err(|e| format!("{path}: {e}"))?,
        );
    }
    let output = if results.len() == 1 {
        results.remove(0)
    } else {
        Value::Array(results)
    };
    println!("{output}");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
#[path = "../src/test_support/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_projection() {
        let doc = dump(
            include_bytes!("../tests/fixtures/repeated_projection.parquet"),
            Some(&Projection::Path("values/list/element".into())),
        )
        .unwrap();
        assert_eq!(doc["leaves"].as_array().unwrap().len(), 1);
        let leaf = &doc["row_groups"][0]["leaves"][0];
        assert_eq!(leaf["path"], json!(["values", "list", "element"]));
        assert_eq!(leaf["def_levels"], json!([3, 3, 0, 1, 3]));
        assert_eq!(leaf["rep_levels"], json!([0, 1, 0, 0, 0]));
        assert_eq!(leaf["values"], json!([12, 13, 19]));
    }

    #[test]
    fn one_bad_chunk_preserves_sibling_results() {
        let mut bytes = include_bytes!("../tests/fixtures/repeated_projection.parquet").to_vec();
        let file = ParquetFile::from_slice(&bytes).unwrap();
        let plan = file.plan(0, &[1]).unwrap();
        let chunk = plan.ranges().next().unwrap();
        bytes[chunk.start() as usize] = 0; // Empty Thrift page header.
        let doc = dump(&bytes, None).unwrap();
        let leaves = doc["row_groups"][0]["leaves"].as_array().unwrap();
        assert_eq!(leaves.len(), 3);
        assert_eq!(leaves[0]["ok"], true);
        assert_eq!(leaves[1]["leaf_index"], 1);
        assert_eq!(leaves[1]["path"], json!(["scalar"]));
        assert_eq!(leaves[1]["ok"], false);
        assert_eq!(leaves[1]["error_kind"], "Corrupt");
        assert_eq!(leaves[1]["stage"], "page header");
        assert!(!leaves[1]["error"].as_str().unwrap().is_empty());
        assert_eq!(leaves[2]["ok"], true);
    }

    #[test]
    fn signed_zeros_at_literal_dot_path() {
        use super::common::writer::{Column, ColumnData, Values, WriterOptions, write_parquet};
        let col = Column::new("a.b", ColumnData::Double(Values::Required(vec![-0.0, 0.0])));
        let bytes = write_parquet(&[col], &WriterOptions::default()).unwrap();
        let doc = dump(&bytes, Some(&Projection::Path("a.b".into()))).unwrap();
        let leaf = &doc["row_groups"][0]["leaves"][0];
        assert_eq!(leaf["path"], json!(["a.b"]));
        assert_eq!(
            leaf["values"],
            json!([{"f64_bits": 1u64 << 63}, {"f64_bits": 0}])
        );
    }
}
