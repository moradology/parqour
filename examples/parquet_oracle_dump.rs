//! Dump schema metadata, native column values, and null validity from a Parquet file
//! as JSON for independent PyArrow / Apache `parquet-testing` reference comparison (`#1021`).

use std::env;
use std::error::Error;
use std::fs;
use std::process;

use mini_parquet::{DecodeOptions, LogicalType, ParquetFile, PhysicalType, TypedValues, Unbounded};
use serde_json::{Map, Value, json};

fn float_to_json(v: f64) -> Value {
    if v.is_nan() {
        json!({ "__float__": "NaN" })
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            json!({ "__float__": "Inf" })
        } else {
            json!({ "__float__": "-Inf" })
        }
    } else {
        json!(v)
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn logical_type_label(lt: Option<&LogicalType>) -> Value {
    match lt {
        None => Value::Null,
        Some(other) => Value::String(format!("{other:?}")),
    }
}

fn physical_type_label(pt: PhysicalType) -> &'static str {
    match pt {
        PhysicalType::Boolean => "BOOLEAN",
        PhysicalType::Int32 => "INT32",
        PhysicalType::Int64 => "INT64",
        PhysicalType::Int96 => "INT96",
        PhysicalType::Float => "FLOAT",
        PhysicalType::Double => "DOUBLE",
        PhysicalType::ByteArray => "BYTE_ARRAY",
        PhysicalType::FixedLenByteArray => "FIXED_LEN_BYTE_ARRAY",
    }
}

fn is_unsigned_int(lt: Option<&LogicalType>, expected_bits: i8) -> bool {
    matches!(
        lt,
        Some(LogicalType::Integer {
            bit_width,
            is_signed: false
        }) if *bit_width == expected_bits
    )
}

fn is_string_logical(lt: Option<&LogicalType>) -> bool {
    matches!(lt, Some(LogicalType::String))
}

fn dump_parquet_file(path: &str) -> Result<Value, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let file = ParquetFile::from_slice(&bytes)?;
    let meta = file.metadata();

    let mut scalar_leaves = Vec::new();
    let mut skipped_columns = Vec::new();
    for leaf in meta.leaves() {
        if leaf.is_repeated() {
            continue;
        }
        if leaf.physical_type() == PhysicalType::Int96 {
            skipped_columns.push(json!({
                "name": leaf.path().join("."),
                "physical_type": physical_type_label(leaf.physical_type()),
                "reason": "INT96 is unsupported by mini-parquet",
            }));
            continue;
        }
        scalar_leaves.push(leaf);
    }

    let initial_cap = meta.num_rows().min(4096) as usize;
    let mut column_values: Vec<Vec<Value>> = scalar_leaves
        .iter()
        .map(|_| Vec::with_capacity(initial_cap))
        .collect();
    let leaf_indices: Vec<usize> = scalar_leaves.iter().map(|l| l.leaf_index()).collect();

    for rg_idx in 0..file.num_row_groups() {
        let mut decoded_rg = file
            .plan(rg_idx, &leaf_indices)?
            .admit(&Unbounded)?
            .decode_file_bytes(&bytes, &DecodeOptions::default())?;
        for (col_idx, leaf) in scalar_leaves.iter().enumerate() {
            let decoded = decoded_rg.take(leaf.leaf_index()).ok_or_else(|| {
                format!(
                    "missing decoded column '{}' in row group {rg_idx}",
                    leaf.path().join(".")
                )
            })?;
            let out = &mut column_values[col_idx];
            let unsigned_i64 = is_unsigned_int(leaf.logical_type().as_ref(), 64);
            let unsigned_i32 = is_unsigned_int(leaf.logical_type().as_ref(), 32);
            let as_utf8 = is_string_logical(leaf.logical_type().as_ref());

            let max_def = decoded.levels().max_def_level();
            let present: Vec<bool> = match decoded.levels().def_levels() {
                Some(def) => def.iter().map(|&d| d == max_def).collect(),
                None => vec![true; decoded.num_slots()],
            };
            let mut val_idx = 0usize;
            for is_present in present {
                if !is_present {
                    out.push(Value::Null);
                    continue;
                }
                let val = match decoded.values() {
                    TypedValues::Boolean(vs) => json!(vs[val_idx]),
                    TypedValues::Int32(vs) => {
                        if unsigned_i32 {
                            json!(vs[val_idx] as u32)
                        } else {
                            json!(vs[val_idx])
                        }
                    }
                    TypedValues::Int64(vs) => {
                        if unsigned_i64 {
                            json!(vs[val_idx] as u64)
                        } else {
                            json!(vs[val_idx])
                        }
                    }
                    TypedValues::Float(vs) => float_to_json(f64::from(vs[val_idx])),
                    TypedValues::Double(vs) => float_to_json(vs[val_idx]),
                    TypedValues::ByteArray(vs) => {
                        if as_utf8 {
                            match std::str::from_utf8(&vs[val_idx]) {
                                Ok(s) => Value::String(s.to_string()),
                                Err(_) => json!({ "__bytes_hex__": hex_encode(&vs[val_idx]) }),
                            }
                        } else {
                            json!({ "__bytes_hex__": hex_encode(&vs[val_idx]) })
                        }
                    }
                    other => return Err(format!("unsupported value type {other:?}").into()),
                };
                val_idx += 1;
                out.push(val);
            }
        }
    }

    let mut cols_json = Vec::with_capacity(scalar_leaves.len());
    for (leaf, values) in scalar_leaves.iter().zip(column_values) {
        let mut obj = Map::new();
        obj.insert("name".into(), Value::String(leaf.path().join(".")));
        obj.insert("path".into(), json!(leaf.path()));
        obj.insert(
            "physical_type".into(),
            Value::String(physical_type_label(leaf.physical_type()).to_string()),
        );
        obj.insert(
            "logical_type".into(),
            logical_type_label(leaf.logical_type().as_ref()),
        );
        obj.insert("max_def_level".into(), json!(leaf.max_def_level()));
        obj.insert("max_rep_level".into(), json!(leaf.max_rep_level()));
        obj.insert("values".into(), Value::Array(values));
        cols_json.push(Value::Object(obj));
    }

    Ok(json!({
        "path": path,
        "num_rows": meta.num_rows(),
        "num_row_groups": file.num_row_groups(),
        "columns": cols_json,
        "skipped_columns": skipped_columns,
    }))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: parquet_oracle_dump <file.parquet> [more.parquet...]");
        process::exit(2);
    }

    let mut results = Vec::with_capacity(args.len());
    for path in &args {
        match dump_parquet_file(path) {
            Ok(v) => results.push(v),
            Err(err) => {
                eprintln!("error reading {path}: {err}");
                process::exit(1);
            }
        }
    }

    let output = if results.len() == 1 {
        results.remove(0)
    } else {
        Value::Array(results)
    };
    println!("{output}");
}
