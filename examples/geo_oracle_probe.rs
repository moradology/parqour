//! GeoParquet probe for the GeoPandas/GDAL differential oracle (`tests/oracle/geo_oracle.py`).
//!
//! Usage: `geo_oracle_probe [--column NAME] [--query W,S,E,N]... FILE`
//!
//! Prints one JSON document describing the spatial metadata, per-row-group bounds, the
//! row groups pruned for each query, and the envelope of every WKB geometry value.

#![forbid(unsafe_code)]

use std::{env, error::Error, fs, process::ExitCode};

use mini_parquet::{
    DecodeOptions, ParquetFile, TypedValues, Unbounded,
    geoparquet::{GeoCrsState, GeoParquetSpatialIndex, SpatialBoundEvidence},
    wkb::wkb_summary,
};
use serde_json::{Value, json};

fn evidence(e: SpatialBoundEvidence) -> Value {
    match e {
        SpatialBoundEvidence::Empty => json!("empty"),
        SpatialBoundEvidence::Unknown => json!("unknown"),
        SpatialBoundEvidence::KnownOuterBound(b) => json!(b),
    }
}

fn crs_state(state: Option<&GeoCrsState>) -> Value {
    match state {
        None => json!({"state": "absent"}),
        Some(GeoCrsState::DefaultCrs84) => json!({"state": "default_crs84"}),
        Some(GeoCrsState::Unknown) => json!({"state": "unknown"}),
        Some(GeoCrsState::Declared(c)) => json!({
            "state": "declared", "authority": c.authority(), "code": c.code(),
            "code_str": c.code_str(), "name": c.name(), "wgs84": c.is_wgs84(),
        }),
    }
}

/// Envelope of every non-null WKB value in each row group (`null` for empty geometries).
fn envelopes(file: &ParquetFile, bytes: &[u8], column: &str) -> Value {
    let meta = file.metadata();
    let Some(leaf) = meta.leaf_by_path(&[column]) else {
        return json!({"error": "geometry column is not a flat leaf"});
    };
    let index = leaf.leaf_index();
    let mut groups = Vec::new();
    for rg in 0..meta.row_groups().len() {
        let decoded = file
            .plan(rg, &[index])
            .and_then(|p| p.admit(&Unbounded))
            .and_then(|p| p.decode_file_bytes(bytes, &DecodeOptions::default()));
        let group = match decoded {
            Ok(g) => g,
            Err(e) => {
                groups.push(json!({"error": e.to_string()}));
                continue;
            }
        };
        let Some(TypedValues::ByteArray(values)) = group.column(index).map(|c| c.values()) else {
            groups.push(json!({"error": "geometry leaf is not BYTE_ARRAY"}));
            continue;
        };
        let items: Vec<Value> = values
            .iter()
            .map(|v| match wkb_summary(v) {
                Ok(s) => match s.bounds {
                    Some(b) => json!({
                        "bounds": [b.xmin, b.ymin, b.xmax, b.ymax],
                        "z": b.zmin.zip(b.zmax), "m": b.mmin.zip(b.mmax),
                        "types": s.geospatial_types,
                    }),
                    None => json!({"bounds": null, "types": s.geospatial_types}),
                },
                Err(e) => json!({"error": e.to_string()}),
            })
            .collect();
        groups.push(json!(items));
    }
    json!(groups)
}

fn probe(
    bytes: &[u8],
    column: Option<&str>,
    queries: &[[f64; 4]],
) -> Result<Value, Box<dyn Error>> {
    let file = ParquetFile::from_slice(bytes)?;
    let meta = file.metadata();
    let index = match column {
        Some(c) => GeoParquetSpatialIndex::for_column(meta, c)?,
        None => GeoParquetSpatialIndex::from_meta(meta)?,
    };
    let col = index.geo_meta().and_then(|g| g.column(index.column_name()));
    let bounds = index.row_group_bounds();
    let pruned: Vec<Value> = queries
        .iter()
        .map(|&q| {
            let rgs: Vec<usize> = (0..bounds.len())
                .filter(|&i| index.can_prune_row_group(i, q))
                .collect();
            json!({"query": q, "pruned_rgs": rgs, "file_pruned": index.can_prune_file(q)})
        })
        .collect();
    let wkb = col.is_some_and(|c| c.encoding() == "WKB");
    Ok(json!({
        "primary_column": index.primary_column(),
        "column": index.column_name(),
        "columns": index.geo_meta().map(|g| {
            let mut v: Vec<_> = g.columns().keys().cloned().collect();
            v.sort();
            v
        }),
        "encoding": col.map(|c| c.encoding().to_owned()),
        "crs_state": crs_state(index.crs_state()),
        "edges": col.map(|c| format!("{:?}", c.edges())),
        "geometry_types": col.map(|c| c.geometry_types().to_vec()),
        "declared_bbox": col.and_then(|c| c.bbox()),
        "has_bbox_cols": index.bbox_cols().is_some(),
        "num_row_groups": bounds.len(),
        "rg_bounds": bounds.iter().map(|&b| evidence(b)).collect::<Vec<_>>(),
        "file_bounds": evidence(index.file_bounds()),
        "queries": pruned,
        "envelopes": if wkb { envelopes(&file, bytes, index.column_name()) } else { Value::Null },
    }))
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let (mut path, mut column, mut queries) = (None, None, Vec::new());
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--column" => column = Some(args.next().ok_or("missing --column value")?),
            "--query" => {
                let text = args.next().ok_or("missing --query value")?;
                let v: Vec<f64> = text.split(',').map(str::parse).collect::<Result<_, _>>()?;
                queries.push(<[f64; 4]>::try_from(v).map_err(|_| "query needs W,S,E,N")?);
            }
            flag if flag.starts_with('-') => return Err(format!("invalid option {flag}").into()),
            _ => path = Some(arg),
        }
    }
    let path = path.ok_or("usage: geo_oracle_probe [--column NAME] [--query W,S,E,N]... FILE")?;
    let doc = probe(&fs::read(&path)?, column.as_deref(), &queries)
        .map_err(|e| format!("{path}: {e}"))?;
    println!("{doc}");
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
