//! Differential and specification oracle for GeoParquet 1.1 legacy `"geo"`
//! metadata parsing: `columns.<col>.edges` and 2D/3D `columns.<col>.bbox` /
//! `z_range` consistency.
//!
//! Reference specification: GeoParquet v1.1.0 JSON Schema
//! (<https://geoparquet.org/releases/v1.1.0/schema.json>) and RFC 7946 §5:
//! - `edges` is optional (default `"planar"`); when present it must be the
//!   exact lowercase string `"planar"` or `"spherical"`. Any other value is
//!   invalid metadata and must never silently fall back to `Edges::Planar`
//!   (which would enable unsound planar covering-bbox pruning on geodesic
//!   edges).
//! - `bbox` is an array of 4 (`[xmin, ymin, xmax, ymax]`) or 6
//!   (`[xmin, ymin, zmin, xmax, ymax, zmax]`) finite numbers with
//!   `ymin <= ymax` and (for 6-element bboxes) `zmin <= zmax`. `bbox()` and
//!   `z_range()` must be validated together so neither returns a partial or
//!   inverted extent from a malformed array.
//!
//! Deterministic seed: `202612130312`.
#![cfg(feature = "geoparquet")]

#[path = "../src/test_support/mod.rs"]
mod common;

use common::writer::{Column, GeoParquetSpec, WriterOptions, encode_wkb_point, write_parquet};
use parqour::geoparquet::{
    Edges, GeoParquetSpatialIndex, SpatialBoundEvidence, parse_geo_metadata,
};
use parqour::{ErrorKind, FileMetaData, ParquetError, ParquetFile, Stage};
use serde_json::{Value, json};

const SEED: u64 = 202612130312;

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    /// Generate an exact dyadic decimal (`k / 8.0`) in `[lo, hi]` so JSON
    /// serialization/deserialization round-trips bit-identically without
    /// `serde_json/float_roundtrip`.
    fn next_exact_coord(&mut self, lo_eighths: i64, hi_eighths: i64) -> f64 {
        let span = (hi_eighths - lo_eighths + 1) as u64;
        let offset = (self.next_u64() % span) as i64;
        (lo_eighths + offset) as f64 * 0.125
    }
}

fn metadata_with_geo_column_fields(extra_fields: &[(&str, Value)]) -> FileMetaData {
    let cols = [
        Column::binary(
            "geometry",
            vec![encode_wkb_point(-60.0, 45.0), encode_wkb_point(60.0, 45.0)],
        ),
        Column::bbox(
            "bbox",
            [[-60.0, 45.0, 60.0, 45.0], [-60.0, 45.0, 60.0, 45.0]],
        ),
    ];
    let spec = GeoParquetSpec::new().with_geometry_types(["LineString"]);
    let mut geo: Value = serde_json::from_str(&spec.to_json_string().unwrap()).unwrap();
    let col = geo["columns"]["geometry"].as_object_mut().unwrap();
    col.remove("bbox");
    for (k, v) in extra_fields {
        col.insert((*k).to_string(), v.clone());
    }
    let options = WriterOptions::default().with_key_value("geo", geo.to_string());
    let bytes = write_parquet(&cols, &options).unwrap();
    ParquetFile::from_slice(&bytes).unwrap().into_metadata()
}

fn minimal_meta_with_geo(geo: &Value) -> FileMetaData {
    let cols = [Column::binary("geometry", vec![encode_wkb_point(1.0, 2.0)])];
    let options = WriterOptions::default().with_key_value("geo", geo.to_string());
    let bytes = write_parquet(&cols, &options).unwrap();
    ParquetFile::from_slice(&bytes).unwrap().into_metadata()
}

/// Focused minimal regression: unrecognized or case-variant `"edges"` in legacy
/// `"geo"` metadata must fail with `Stage::GeoMetadata` instead of silently
/// falling back to `Edges::Planar` and pruning a query that intersects a
/// geodesic arc bowing north of its vertex extrema (`(-60, 45)` to `(60, 45)`
/// reaches ~60.3°N).
#[test]
fn regression_invalid_edges_never_falls_back_to_planar_pruning() {
    let query_on_geodesic_bow = [-10.0, 55.0, 10.0, 62.0];

    // Valid planar: allowed to prune using covering bbox [-60, 45, 60, 45].
    let planar_meta = metadata_with_geo_column_fields(&[("edges", json!("planar"))]);
    let planar_index = GeoParquetSpatialIndex::from_meta(&planar_meta).unwrap();
    assert_eq!(planar_index.primary_meta().unwrap().edges(), Edges::Planar);
    assert!(planar_index.can_prune_row_group(0, query_on_geodesic_bow));

    // Valid spherical: must not prune using vertex-only covering bbox.
    let spherical_meta = metadata_with_geo_column_fields(&[("edges", json!("spherical"))]);
    let spherical_index = GeoParquetSpatialIndex::from_meta(&spherical_meta).unwrap();
    assert_eq!(
        spherical_index.primary_meta().unwrap().edges(),
        Edges::Spherical
    );
    assert_eq!(
        spherical_index.row_group_bounds(),
        &[SpatialBoundEvidence::Unknown]
    );
    assert!(!spherical_index.can_prune_row_group(0, query_on_geodesic_bow));

    // Invalid / non-spec edges values must be rejected, never silently coerced to Planar.
    for invalid in [
        json!("SPHERICAL"),
        json!("vincenty"),
        json!("karney"),
        json!("geodesic"),
        json!(null),
        json!(1),
        json!(true),
    ] {
        let meta = metadata_with_geo_column_fields(&[("edges", invalid.clone())]);
        let err = GeoParquetSpatialIndex::from_meta(&meta).expect_err(&format!(
            "invalid edges {invalid} must fail, not prune as Planar"
        ));
        assert!(
            matches!(
                err,
                ParquetError::Corrupt {
                    stage: Stage::GeoMetadata,
                    ..
                }
            ),
            "expected Stage::GeoMetadata for edges={invalid}, got {err:?}"
        );
        assert_eq!(err.kind(), ErrorKind::Corrupt);
    }
}

/// Focused minimal regression: 3D `bbox` must validate all 6 coordinates and
/// `ymin <= ymax` / `zmin <= zmax` atomically so `bbox()` and `z_range()` never
/// disagree or return inverted extents.
#[test]
fn regression_3d_bbox_rejects_inverted_and_half_valid_z_range() {
    let cases = [
        (
            "inverted zmin > zmax",
            json!([0.0, 0.0, 100.0, 10.0, 10.0, 0.0]),
        ),
        (
            "inverted ymin > ymax (3D)",
            json!([0.0, 20.0, 0.0, 10.0, 10.0, 100.0]),
        ),
        ("inverted ymin > ymax (2D)", json!([0.0, 20.0, 10.0, 10.0])),
        (
            "bad XY with valid Z",
            json!(["bad", 0.0, 0.0, 10.0, 10.0, 100.0]),
        ),
        (
            "valid XY with bad Z",
            json!([0.0, 0.0, "bad", 10.0, 10.0, 100.0]),
        ),
    ];
    for (label, bbox) in cases {
        let geo = json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": [],
                    "bbox": bbox
                }
            }
        });
        let meta = minimal_meta_with_geo(&geo);
        let parsed = parse_geo_metadata(&meta).unwrap().unwrap();
        let col = parsed.primary().unwrap();
        assert_eq!(col.bbox(), None, "{label}: bbox() must be None");
        assert_eq!(col.z_range(), None, "{label}: z_range() must be None");
    }
}

/// Broad deterministic oracle sweeping valid and invalid GeoParquet 1.1
/// `"edges"` values (both curated boundary cases and LCG-generated inputs).
#[test]
fn oracle_geoparquet_edges_validation_and_pruning_safety() {
    let mut rng = Lcg::new(SEED);
    let mut total_checks = 0usize;
    let mut mismatches: Vec<String> = Vec::new();

    // 1. Valid cases: omitted, "planar", "spherical".
    let valid_cases: [(Option<Value>, Edges, bool); 3] = [
        (None, Edges::Planar, true),
        (Some(json!("planar")), Edges::Planar, true),
        (Some(json!("spherical")), Edges::Spherical, false),
    ];
    let bow_query = [-10.0, 55.0, 10.0, 62.0];
    for (edges_val, expected_edges, expected_pruned) in valid_cases {
        total_checks += 1;
        let meta = match edges_val {
            Some(v) => metadata_with_geo_column_fields(&[("edges", v)]),
            None => metadata_with_geo_column_fields(&[]),
        };
        match GeoParquetSpatialIndex::from_meta(&meta) {
            Ok(index) => {
                let got_edges = index.primary_meta().unwrap().edges();
                let got_pruned = index.can_prune_row_group(0, bow_query);
                if got_edges != expected_edges || got_pruned != expected_pruned {
                    mismatches.push(format!(
                        "valid edges mismatch: expected ({expected_edges:?}, pruned={expected_pruned}), got ({got_edges:?}, pruned={got_pruned})"
                    ));
                }
            }
            Err(e) => mismatches.push(format!("valid edges unexpectedly failed: {e:?}")),
        }
    }

    // 2. Curated invalid / non-spec values.
    let mut invalid_values: Vec<Value> = vec![
        json!("SPHERICAL"),
        json!("Spherical"),
        json!("PLANAR"),
        json!("Planar"),
        json!("vincenty"),
        json!("VINCENTY"),
        json!("thomas"),
        json!("andoyer"),
        json!("karney"),
        json!("geodesic"),
        json!("ellipsoidal"),
        json!("great_circle"),
        json!(""),
        json!(" planar"),
        json!("planar "),
        json!(" spherical"),
        json!("spherical "),
        json!("planar\n"),
        json!("spherical\0"),
        json!(null),
        json!(true),
        json!(false),
        json!(0),
        json!(1),
        json!(-1),
        json!(1.5),
        json!([]),
        json!(["spherical"]),
        json!({}),
        json!({"edges": "spherical"}),
    ];

    // 3. 100 deterministic LCG-generated invalid values.
    let alphabet = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- ";
    for i in 0..100 {
        let kind = rng.next_u64() % 4;
        let val = match kind {
            0 => {
                let len = (rng.next_u64() % 14 + 1) as usize;
                let mut s = String::with_capacity(len);
                for _ in 0..len {
                    let idx = (rng.next_u64() as usize) % alphabet.len();
                    s.push(alphabet[idx] as char);
                }
                if s == "planar" || s == "spherical" {
                    s.push('_');
                }
                Value::String(s)
            }
            1 => json!(rng.next_u64() as i64),
            2 => json!([format!("edge_{i}")]),
            _ => json!({ "mode": format!("edge_{i}") }),
        };
        invalid_values.push(val);
    }

    for invalid in invalid_values {
        total_checks += 1;
        let meta = metadata_with_geo_column_fields(&[("edges", invalid.clone())]);
        match parse_geo_metadata(&meta) {
            Err(ParquetError::Corrupt {
                stage: Stage::GeoMetadata,
                ..
            }) => {}
            other => {
                mismatches.push(format!(
                    "invalid edges={invalid} expected Err(Corrupt(GeoMetadata)), got {other:?}"
                ));
            }
        }
    }

    assert!(
        mismatches.is_empty(),
        "edges oracle found {}/{total_checks} mismatches (seed={SEED}):\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Broad deterministic oracle sweeping 2D and 3D `bbox` arrays (valid,
/// antimeridian-crossing, inverted Y/Z, mixed-type, wrong length).
#[test]
fn oracle_geoparquet_bbox_and_z_range_consistency() {
    let mut rng = Lcg::new(SEED ^ 0x9e37_79b9_7f4a_7c15);
    let mut total_checks = 0usize;
    let mut mismatches: Vec<String> = Vec::new();

    let check = |label: String,
                 bbox_val: Value,
                 expected_xy: Option<[f64; 4]>,
                 expected_z: Option<[f64; 2]>,
                 total: &mut usize,
                 mismatches: &mut Vec<String>| {
        *total += 1;
        let geo = json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": [],
                    "bbox": bbox_val
                }
            }
        });
        let meta = minimal_meta_with_geo(&geo);
        let parsed = parse_geo_metadata(&meta).unwrap().unwrap();
        let col = parsed.primary().unwrap();
        if col.bbox() != expected_xy || col.z_range() != expected_z {
            mismatches.push(format!(
                "{label}: expected (bbox={expected_xy:?}, z={expected_z:?}), got (bbox={:?}, z={:?})",
                col.bbox(),
                col.z_range()
            ));
        }
    };

    // 1. 100 valid 2D bboxes (including antimeridian-crossing xmin > xmax).
    for i in 0..100 {
        let xmin = rng.next_exact_coord(-1440, 1440);
        let xmax = rng.next_exact_coord(-1440, 1440);
        let y0 = rng.next_exact_coord(-720, 720);
        let y1 = rng.next_exact_coord(-720, 720);
        let (ymin, ymax) = (y0.min(y1), y0.max(y1));
        check(
            format!("valid_2d_{i}"),
            json!([xmin, ymin, xmax, ymax]),
            Some([xmin, ymin, xmax, ymax]),
            None,
            &mut total_checks,
            &mut mismatches,
        );
    }

    // 2. 100 valid 3D bboxes (including antimeridian-crossing xmin > xmax and equal zmin == zmax).
    for i in 0..100 {
        let xmin = rng.next_exact_coord(-1440, 1440);
        let xmax = rng.next_exact_coord(-1440, 1440);
        let y0 = rng.next_exact_coord(-720, 720);
        let y1 = rng.next_exact_coord(-720, 720);
        let (ymin, ymax) = (y0.min(y1), y0.max(y1));
        let z0 = rng.next_exact_coord(-40_000, 72_000);
        let z1 = if i % 10 == 0 {
            z0
        } else {
            rng.next_exact_coord(-40_000, 72_000)
        };
        let (zmin, zmax) = (z0.min(z1), z0.max(z1));
        check(
            format!("valid_3d_{i}"),
            json!([xmin, ymin, zmin, xmax, ymax, zmax]),
            Some([xmin, ymin, xmax, ymax]),
            Some([zmin, zmax]),
            &mut total_checks,
            &mut mismatches,
        );
    }

    // 3. 50 inverted-Z 3D bboxes (zmin > zmax).
    for i in 0..50 {
        let xmin = rng.next_exact_coord(-1440, 1440);
        let xmax = rng.next_exact_coord(-1440, 1440);
        let y0 = rng.next_exact_coord(-720, 720);
        let y1 = rng.next_exact_coord(-720, 720);
        let (ymin, ymax) = (y0.min(y1), y0.max(y1));
        let lo = rng.next_exact_coord(-8_000, 8_000);
        let hi = lo + rng.next_exact_coord(1, 4_000);
        check(
            format!("inverted_z_{i}"),
            json!([xmin, ymin, hi, xmax, ymax, lo]),
            None,
            None,
            &mut total_checks,
            &mut mismatches,
        );
    }

    // 4. 50 inverted-Y 2D & 3D bboxes (ymin > ymax).
    for i in 0..50 {
        let xmin = rng.next_exact_coord(-1440, 1440);
        let xmax = rng.next_exact_coord(-1440, 1440);
        let lo = rng.next_exact_coord(-640, 320);
        let hi = lo + rng.next_exact_coord(1, 320);
        let val = if i % 2 == 0 {
            json!([xmin, hi, xmax, lo])
        } else {
            json!([xmin, hi, 0.0, xmax, lo, 100.0])
        };
        check(
            format!("inverted_y_{i}"),
            val,
            None,
            None,
            &mut total_checks,
            &mut mismatches,
        );
    }

    // 5. Curated malformed / half-valid / wrong-length bbox values.
    let malformed = [
        ("bad_x_valid_z", json!(["bad", 0.0, 0.0, 10.0, 10.0, 100.0])),
        ("null_y_valid_z", json!([0.0, null, 0.0, 10.0, 10.0, 100.0])),
        (
            "bool_xmax_valid_z",
            json!([0.0, 0.0, 0.0, true, 10.0, 100.0]),
        ),
        (
            "valid_xy_bad_zmin",
            json!([0.0, 0.0, "bad", 10.0, 10.0, 100.0]),
        ),
        (
            "valid_xy_null_zmax",
            json!([0.0, 0.0, 0.0, 10.0, 10.0, null]),
        ),
        (
            "valid_xy_bool_z",
            json!([0.0, 0.0, true, 10.0, 10.0, false]),
        ),
        ("empty_array", json!([])),
        ("len_2", json!([0.0, 0.0])),
        ("len_3", json!([0.0, 0.0, 1.0])),
        ("len_5", json!([0.0, 0.0, 0.0, 1.0, 1.0])),
        ("len_7", json!([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0])),
        ("null_bbox", json!(null)),
        ("string_bbox", json!("0,0,1,1")),
        (
            "object_bbox",
            json!({"xmin": 0, "ymin": 0, "xmax": 1, "ymax": 1}),
        ),
    ];
    for (label, val) in malformed {
        check(
            label.to_string(),
            val,
            None,
            None,
            &mut total_checks,
            &mut mismatches,
        );
    }

    assert!(
        mismatches.is_empty(),
        "bbox/z_range oracle found {}/{total_checks} mismatches (seed={SEED}):\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
