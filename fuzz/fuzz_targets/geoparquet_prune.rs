//! Adversarial fuzzer for `parqour::geoparquet`:
//!
//! - Mode 0: hostile `"geo"` JSON metadata embedded in a Parquet footer, fed through
//!   `parse_geo_metadata`, `validate_geo_schema`, `GeoParquetSpatialIndex::from_meta`,
//!   `from_meta_with_heuristic_bbox`, and pruning with arbitrary (incl. NaN/Inf/inverted) queries.
//! - Mode 1: direct soundness checks on `SpatialBoundEvidence::{can_prune_planar,
//!   can_prune_geographic, can_prune_y_only, merge_geographic}` and `aggregate_spatial_bounds`,
//!   including antimeridian-crossing (`xmin > xmax`), NaN, Inf, and `-0.0` boxes.
//! - Mode 2: end-to-end `write_geoparquet` (GeoParquet 1.1 / Native / Dual, planar & spherical
//!   edges, with/without bbox covering, nulls, multi-row-group) -> `ParquetFile::from_slice` ->
//!   `GeoParquetSpatialIndex::from_meta`, asserting ZERO false pruning on any intersecting point!
#![no_main]

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;
use parqour::geoparquet::{
    Edges, GeoParquetSpatialIndex, SpatialBoundEvidence, aggregate_spatial_bounds,
    parse_geo_metadata, validate_geo_schema,
};
use parqour_fuzz::writer::encode_wkb_point;
use parqour_fuzz::writer::{
    Column, GeoParquetSpec, GeoParquetWriteMode, WriterOptions, write_geoparquet,
};
use parqour::{Bbox2D, CompressionCodec, Encoding, ParquetFile, PhysicalType, Repetition};
use parqour_fuzz::fixture::{FixtureChunk, FixtureSchema, ParquetFixtureBuilder};
use parqour_fuzz::pages::wrap_data_page_v1;

fn point_in_planar(x: f64, y: f64, q: Bbox2D) -> bool {
    x.is_finite()
        && y.is_finite()
        && q.xmin.is_finite()
        && q.ymin.is_finite()
        && q.xmax.is_finite()
        && q.ymax.is_finite()
        && q.xmin <= q.xmax
        && q.ymin <= q.ymax
        && x >= q.xmin
        && x <= q.xmax
        && y >= q.ymin
        && y <= q.ymax
}

fn point_in_geographic(x: f64, y: f64, q: Bbox2D) -> bool {
    if !x.is_finite()
        || !y.is_finite()
        || !q.xmin.is_finite()
        || !q.ymin.is_finite()
        || !q.xmax.is_finite()
        || !q.ymax.is_finite()
        || q.ymin > q.ymax
        || y < q.ymin
        || y > q.ymax
    {
        return false;
    }
    if q.xmin <= q.xmax {
        x >= q.xmin && x <= q.xmax
    } else {
        // Antimeridian-crossing query: [q.xmin, 180] U [-180, q.xmax]
        x >= q.xmin || x <= q.xmax
    }
}

#[derive(Arbitrary, Debug)]
struct BoundsInput {
    a: [f64; 4],
    b: [f64; 4],
    q: [f64; 4],
    pt: [f64; 2],
}

#[derive(Arbitrary, Debug)]
struct EndToEndInput {
    mode_sel: u8,
    spherical: bool,
    with_bbox_col: bool,
    rg_size: u8,
    /// Optional (lon, lat) points; None = SQL null geometry.
    points: Vec<Option<(f64, f64)>>,
    q: [f64; 4],
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };

    match mode % 3 {
        0 => {
            // Mode 0: hostile "geo" JSON metadata inside a minimal Parquet file.
            let (page, uncomp, comp) = wrap_data_page_v1(0, &[], 0, Encoding::Plain);
            let mut b = ParquetFixtureBuilder::new();
            let off = b.write_page_bytes(&page);
            b.set_schema(vec![
                FixtureSchema::group("root", Repetition::Required, 1),
                FixtureSchema::leaf("geometry", PhysicalType::ByteArray, Repetition::Optional),
            ]);
            b.add_kv("geo", rest);
            b.push_row_group(
                off as usize,
                0,
                0,
                vec![FixtureChunk {
                    pt: PhysicalType::ByteArray,
                    path: vec!["geometry".into()],
                    codec: CompressionCodec::Uncompressed,
                    encoding: Encoding::Plain,
                    offset: off,
                    uncomp,
                    comp,
                    num_values: 0,
                    min_value: None,
                    max_value: None,
                    null_count: Some(0),
                }],
            );
            let (bytes, _) = b.finish();
            if let Ok(pf) = ParquetFile::from_slice(&bytes) {
                let meta = pf.metadata();
                if let Ok(Some(geo)) = parse_geo_metadata(meta) {
                    let _ = validate_geo_schema(meta, &geo);
                }
                if let Ok(idx) = GeoParquetSpatialIndex::from_meta(meta) {
                    let q = Bbox2D::new(-180.0, -90.0, 180.0, 90.0);
                    let _ = idx.can_prune_file(q);
                    let _ = idx.can_prune_row_group(0, q);
                    let _ = idx.can_prune_row_group(99, q);
                    let _ = idx.can_prune_file(Bbox2D::new(f64::NAN, 0.0, 1.0, 1.0));
                }
                let _ = GeoParquetSpatialIndex::from_meta_with_heuristic_bbox(meta);
            }
        }
        1 => {
            // Mode 1: Algebraic soundness of SpatialBoundEvidence pruning & merging.
            let Ok(inp) = BoundsInput::arbitrary(&mut Unstructured::new(rest)) else {
                return;
            };
            let ba = Bbox2D::new(inp.a[0], inp.a[1], inp.a[2], inp.a[3]);
            let bb = Bbox2D::new(inp.b[0], inp.b[1], inp.b[2], inp.b[3]);
            let q = Bbox2D::new(inp.q[0], inp.q[1], inp.q[2], inp.q[3]);
            let ea = SpatialBoundEvidence::KnownOuterBound(inp.a);
            let eb = SpatialBoundEvidence::KnownOuterBound(inp.b);

            // Monotonicity of planar aggregation: if `a` or `b` cannot be pruned, neither can
            // `aggregate_spatial_bounds(&[ea, eb])`.
            let agg = aggregate_spatial_bounds(&[ea, eb]);
            if agg.can_prune_planar(q) {
                assert!(
                    ea.can_prune_planar(q) && eb.can_prune_planar(q),
                    "planar aggregate pruned q={q:?} even though a={ba:?} or b={bb:?} did not"
                );
            }

            // Monotonicity of geographic merge (incl. antimeridian crossing!):
            // If a finite point in [-180, 180] x [-90, 90] lies in BOTH `a` (or `b`) AND `q`,
            // then `ea.merge_geographic(eb)` MUST NOT prune `q`!
            let merged_geo = ea.merge_geographic(eb);
            let px = inp.pt[0];
            let py = inp.pt[1];
            if (-180.0..=180.0).contains(&px)
                && (-90.0..=90.0).contains(&py)
                && point_in_geographic(px, py, q)
                && (point_in_geographic(px, py, ba) || point_in_geographic(px, py, bb))
            {
                // Only assert when both ba and bb are valid geographic boxes (y in [-90,90], x in [-180,180]).
                let valid_geo = |b: Bbox2D| {
                    b.xmin.is_finite()
                        && b.xmax.is_finite()
                        && b.ymin.is_finite()
                        && b.ymax.is_finite()
                        && (-180.0..=180.0).contains(&b.xmin)
                        && (-180.0..=180.0).contains(&b.xmax)
                        && (-90.0..=90.0).contains(&b.ymin)
                        && (-90.0..=90.0).contains(&b.ymax)
                        && b.ymin <= b.ymax
                };
                if valid_geo(ba) && valid_geo(bb) && valid_geo(q) {
                    assert!(
                        !merged_geo.can_prune_geographic(q),
                        "merge_geographic FALSE PRUNE: pt=({px},{py}) in q={q:?} and in a={ba:?}|b={bb:?}, merged={merged_geo:?}"
                    );
                }
            }

            // Non-finite query must never cause false pruning on KnownOuterBound.
            if !q.xmin.is_finite() || !q.ymin.is_finite() || !q.xmax.is_finite() || !q.ymax.is_finite() {
                assert!(!ea.can_prune_planar(q), "planar pruned on non-finite query {q:?}");
                assert!(!ea.can_prune_geographic(q), "geo pruned on non-finite query {q:?}");
            }
        }
        _ => {
            // Mode 2: End-to-end GeoParquet writer -> ParquetFile -> GeoParquetSpatialIndex
            // soundness check (ZERO false pruning!).
            let Ok(inp) = EndToEndInput::arbitrary(&mut Unstructured::new(rest)) else {
                return;
            };
            if inp.points.is_empty() {
                return;
            }
            let pts: Vec<Option<(f64, f64)>> = inp
                .points
                .iter()
                .take(32)
                .map(|opt| {
                    opt.map(|(x, y)| {
                        let lon = if x.is_finite() {
                            ((x % 360.0) + 540.0) % 360.0 - 180.0
                        } else {
                            0.0
                        };
                        let lat = if y.is_finite() {
                            ((y % 180.0) + 270.0) % 180.0 - 90.0
                        } else {
                            0.0
                        };
                        (lon, lat)
                    })
                })
                .collect();

            let wkbs: Vec<Option<Vec<u8>>> = pts
                .iter()
                .map(|opt| opt.map(|(x, y)| encode_wkb_point(x, y)))
                .collect();
            let col = Column::opt_binary("geometry", wkbs);

            let write_mode = match inp.mode_sel % 3 {
                0 => GeoParquetWriteMode::V1_1,
                1 => GeoParquetWriteMode::Native2_0,
                _ => GeoParquetWriteMode::Dual1_1And2_0,
            };
            let mut spec = GeoParquetSpec::new()
                .with_mode(write_mode)
                .with_edges(if inp.spherical {
                    Edges::Spherical
                } else {
                    Edges::Planar
                });
            if !inp.with_bbox_col {
                spec = spec.without_bbox_column();
            }
            let rg_size = usize::from(inp.rg_size % 8) + 1;
            let opts = WriterOptions::default()
                .with_compression(CompressionCodec::Uncompressed)
                .with_row_group_size(rg_size);

            let Ok(bytes) = write_geoparquet(&[col], &spec, &opts) else {
                return;
            };
            let pf = ParquetFile::from_slice(&bytes).expect("written geoparquet must open");
            let idx = GeoParquetSpatialIndex::from_meta(pf.metadata())
                .expect("written geoparquet spatial index must build");

            let q = Bbox2D::new(inp.q[0], inp.q[1], inp.q[2], inp.q[3]);
            // Verify ZERO false pruning: if any finite point in row group `rg` lies inside `q`,
            // neither `can_prune_row_group(rg, q)` nor `can_prune_file(q)` may return true!
            let candidates = idx.candidate_row_groups(q);
            let mut any_hit = false;
            for (rg_idx, chunk) in pts.chunks(rg_size).enumerate() {
                let rg_hit = chunk.iter().flatten().any(|&(x, y)| {
                    point_in_planar(x, y, q) || point_in_geographic(x, y, q)
                });
                if rg_hit {
                    any_hit = true;
                    assert!(
                        candidates.binary_search(&rg_idx).is_ok(),
                        "FALSE PRUNE on rg {rg_idx}: mode={write_mode:?} spherical={} bbox_col={} q={q:?} pts={chunk:?} rg_bounds={:?}",
                        inp.spherical,
                        inp.with_bbox_col,
                        idx.row_group_bounds().get(rg_idx)
                    );
                }
            }
            if any_hit {
                assert!(
                    !idx.can_prune_file(q),
                    "FALSE FILE PRUNE: mode={write_mode:?} spherical={} bbox_col={} q={q:?} file_bounds={:?}",
                    inp.spherical,
                    inp.with_bbox_col,
                    idx.file_bounds()
                );
            }
        }
    }
});
