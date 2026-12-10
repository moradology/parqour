use super::*;
use crate::ParquetFile;
use crate::test_support::{decode_leaves, decode_path};

fn opts(codec: CompressionCodec) -> WriterOptions {
    WriterOptions::default().with_compression(codec)
}

#[cfg(all(feature = "geoparquet", feature = "snappy"))]
#[test]
fn geoparquet_v11_roundtrip_with_stats_and_wkb() {
    use crate::geoparquet::{
        GeoCrsState, SpatialBoundEvidence, extract_rg_bbox_evidence, find_bbox_cols,
        parse_geo_metadata,
    };

    let bboxes = vec![[-122.5, 37.7, -122.4, 37.8], [-122.4, 37.7, -122.3, 37.8]];
    let wkbs: Vec<Vec<u8>> = bboxes
        .iter()
        .map(|&bb| encode_wkb_bbox_polygon(bb))
        .collect();

    let cols = vec![
        Column::new(
            "patch_id",
            ColumnData::Utf8(Values::Required(vec!["p0001".into(), "p0002".into()])),
        ),
        Column::new(
            "epsg",
            ColumnData::Int32(Values::Required(vec![32610, 32610])),
        ),
        Column::new(
            "score",
            ColumnData::Double(Values::Optional(vec![Some(0.95), None])),
        ),
        Column::new(
            "valid",
            ColumnData::Bool(Values::Optional(vec![Some(true), Some(false)])),
        ),
        Column::new("bbox", ColumnData::Bbox(bboxes.clone())),
        Column::new(
            "geometry",
            ColumnData::Binary(Values::Required(wkbs.clone())),
        ),
    ];
    let geo = GeoParquetSpec::new()
        .with_primary_column("geometry")
        .with_geometry_types(["Polygon"])
        .with_bbox([-122.5, 37.7, -122.3, 37.8])
        .with_bbox_column("bbox")
        .with_crs(GeoCrsState::DefaultCrs84);

    let bytes = write_geoparquet(&cols, &geo, &WriterOptions::default()).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let meta = file.metadata();
    assert_eq!(meta.num_rows(), 2);
    assert_eq!(meta.row_groups().len(), 1);
    assert_eq!(meta.column_order(0), crate::ColumnOrder::TypeDefinedOrder);

    let geo_meta = parse_geo_metadata(meta).unwrap().expect("geo metadata");
    assert_eq!(geo_meta.version(), Some("1.1.0"));
    assert_eq!(geo_meta.primary_column(), "geometry");
    let primary = geo_meta.primary().unwrap();
    assert_eq!(primary.encoding(), "WKB");
    assert!(primary.crs_state().is_default_crs84());
    assert!(primary.covering_bbox().is_some());

    let bbox_cols = find_bbox_cols(meta, primary.covering_bbox()).unwrap();
    let SpatialBoundEvidence::KnownOuterBound(bounds) =
        extract_rg_bbox_evidence(&meta.row_groups()[0], Some(bbox_cols), meta)
    else {
        panic!("written bbox statistics are exact");
    };
    assert!((bounds[0] - (-122.5)).abs() < 1e-12);
    assert!((bounds[2] - (-122.3)).abs() < 1e-12);

    assert_eq!(
        decode_path(&bytes, 0, &["patch_id"])
            .unwrap()
            .into_flat_strings()
            .unwrap(),
        vec![Some("p0001".to_string()), Some("p0002".to_string())]
    );
    assert_eq!(
        decode_path(&bytes, 0, &["score"])
            .unwrap()
            .into_flat_f64()
            .unwrap(),
        vec![Some(0.95), None]
    );
    assert_eq!(
        decode_path(&bytes, 0, &["geometry"])
            .unwrap()
            .into_flat_bytes()
            .unwrap(),
        wkbs.into_iter().map(Some).collect::<Vec<_>>()
    );
}

#[test]
fn every_codec_and_multi_row_group_roundtrip() {
    let cols = vec![
        Column::new(
            "id",
            ColumnData::Int64(Values::Required(vec![10, 20, 30, 40, 50])),
        ),
        Column::new(
            "tag",
            ColumnData::Utf8(Values::Optional(vec![
                Some("a".into()),
                None,
                Some("c".into()),
                Some("d".into()),
                None,
            ])),
        ),
    ];
    #[allow(unused_mut)]
    let mut codecs = vec![CompressionCodec::Uncompressed];
    #[cfg(feature = "snappy")]
    codecs.push(CompressionCodec::Snappy);
    #[cfg(feature = "gzip")]
    codecs.push(CompressionCodec::Gzip);
    #[cfg(feature = "zstd")]
    codecs.push(CompressionCodec::Zstd);
    #[cfg(feature = "brotli")]
    codecs.push(CompressionCodec::Brotli);
    for codec in codecs {
        let opts = opts(codec).with_row_group_size(2);
        let bytes = write_parquet(&cols, &opts).unwrap();
        let file = ParquetFile::from_slice(&bytes).unwrap();
        assert_eq!(file.num_rows(), 5);
        assert_eq!(file.num_row_groups(), 3);

        let id = file.leaf_index(&["id"]).unwrap();
        let tag = file.leaf_index(&["tag"]).unwrap();
        let mut ids = Vec::new();
        let mut tags = Vec::new();
        for rg in 0..file.num_row_groups() {
            assert_eq!(
                file.metadata().row_groups()[rg].column(id).unwrap().codec(),
                codec
            );
            let mut decoded = decode_leaves(&bytes, rg, &[id, tag]).unwrap();
            ids.extend(decoded.take(id).unwrap().into_flat_i64().unwrap());
            tags.extend(decoded.take(tag).unwrap().into_flat_strings().unwrap());
        }
        assert_eq!(ids, vec![Some(10), Some(20), Some(30), Some(40), Some(50)]);
        assert_eq!(tags[1], None);
        assert_eq!(tags[3].as_deref(), Some("d"));
    }
}

#[test]
fn disabled_codecs_report_their_feature() {
    let cols = [Column::new(
        "x",
        ColumnData::Int32(Values::Required(vec![1])),
    )];
    for (codec, enabled, feature) in [
        (CompressionCodec::Snappy, cfg!(feature = "snappy"), "snappy"),
        (CompressionCodec::Gzip, cfg!(feature = "gzip"), "gzip"),
        (CompressionCodec::Zstd, cfg!(feature = "zstd"), "zstd"),
        (CompressionCodec::Brotli, cfg!(feature = "brotli"), "brotli"),
    ] {
        let result = write_parquet(&cols, &opts(codec));
        if enabled {
            result.unwrap();
        } else {
            assert_eq!(
                result.unwrap_err(),
                ParquetError::Unsupported(crate::Unsupported::FeatureDisabled(feature))
            );
        }
    }
}

#[test]
fn write_parquet_rejects_zero_columns_and_mismatched_lengths() {
    let opts = WriterOptions::default();
    assert_eq!(
        write_parquet(&[], &opts).unwrap_err().kind(),
        crate::ErrorKind::InvalidInput
    );
    let mismatched = [
        Column::new("a", ColumnData::Int32(Values::Required(vec![1, 2]))),
        Column::new("b", ColumnData::Int32(Values::Optional(vec![Some(1)]))),
    ];
    assert_eq!(
        write_parquet(&mismatched, &opts).unwrap_err().kind(),
        crate::ErrorKind::InvalidInput
    );
}

#[test]
fn zero_row_parquet_file_roundtrips_with_schema_and_kv_metadata() {
    let empty_data = ColumnData::Int64(Values::Required(vec![]));
    assert!(empty_data.is_empty());
    assert_eq!(empty_data.len(), 0);

    let cols = [
        Column::new("id", empty_data),
        Column::new("name", ColumnData::Utf8(Values::Optional(vec![]))),
        Column::new("bbox", ColumnData::Bbox(vec![])),
    ];
    let opts = WriterOptions::default().with_key_value("source", "unit-test");

    let bytes = write_parquet(&cols, &opts).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    assert_eq!(file.num_rows(), 0);
    assert_eq!(file.num_row_groups(), 0);
    assert_eq!(file.metadata().leaves().len(), 6);
    assert_eq!(
        file.metadata()
            .key_value_metadata()
            .get("source")
            .map(String::as_str),
        Some("unit-test")
    );
}

#[test]
fn bool_bitpacking_float32_and_nonfinite_stats_omission() {
    // 13 optional booleans cross the 8-bit byte boundary.
    let bools: Vec<Option<bool>> = (0..13)
        .map(|i| if i % 4 == 2 { None } else { Some(i % 2 == 0) })
        .collect();
    let f32_finite: Vec<Option<f32>> = (0..13).map(|i| Some(i as f32 - 5.0)).collect();
    let mut f32_nan = f32_finite.clone();
    f32_nan[3] = Some(f32::NAN);
    let mut f64_inf: Vec<Option<f64>> = (0..13).map(|i| Some(i as f64)).collect();
    f64_inf[7] = Some(f64::INFINITY);

    let cols = [
        Column::new("flags", ColumnData::Bool(Values::Optional(bools.clone()))),
        Column::new("f32_ok", ColumnData::Float(Values::Optional(f32_finite))),
        Column::new("f32_nan", ColumnData::Float(Values::Optional(f32_nan))),
        Column::new("f64_inf", ColumnData::Double(Values::Optional(f64_inf))),
    ];
    let bytes = write_parquet(&cols, &opts(CompressionCodec::Uncompressed)).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let stats = |name: &str| {
        let leaf = file.leaf_index(&[name]).unwrap();
        file.metadata().row_groups()[0]
            .column(leaf)
            .unwrap()
            .statistics()
            .unwrap()
            .clone()
    };

    assert_eq!(
        decode_path(&bytes, 0, &["flags"])
            .unwrap()
            .into_flat_bool()
            .unwrap(),
        bools
    );
    assert_eq!(stats("flags").null_count(), Some(3));
    assert!(matches!(
        stats("f32_ok").bounds(),
        crate::Bounds::Exact { .. }
    ));
    assert_eq!(stats("f32_ok").nan_count(), Some(0));

    // Non-finite float/double columns must omit min/max statistics.
    for name in ["f32_nan", "f64_inf"] {
        assert_eq!(stats(name).bounds(), crate::Bounds::Missing, "{name}");
    }
    assert_eq!(stats("f32_nan").nan_count(), Some(1));
}

#[cfg(feature = "geoparquet")]
#[test]
fn geoparquet_spec_json_variants_and_wkb_encoders() {
    use crate::geoparquet::{GeoCrs, GeoCrsState};
    use serde_json::Value;

    // Explicit crs: null, no bbox, no covering
    let spec_null_crs = GeoParquetSpec::new()
        .with_primary_column("geom")
        .with_geometry_types(["Point"])
        .without_bbox_column()
        .with_crs(GeoCrsState::Unknown);
    let parsed: Value = serde_json::from_str(&spec_null_crs.to_json_string().unwrap()).unwrap();
    assert_eq!(parsed["version"], "1.1.0");
    assert_eq!(parsed["primary_column"], "geom");
    let geom_obj = &parsed["columns"]["geom"];
    assert!(geom_obj.get("crs").is_some_and(Value::is_null));
    assert!(geom_obj.get("bbox").is_none());
    assert!(geom_obj.get("covering").is_none());

    // Omitted (default CRS84), default empty geometry_types, declared CRS, and Native2_0 None
    let default_spec = GeoParquetSpec::default();
    assert!(default_spec.geometry_types.is_empty());
    let parsed: Value = serde_json::from_str(&default_spec.to_json_string().unwrap()).unwrap();
    assert!(parsed["columns"]["geometry"].get("crs").is_none());
    assert_eq!(
        parsed["columns"]["geometry"]["geometry_types"],
        serde_json::json!([])
    );
    let declared = GeoParquetSpec::default().with_crs(GeoCrsState::Declared(
        GeoCrs::from_json(&Value::from("EPSG:32610")).unwrap(),
    ));
    let parsed: Value = serde_json::from_str(&declared.to_json_string().unwrap()).unwrap();
    assert_eq!(parsed["columns"]["geometry"]["crs"], "EPSG:32610");
    assert_eq!(
        GeoParquetSpec::default()
            .with_mode(GeoParquetWriteMode::Native2_0)
            .to_json_string(),
        None
    );

    // WKB Point: 1 byte order (1) + 4 byte type (1) + 2 * 8 byte f64 = 21 bytes
    let pt = encode_wkb_point(12.5, -34.25);
    assert_eq!(pt.len(), 21);
    assert_eq!(pt[0], 1);
    assert_eq!(u32::from_le_bytes(pt[1..5].try_into().unwrap()), 1);
    assert_eq!(f64::from_le_bytes(pt[5..13].try_into().unwrap()), 12.5);
    assert_eq!(f64::from_le_bytes(pt[13..21].try_into().unwrap()), -34.25);

    // WKB Polygon auto-closes unclosed ring (3 pts -> 4 pts)
    let unclosed = encode_wkb_polygon(&[vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]);
    let closed = encode_wkb_polygon(&[vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]]);
    assert_eq!(unclosed, closed);
    assert_eq!(u32::from_le_bytes(unclosed[1..5].try_into().unwrap()), 3);
    assert_eq!(u32::from_le_bytes(unclosed[5..9].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(unclosed[9..13].try_into().unwrap()), 4);

    // WKB MultiPolygon wraps sub-polygons with wkbType = 6
    let mp = encode_wkb_multipolygon(&[
        vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]],
        vec![vec![[2.0, 2.0], [3.0, 2.0], [3.0, 3.0]]],
    ]);
    assert_eq!(mp[0], 1);
    assert_eq!(u32::from_le_bytes(mp[1..5].try_into().unwrap()), 6);
    assert_eq!(u32::from_le_bytes(mp[5..9].try_into().unwrap()), 2);
}

fn float_stat_bytes(data: ColumnData) -> (Vec<u8>, Vec<u8>) {
    let bytes = write_parquet(
        &[Column::new("x", data)],
        &opts(CompressionCodec::Uncompressed),
    )
    .unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let leaf = file.leaf_index(&["x"]).unwrap();
    let chunk = file.metadata().row_groups()[0].column(leaf).unwrap();
    match chunk.statistics().unwrap().bounds() {
        crate::Bounds::Exact { min, max } => (min.to_vec(), max.to_vec()),
        other => panic!("expected exact bounds, got {other:?}"),
    }
}

#[test]
fn signed_zero_statistics_are_canonical() {
    let f = |vals: &[f32]| float_stat_bytes(ColumnData::Float(Values::Required(vals.to_vec())));
    let d = |vals: &[f64]| float_stat_bytes(ColumnData::Double(Values::Required(vals.to_vec())));
    let (n32, p32) = (
        (-0.0f32).to_le_bytes().to_vec(),
        0.0f32.to_le_bytes().to_vec(),
    );
    let (n64, p64) = (
        (-0.0f64).to_le_bytes().to_vec(),
        0.0f64.to_le_bytes().to_vec(),
    );

    // min == 0 serializes as -0.0, max == 0 as +0.0, whatever the input sign.
    assert_eq!(f(&[0.0]), (n32.clone(), p32.clone()));
    assert_eq!(f(&[-0.0]), (n32.clone(), p32.clone()));
    assert_eq!(d(&[0.0]), (n64.clone(), p64.clone()));
    assert_eq!(d(&[-0.0]), (n64.clone(), p64.clone()));
    // Only the zero bound is rewritten.
    assert_eq!(
        f(&[-0.0, 1.0]),
        (n32.clone(), 1.0f32.to_le_bytes().to_vec())
    );
    assert_eq!(f(&[-1.0, -0.0]), ((-1.0f32).to_le_bytes().to_vec(), p32));
    assert_eq!(
        d(&[-0.0, 1.0]),
        (n64.clone(), 1.0f64.to_le_bytes().to_vec())
    );
    assert_eq!(d(&[-1.0, -0.0]), ((-1.0f64).to_le_bytes().to_vec(), p64));
}

#[test]
fn column_chunk_file_offset_is_zero_and_pages_are_checked() {
    use crate::encoding::MAX_PAGE_VALUES;
    let cols = [Column::new(
        "x",
        ColumnData::Int32(Values::Required(vec![1, 2])),
    )];
    let bytes = write_parquet(&cols, &opts(CompressionCodec::Uncompressed)).unwrap();
    assert!(ParquetFile::from_slice(&bytes).is_ok());

    // A page above the reader's value cap is rejected rather than written unreadably.
    let err = wrap_data_page_v1(8, &[0; 8], MAX_PAGE_VALUES + 1, Encoding::Plain).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
    let err = wrap_data_page_v1(usize::MAX, &[], 1, Encoding::Plain).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
    assert!(wrap_data_page_v1(8, &[0; 8], 2, Encoding::Plain).is_ok());

    let big = vec![0i32; MAX_PAGE_VALUES + 1];
    let err = write_parquet(
        &[Column::int32("x", big)],
        &WriterOptions::default()
            .with_compression(CompressionCodec::Uncompressed)
            .with_row_group_size(MAX_PAGE_VALUES + 1),
    )
    .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);

    // Zero row_group_size fails cleanly with InvalidInput.
    let err = write_parquet(
        &[Column::int32("x", vec![1])],
        &WriterOptions::default()
            .with_compression(CompressionCodec::Uncompressed)
            .with_row_group_size(0),
    )
    .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::InvalidInput);
}

#[cfg(feature = "geoparquet")]
#[test]
fn write_geoparquet_rejects_bad_column_references() {
    let wkb = encode_wkb_point(1.0, 2.0);
    let geom = || Column::binary("geometry", vec![wkb.clone()]);
    let write = |cols: &[Column], geo: &GeoParquetSpec| {
        write_geoparquet(cols, geo, &WriterOptions::default()).map(|_| ())
    };
    let spec = GeoParquetSpec::default();
    let invalid = crate::ErrorKind::InvalidInput;

    // Missing primary column.
    let missing = spec.clone().with_primary_column("nope");
    assert_eq!(write(&[geom()], &missing).unwrap_err().kind(), invalid);
    // Primary column of the wrong type.
    let not_binary = [Column::int32("geometry", vec![1])];
    assert_eq!(write(&not_binary, &spec).unwrap_err().kind(), invalid);
    // Optional (nullable) primary geometry is binary, so it is accepted, but a covering
    // column that is not a Bbox struct is not.
    let bad_cover = [geom(), Column::int32("bbox", vec![1])];
    assert_eq!(write(&bad_cover, &spec).unwrap_err().kind(), invalid);
    // Covering column named like the primary column.
    let same = spec.clone().with_bbox_column("geometry");
    assert_eq!(write(&[geom()], &same).unwrap_err().kind(), invalid);
    // Absent covering is generated; disabled covering is allowed; default infers Point (not Polygon).
    let written = write_geoparquet(&[geom()], &spec, &WriterOptions::default()).unwrap();
    let parsed = ParquetFile::from_slice(&written).unwrap();
    let geo_meta = crate::geoparquet::parse_geo_metadata(parsed.metadata())
        .unwrap()
        .unwrap();
    assert_eq!(geo_meta.primary().unwrap().geometry_types(), ["Point"]);
    let none = spec.without_bbox_column();
    write(&[geom()], &none).unwrap();
}
