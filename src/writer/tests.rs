use super::*;
use crate::{
    ColumnOrder, FooterParse, decode_column_chunk, extract_rg_bbox_stat, find_bbox_cols,
    parse_footer_from_tail, parse_geo_metadata,
};

#[test]
fn geoparquet_v11_roundtrip_with_stats_and_wkb() {
    let bboxes = vec![[-122.5, 37.7, -122.4, 37.8], [-122.4, 37.7, -122.3, 37.8]];
    let wkbs: Vec<Option<Vec<u8>>> = bboxes
        .iter()
        .map(|&bb| Some(encode_wkb_bbox_polygon(bb)))
        .collect();

    let cols = vec![
        WriteColumn::required(
            "patch_id",
            WriteColumnData::Utf8(vec![Some("p0001".into()), Some("p0002".into())]),
        ),
        WriteColumn::required(
            "epsg",
            WriteColumnData::Int32(vec![Some(32610), Some(32610)]),
        ),
        WriteColumn::optional("score", WriteColumnData::Float64(vec![Some(0.95), None])),
        WriteColumn::optional(
            "valid",
            WriteColumnData::Bool(vec![Some(true), Some(false)]),
        ),
        WriteColumn::required("bbox", WriteColumnData::BboxStruct(bboxes.clone())),
        WriteColumn::required("geometry", WriteColumnData::Binary(wkbs.clone())),
    ];
    let geo = GeoParquetV11Spec {
        primary_column: "geometry".into(),
        geometry_types: vec!["Polygon".into()],
        bbox: Some([-122.5, 37.7, -122.3, 37.8]),
        bbox_column: Some("bbox".into()),
        crs: None,
    };

    let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
    let fsize = bytes.len() as u64;
    let FooterParse::Complete(meta) = parse_footer_from_tail(&bytes, fsize).unwrap() else {
        panic!("expected complete Parquet footer");
    };
    assert_eq!(meta.num_rows, 2);
    assert_eq!(meta.row_groups.len(), 1);
    assert_eq!(meta.column_order(0), ColumnOrder::TypeDefinedOrder);

    let geo_meta = parse_geo_metadata(&meta).unwrap().expect("geo metadata");
    assert_eq!(geo_meta.version.as_deref(), Some("1.1.0"));
    assert_eq!(geo_meta.primary_column, "geometry");
    let primary = geo_meta.primary().unwrap();
    assert_eq!(primary.encoding, "WKB");
    assert!(primary.covering_bbox.is_some());

    let bbox_cols = find_bbox_cols(&meta, primary.covering_bbox.as_ref()).unwrap();
    let rg_stat = extract_rg_bbox_stat(&meta.row_groups[0], Some(bbox_cols), &meta.leaves).unwrap();
    assert!((rg_stat.xmin - (-122.5)).abs() < 1e-12);
    assert!((rg_stat.xmax - (-122.3)).abs() < 1e-12);

    // Decode patch_id
    let leaf_pid = meta.leaf_by_path(&["patch_id"]).unwrap();
    let cm_pid = meta.row_groups[0].columns[leaf_pid.leaf_index]
        .meta_data
        .as_ref()
        .unwrap();
    let (s, e) = cm_pid.byte_range(fsize).unwrap();
    let dc_pid = decode_column_chunk(leaf_pid, cm_pid, &bytes[s as usize..e as usize]).unwrap();
    assert_eq!(
        dc_pid.into_flat_strings().unwrap(),
        vec![Some("p0001".to_string()), Some("p0002".to_string())]
    );

    // Decode nullable score
    let leaf_sc = meta.leaf_by_path(&["score"]).unwrap();
    let cm_sc = meta.row_groups[0].columns[leaf_sc.leaf_index]
        .meta_data
        .as_ref()
        .unwrap();
    let (s, e) = cm_sc.byte_range(fsize).unwrap();
    let dc_sc = decode_column_chunk(leaf_sc, cm_sc, &bytes[s as usize..e as usize]).unwrap();
    assert_eq!(dc_sc.into_flat_f64().unwrap(), vec![Some(0.95), None]);

    // Decode WKB geometry
    let leaf_geom = meta.leaf_by_path(&["geometry"]).unwrap();
    let cm_geom = meta.row_groups[0].columns[leaf_geom.leaf_index]
        .meta_data
        .as_ref()
        .unwrap();
    let (s, e) = cm_geom.byte_range(fsize).unwrap();
    let dc_geom = decode_column_chunk(leaf_geom, cm_geom, &bytes[s as usize..e as usize]).unwrap();
    assert_eq!(dc_geom.take_flat_bytes().unwrap(), wkbs);
}

#[test]
fn zstd_and_uncompressed_and_multi_row_group_roundtrip() {
    let cols = vec![
        WriteColumn::required(
            "id",
            WriteColumnData::Int64(vec![Some(10), Some(20), Some(30), Some(40), Some(50)]),
        ),
        WriteColumn::optional(
            "tag",
            WriteColumnData::Utf8(vec![
                Some("a".into()),
                None,
                Some("c".into()),
                Some("d".into()),
                None,
            ]),
        ),
    ];
    for comp in [
        CompressionCodec::Uncompressed,
        CompressionCodec::Snappy,
        CompressionCodec::Zstd,
    ] {
        let opts = ParquetWriterOptions {
            compression: comp,
            row_group_size: 2,
            ..Default::default()
        };
        let bytes = write_parquet(&cols, &opts).unwrap();
        let fsize = bytes.len() as u64;
        let FooterParse::Complete(meta) = parse_footer_from_tail(&bytes, fsize).unwrap() else {
            panic!("expected complete footer");
        };
        assert_eq!(meta.num_rows, 5);
        assert_eq!(meta.row_groups.len(), 3);

        let mut decoded_ids = Vec::new();
        let leaf_id = meta.leaf_by_path(&["id"]).unwrap();
        for rg in &meta.row_groups {
            let cm = rg.columns[leaf_id.leaf_index].meta_data.as_ref().unwrap();
            let (s, e) = cm.byte_range(fsize).unwrap();
            let dc = decode_column_chunk(leaf_id, cm, &bytes[s as usize..e as usize]).unwrap();
            decoded_ids.extend(dc.into_flat_i64().unwrap());
        }
        assert_eq!(
            decoded_ids,
            vec![Some(10), Some(20), Some(30), Some(40), Some(50)]
        );
    }
}

#[test]
fn write_parquet_rejects_zero_columns_mismatched_lengths_and_null_in_required() {
    let opts = ParquetWriterOptions::default();

    assert!(matches!(
        write_parquet(&[], &opts),
        Err(ParquetError::Format(_))
    ));

    let mismatched = [
        WriteColumn::required("a", WriteColumnData::Int32(vec![Some(1), Some(2)])),
        WriteColumn::required("b", WriteColumnData::Int32(vec![Some(1)])),
    ];
    assert!(matches!(
        write_parquet(&mismatched, &opts),
        Err(ParquetError::Format(_))
    ));

    let required_null_cases = [
        WriteColumn::required("c", WriteColumnData::Bool(vec![None])),
        WriteColumn::required("c", WriteColumnData::Int32(vec![None])),
        WriteColumn::required("c", WriteColumnData::Int64(vec![None])),
        WriteColumn::required("c", WriteColumnData::Float32(vec![None])),
        WriteColumn::required("c", WriteColumnData::Float64(vec![None])),
        WriteColumn::required("c", WriteColumnData::Utf8(vec![None])),
        WriteColumn::required("c", WriteColumnData::Binary(vec![None])),
    ];
    for col in required_null_cases {
        assert!(
            matches!(write_parquet(&[col], &opts), Err(ParquetError::Format(_))),
            "expected error for null in REQUIRED column"
        );
    }
}

#[test]
fn zero_row_parquet_file_roundtrips_with_schema_and_kv_metadata() {
    let empty_data = WriteColumnData::Int64(vec![]);
    assert!(empty_data.is_empty());
    assert_eq!(empty_data.len(), 0);

    let cols = [
        WriteColumn::required("id", empty_data),
        WriteColumn::optional("name", WriteColumnData::Utf8(vec![])),
        WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![])),
    ];
    let mut opts = ParquetWriterOptions::default();
    opts.key_value_metadata
        .insert("source".into(), "unit-test".into());

    let bytes = write_parquet(&cols, &opts).unwrap();
    let file = crate::ParquetFile::from_slice(&bytes).unwrap();
    assert_eq!(file.num_rows(), 0);
    assert_eq!(file.num_row_groups(), 0);
    assert_eq!(file.metadata().leaves.len(), 6);
    assert_eq!(
        file.metadata()
            .key_value_metadata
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
        WriteColumn::optional("flags", WriteColumnData::Bool(bools.clone())),
        WriteColumn::optional("f32_ok", WriteColumnData::Float32(f32_finite)),
        WriteColumn::optional("f32_nan", WriteColumnData::Float32(f32_nan)),
        WriteColumn::optional("f64_inf", WriteColumnData::Float64(f64_inf)),
    ];
    let bytes = write_parquet(&cols, &ParquetWriterOptions::default()).unwrap();
    let file = crate::ParquetFile::from_slice(&bytes).unwrap();
    let proj = file
        .project_row_group(0, &[&["flags"], &["f32_ok"], &["f32_nan"], &["f64_inf"]])
        .unwrap();

    let flags_col = proj.column(&["flags"]).unwrap();
    let r = flags_col.range();
    let dec_flags = flags_col
        .decode(&bytes[r.start as usize..r.end as usize])
        .unwrap();
    assert_eq!(dec_flags.into_flat_bool().unwrap(), bools);
    assert_eq!(
        flags_col
            .column_meta()
            .statistics
            .as_ref()
            .unwrap()
            .null_count,
        Some(3)
    );

    let f32_ok_stats = proj
        .column(&["f32_ok"])
        .unwrap()
        .column_meta()
        .statistics
        .as_ref()
        .unwrap();
    assert!(f32_ok_stats.min_value.is_some());
    assert!(f32_ok_stats.max_value.is_some());

    // Non-finite float/double columns must omit min/max statistics.
    for name in ["f32_nan", "f64_inf"] {
        let stats = proj
            .column(&[name])
            .unwrap()
            .column_meta()
            .statistics
            .as_ref()
            .unwrap();
        assert!(stats.min_value.is_none(), "{name} should omit min_value");
        assert!(stats.max_value.is_none(), "{name} should omit max_value");
    }
}

#[test]
fn gzip_and_brotli_compression_codecs_roundtrip() {
    let cols = [
        WriteColumn::required(
            "k",
            WriteColumnData::Int32(vec![Some(-7), Some(0), Some(42)]),
        ),
        WriteColumn::optional(
            "payload",
            WriteColumnData::Binary(vec![Some(b"abc".to_vec()), None, Some(b"xyz".to_vec())]),
        ),
    ];
    #[cfg_attr(not(feature = "brotli"), allow(unused_mut))]
    let mut codecs = vec![CompressionCodec::Gzip];
    #[cfg(feature = "brotli")]
    codecs.push(CompressionCodec::Brotli);
    for codec in codecs {
        let opts = ParquetWriterOptions {
            compression: codec,
            ..Default::default()
        };
        let bytes = write_parquet(&cols, &opts).unwrap();
        let file = crate::ParquetFile::from_slice(&bytes).unwrap();
        let proj = file.project_row_group(0, &[&["k"], &["payload"]]).unwrap();

        let k_col = proj.column(&["k"]).unwrap();
        assert_eq!(k_col.column_meta().codec, codec);
        let r = k_col.range();
        assert_eq!(
            k_col
                .decode(&bytes[r.start as usize..r.end as usize])
                .unwrap()
                .into_flat_i64()
                .unwrap(),
            vec![Some(-7), Some(0), Some(42)]
        );

        let p_col = proj.column(&["payload"]).unwrap();
        let r = p_col.range();
        assert_eq!(
            p_col
                .decode(&bytes[r.start as usize..r.end as usize])
                .unwrap()
                .take_flat_bytes()
                .unwrap(),
            vec![Some(b"abc".to_vec()), None, Some(b"xyz".to_vec())]
        );
    }
}

#[test]
fn geoparquet_spec_json_variants_and_wkb_encoders() {
    // Explicit crs: null, no bbox, no covering
    let spec_null_crs = GeoParquetV11Spec {
        primary_column: "geom".into(),
        geometry_types: vec!["Point".into()],
        bbox: None,
        bbox_column: None,
        crs: Some(Value::Null),
    };
    let parsed: Value = serde_json::from_str(&spec_null_crs.to_json_string()).unwrap();
    assert_eq!(parsed["version"], "1.1.0");
    assert_eq!(parsed["primary_column"], "geom");
    let geom_obj = &parsed["columns"]["geom"];
    assert!(geom_obj.get("crs").is_some_and(Value::is_null));
    assert!(geom_obj.get("bbox").is_none());
    assert!(geom_obj.get("covering").is_none());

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
