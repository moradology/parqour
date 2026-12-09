use super::*;
use crate::fixture::{FixtureLogicalType, FixtureSchema, ParquetFixtureBuilder};
use crate::metadata::{LogicalType, Repetition, parse_file_metadata};

#[test]
fn parses_geoparquet_meta_crs_and_3d_bbox() {
    let geo_json = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geom",
        "columns": {
            "geom": {
                "encoding": "WKB",
                "geometry_types": ["Polygon"],
                "crs": {
                    "type": "ProjectedCRS",
                    "name": "WGS 84 / UTM zone 10N",
                    "id": { "authority": "EPSG", "code": 32610 }
                },
                "bbox": [500000.0, 4190000.0, 0.0, 505000.0, 4200000.0, 100.0],
                "covering": {
                    "bbox": {
                        "xmin": ["bbox", "xmin"],
                        "ymin": ["bbox", "ymin"],
                        "xmax": ["bbox", "xmax"],
                        "ymax": ["bbox", "ymax"]
                    }
                }
            }
        }
    });
    let mut kv = HashMap::new();
    kv.insert("geo".to_string(), geo_json.to_string());
    let fmd = FileMetaData {
        version: 2,
        schema: vec![],
        leaves: vec![],
        num_rows: 1,
        row_groups: vec![],
        key_value_metadata: kv,
        column_orders: vec![],
    };
    let parsed = parse_geo_metadata(&fmd).unwrap().unwrap();
    assert_eq!(parsed.primary_column, "geom");
    let col = parsed.primary().unwrap();
    assert_eq!(col.encoding, "WKB");
    assert_eq!(col.bbox, Some([500000.0, 4190000.0, 505000.0, 4200000.0]));
    let crs = col.crs.as_ref().unwrap();
    assert!(
        !crs.is_wgs84(),
        "Projected UTM WGS 84 must not match geographic WGS84"
    );
    assert_eq!(crs.authority.as_deref(), Some("EPSG"));
    assert_eq!(crs.code, Some(32610));
    assert!(col.covering_bbox.is_some());
}

#[test]
fn parses_schema_logical_types_and_guards_nan_null_rg_stats() {
    let mut b = ParquetFixtureBuilder::new();
    b.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 3),
        FixtureSchema::typed_leaf(
            "uid",
            PhysicalType::Int64,
            Repetition::Required,
            None,
            None,
            FixtureLogicalType::Integer {
                bit_width: 64,
                is_signed: false,
            },
        ),
        FixtureSchema::typed_leaf(
            "uuid_col",
            PhysicalType::FixedLenByteArray,
            Repetition::Optional,
            Some(16),
            None,
            FixtureLogicalType::Uuid,
        ),
        FixtureSchema::typed_leaf(
            "meta",
            PhysicalType::ByteArray,
            Repetition::Optional,
            None,
            None,
            FixtureLogicalType::Json,
        ),
    ]);
    let (bytes, _) = b.finish();
    let parsed = parse_file_metadata(&bytes[4..bytes.len() - 8]).unwrap();
    assert_eq!(
        parsed.leaf_by_path(&["uid"]).unwrap().logical_type,
        Some(LogicalType::Integer {
            bit_width: 64,
            is_signed: false
        })
    );
    assert_eq!(
        parsed.leaf_by_path(&["uuid_col"]).unwrap().logical_type,
        Some(LogicalType::Uuid)
    );
    assert_eq!(
        parsed.leaf_by_path(&["meta"]).unwrap().logical_type,
        Some(LogicalType::Json)
    );
}

#[test]
fn crs_is_wgs84_rejects_utm_without_epsg_id_and_accepts_4326_and_crs84() {
    // ProjectedCRS without an id block (only type + name containing "WGS 84")
    let utm_no_id = serde_json::json!({
        "type": "ProjectedCRS",
        "name": "WGS 84 / UTM zone 33N"
    });
    assert!(!GeoCrs::from_json(&utm_no_id).unwrap().is_wgs84());

    // Raw string containing "WGS 84" for a projected CRS
    let utm_str = serde_json::json!("WGS 84 / UTM zone 33N");
    assert!(!GeoCrs::from_json(&utm_str).unwrap().is_wgs84());

    // WKT2 projected CRS embedding base EPSG:4326
    let utm_wkt = serde_json::json!(
        r#"PROJCRS["WGS 84 / UTM zone 33N",BASEGEOGCRS["WGS 84",ID["EPSG",4326]]]"#
    );
    assert!(!GeoCrs::from_json(&utm_wkt).unwrap().is_wgs84());

    // Accepted geographic WGS84 representations
    for ok in [
        serde_json::json!("EPSG:4326"),
        serde_json::json!("OGC:CRS84"),
        serde_json::json!("CRS84"),
        serde_json::json!({
            "type": "GeographicCRS",
            "name": "WGS 84",
            "id": { "authority": "EPSG", "code": 4326 }
        }),
        serde_json::json!({
            "type": "GeographicCRS",
            "name": "WGS 84 (CRS84)",
            "id": { "authority": "OGC", "code": "CRS84" }
        }),
    ] {
        assert!(
            GeoCrs::from_json(&ok).unwrap().is_wgs84(),
            "expected {ok} to be accepted as WGS84"
        );
    }
}

#[test]
fn extract_rg_bbox_stat_rejects_legacy_all_null_empty_and_undefined_order() {
    use crate::metadata::{ColumnChunkMetaData, ColumnMetaData, ColumnStats, CompressionCodec};

    let make_leaf = |idx: usize, name: &str| LeafColumn {
        leaf_index: idx,
        path: vec!["bbox".to_string(), name.to_string()],
        physical_type: PhysicalType::Double,
        type_length: None,
        max_def_level: 1,
        max_rep_level: 0,
        converted_type: None,
        logical_type: None,
    };
    let leaves = vec![
        make_leaf(0, "xmin"),
        make_leaf(1, "ymin"),
        make_leaf(2, "xmax"),
        make_leaf(3, "ymax"),
    ];
    let bbox_cols = Some(BboxCols {
        xmin: 0,
        ymin: 1,
        xmax: 2,
        ymax: 3,
    });

    let make_col =
        |lo: f64, hi: f64, null_count: Option<i64>, is_legacy: bool| ColumnChunkMetaData {
            file_path: None,
            file_offset: 0,
            meta_data: Some(ColumnMetaData {
                physical_type: PhysicalType::Double,
                encodings: vec![],
                path_in_schema: vec![],
                codec: CompressionCodec::Uncompressed,
                num_values: 2,
                total_uncompressed_size: 16,
                total_compressed_size: 16,
                data_page_offset: 0,
                index_page_offset: None,
                dictionary_page_offset: None,
                statistics: Some(ColumnStats {
                    min_value: Some(lo.to_le_bytes().to_vec()),
                    max_value: Some(hi.to_le_bytes().to_vec()),
                    null_count,
                    nan_count: Some(0),
                    is_legacy_min_max: is_legacy,
                }),
            }),
        };

    let make_rg = |num_rows: i64, null_count: Option<i64>, is_legacy: bool| RowGroupMetaData {
        columns: vec![
            make_col(-10.0, -5.0, null_count, is_legacy),
            make_col(20.0, 25.0, null_count, is_legacy),
            make_col(5.0, 10.0, null_count, is_legacy),
            make_col(30.0, 35.0, null_count, is_legacy),
        ],
        total_byte_size: 64,
        num_rows,
    };

    // Valid modern stats succeed
    let valid_rg = make_rg(2, Some(0), false);
    assert_eq!(
        extract_rg_bbox_stat(&valid_rg, bbox_cols, &leaves),
        Some(RowGroupBboxStat {
            xmin: -10.0,
            ymin: 20.0,
            xmax: 10.0,
            ymax: 35.0,
        })
    );

    let mut wrapped = make_rg(2, Some(0), false);
    wrapped.columns = vec![
        make_col(0., 179., Some(0), false),
        make_col(0., 0., Some(0), false),
        make_col(-179., 0., Some(0), false),
        make_col(0., 0., Some(0), false),
    ];
    assert_eq!(
        extract_rg_bbox_evidence(&wrapped, bbox_cols, &leaves),
        SpatialBoundEvidence::Unknown
    );

    // Legacy min/max stats are rejected
    let legacy_rg = make_rg(2, Some(0), true);
    assert_eq!(extract_rg_bbox_stat(&legacy_rg, bbox_cols, &leaves), None);

    // All-null row group is rejected
    let all_null_rg = make_rg(2, Some(2), false);
    assert_eq!(extract_rg_bbox_stat(&all_null_rg, bbox_cols, &leaves), None);

    // Empty row group is rejected
    let empty_rg = make_rg(0, Some(0), false);
    assert_eq!(extract_rg_bbox_stat(&empty_rg, bbox_cols, &leaves), None);

    // Explicit ColumnOrder::Undefined is rejected by extract_rg_bbox_stat_with_meta
    let meta_undef = FileMetaData {
        version: 2,
        schema: vec![],
        leaves: leaves.clone(),
        num_rows: 2,
        row_groups: vec![valid_rg.clone()],
        key_value_metadata: HashMap::new(),
        column_orders: vec![ColumnOrder::Undefined; 4],
    };
    assert_eq!(
        extract_rg_bbox_stat_with_meta(&valid_rg, bbox_cols, &meta_undef),
        None
    );

    // Explicit ColumnOrder::TypeDefinedOrder is accepted
    let meta_ok = FileMetaData {
        column_orders: vec![ColumnOrder::TypeDefinedOrder; 4],
        ..meta_undef.clone()
    };
    assert!(extract_rg_bbox_stat_with_meta(&valid_rg, bbox_cols, &meta_ok).is_some());

    // Partial null_count > 0 or unknown null_count on optional bbox columns must yield Unknown
    let partial_null_rg = make_rg(2, Some(1), false);
    assert_eq!(
        extract_rg_bbox_evidence_with_meta(&partial_null_rg, bbox_cols, &meta_ok),
        SpatialBoundEvidence::Unknown
    );
    let unknown_null_rg = make_rg(2, None, false);
    assert_eq!(
        extract_rg_bbox_evidence_with_meta(&unknown_null_rg, bbox_cols, &meta_ok),
        SpatialBoundEvidence::Unknown
    );

    // Floating bbox columns with nan_count > 0 or omitted nan_count must yield Unknown
    let mut nonzero_nan_rg = valid_rg.clone();
    nonzero_nan_rg.columns[0]
        .meta_data
        .as_mut()
        .unwrap()
        .statistics
        .as_mut()
        .unwrap()
        .nan_count = Some(1);
    assert_eq!(
        extract_rg_bbox_evidence_with_meta(&nonzero_nan_rg, bbox_cols, &meta_ok),
        SpatialBoundEvidence::Unknown
    );
    let mut missing_nan_rg = valid_rg.clone();
    missing_nan_rg.columns[0]
        .meta_data
        .as_mut()
        .unwrap()
        .statistics
        .as_mut()
        .unwrap()
        .nan_count = None;
    assert_eq!(
        extract_rg_bbox_evidence_with_meta(&missing_nan_rg, bbox_cols, &meta_ok),
        SpatialBoundEvidence::Unknown
    );

    // Required bbox columns (max_def_level == 0) cannot have nulls even when null_count is omitted
    let req_leaves: Vec<LeafColumn> = leaves
        .iter()
        .cloned()
        .map(|mut l| {
            l.max_def_level = 0;
            l
        })
        .collect();
    let meta_req = FileMetaData {
        leaves: req_leaves,
        ..meta_ok.clone()
    };
    assert_eq!(
        extract_rg_bbox_evidence_with_meta(&unknown_null_rg, bbox_cols, &meta_req),
        SpatialBoundEvidence::KnownOuterBound([-10.0, 20.0, 10.0, 35.0])
    );

    // Empty row group yields SpatialBoundEvidence::Empty
    assert_eq!(
        extract_rg_bbox_evidence_with_meta(&empty_rg, bbox_cols, &meta_ok),
        SpatialBoundEvidence::Empty
    );

    // ColumnOrder::Undefined yields SpatialBoundEvidence::Unknown
    assert_eq!(
        extract_rg_bbox_evidence_with_meta(&valid_rg, bbox_cols, &meta_undef),
        SpatialBoundEvidence::Unknown
    );

    // Aggregation: Empty is identity, Unknown is absorbing
    let known_a = SpatialBoundEvidence::KnownOuterBound([0.0, 0.0, 5.0, 5.0]);
    let known_b = SpatialBoundEvidence::KnownOuterBound([2.0, -1.0, 8.0, 3.0]);
    assert_eq!(
        aggregate_spatial_bounds(&[known_a, SpatialBoundEvidence::Empty, known_b]),
        SpatialBoundEvidence::KnownOuterBound([0.0, -1.0, 8.0, 5.0])
    );
    assert_eq!(
        aggregate_spatial_bounds(&[known_a, SpatialBoundEvidence::Unknown]),
        SpatialBoundEvidence::Unknown
    );
    assert_eq!(aggregate_spatial_bounds(&[]), SpatialBoundEvidence::Empty);
    assert!(!SpatialBoundEvidence::Unknown.can_prune_for_query([100.0, 100.0, 101.0, 101.0]));
    assert!(SpatialBoundEvidence::Empty.can_prune_for_query([0.0, 0.0, 1.0, 1.0]));
    assert!(known_a.can_prune_for_query([10.0, 10.0, 11.0, 11.0]));
    assert!(!known_a.can_prune_for_query([5.0, 5.0, 6.0, 6.0]));

    // Legacy aggregate_rg_bounds returns None when any entry is None
    let st_a = RowGroupBboxStat {
        xmin: 0.0,
        ymin: 0.0,
        xmax: 5.0,
        ymax: 5.0,
    };
    assert_eq!(aggregate_rg_bounds(&[Some(st_a), None]), None);
    assert_eq!(
        aggregate_rg_bounds(&[Some(st_a)]),
        Some([0.0, 0.0, 5.0, 5.0])
    );
}
