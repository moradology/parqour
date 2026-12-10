use super::*;
use crate::metadata::{
    ColumnChunkMetaData, ColumnMetaData, ColumnOrder, ColumnStats, CompressionCodec, LeafColumn,
    LogicalType, Repetition, StoredBounds, parse_file_metadata,
};
use crate::test_support::fixture::{FixtureLogicalType, FixtureSchema, ParquetFixtureBuilder};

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
        key_value_metadata_raw: vec![(b"geo".to_vec(), Some(geo_json.to_string().into_bytes()))],
        key_value_metadata: kv,
        column_orders: vec![],
    };
    let parsed = parse_geo_metadata(&fmd).unwrap().unwrap();
    assert_eq!(parsed.primary_column(), "geom");
    let col = parsed.primary().unwrap();
    assert_eq!(col.encoding(), "WKB");
    assert_eq!(col.edges(), Edges::Planar);
    assert_eq!(col.bbox(), Some([500000.0, 4190000.0, 505000.0, 4200000.0]));
    let crs = col.crs_state().declared().unwrap();
    assert!(
        !crs.is_wgs84(),
        "Projected UTM WGS 84 must not match geographic WGS84"
    );
    assert_eq!(crs.authority(), Some("EPSG"));
    assert_eq!(crs.code(), Some(32610));
    assert!(col.covering_bbox().is_some());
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
fn bbox_evidence_rejects_legacy_null_nan_and_undefined_order() {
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
        |lo: f64, hi: f64, null_count: Option<u64>, is_legacy: bool| ColumnChunkMetaData {
            file_path: None,
            meta_data: Some(ColumnMetaData {
                physical_type: PhysicalType::Double,
                encodings: vec![],
                path_in_schema: vec![],
                codec: CompressionCodec::Uncompressed,
                num_values: 2,
                total_uncompressed_size: 16,
                total_compressed_size: 16,
                data_page_offset: 0,
                dictionary_page_offset: None,
                geospatial_statistics: None,
                statistics: Some(ColumnStats {
                    bounds: if is_legacy {
                        StoredBounds::Legacy(lo.to_le_bytes().to_vec(), hi.to_le_bytes().to_vec())
                    } else {
                        StoredBounds::Exact(lo.to_le_bytes().to_vec(), hi.to_le_bytes().to_vec())
                    },
                    null_count,
                    nan_count: Some(0),
                }),
            }),
        };

    let make_rg = |num_rows: u64, null_count: Option<u64>, is_legacy: bool| RowGroupMetaData {
        columns: vec![
            make_col(-10.0, -5.0, null_count, is_legacy),
            make_col(20.0, 25.0, null_count, is_legacy),
            make_col(5.0, 10.0, null_count, is_legacy),
            make_col(30.0, 35.0, null_count, is_legacy),
        ],
        total_byte_size: 64,
        num_rows,
    };

    let meta_ok = FileMetaData {
        version: 2,
        schema: vec![],
        leaves: leaves.clone(),
        num_rows: 2,
        row_groups: vec![],
        key_value_metadata_raw: Vec::new(),
        key_value_metadata: HashMap::new(),
        column_orders: vec![ColumnOrder::TypeDefinedOrder; 4],
    };
    let meta_undef = FileMetaData {
        column_orders: vec![ColumnOrder::Undefined; 4],
        ..meta_ok.clone()
    };

    // Valid modern stats succeed
    let valid_rg = make_rg(2, Some(0), false);
    assert_eq!(
        extract_rg_bbox_evidence(&valid_rg, bbox_cols, &meta_ok),
        SpatialBoundEvidence::KnownOuterBound([-10.0, 20.0, 10.0, 35.0])
    );

    let mut wrapped = make_rg(2, Some(0), false);
    wrapped.columns = vec![
        make_col(0., 179., Some(0), false),
        make_col(0., 0., Some(0), false),
        make_col(-179., 0., Some(0), false),
        make_col(0., 0., Some(0), false),
    ];
    assert_eq!(
        extract_rg_bbox_evidence(&wrapped, bbox_cols, &meta_ok),
        SpatialBoundEvidence::Unknown
    );

    // Legacy min/max stats, all-null row groups and undefined orders are Unknown
    for (rg, meta) in [
        (make_rg(2, Some(0), true), &meta_ok),
        (make_rg(2, Some(2), false), &meta_ok),
        (valid_rg.clone(), &meta_undef),
    ] {
        assert_eq!(
            extract_rg_bbox_evidence(&rg, bbox_cols, meta),
            SpatialBoundEvidence::Unknown
        );
    }
    // Missing bbox columns are Unknown
    assert_eq!(
        extract_rg_bbox_evidence(&valid_rg, None, &meta_ok),
        SpatialBoundEvidence::Unknown
    );
    let empty_rg = make_rg(0, Some(0), false);

    // Partial null_count > 0 or unknown null_count on optional bbox columns must yield Unknown
    let partial_null_rg = make_rg(2, Some(1), false);
    assert_eq!(
        extract_rg_bbox_evidence(&partial_null_rg, bbox_cols, &meta_ok),
        SpatialBoundEvidence::Unknown
    );
    let unknown_null_rg = make_rg(2, None, false);
    assert_eq!(
        extract_rg_bbox_evidence(&unknown_null_rg, bbox_cols, &meta_ok),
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
        extract_rg_bbox_evidence(&nonzero_nan_rg, bbox_cols, &meta_ok),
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
        extract_rg_bbox_evidence(&missing_nan_rg, bbox_cols, &meta_ok),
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
        extract_rg_bbox_evidence(&unknown_null_rg, bbox_cols, &meta_req),
        SpatialBoundEvidence::KnownOuterBound([-10.0, 20.0, 10.0, 35.0])
    );

    // Empty row group yields SpatialBoundEvidence::Empty
    assert_eq!(
        extract_rg_bbox_evidence(&empty_rg, bbox_cols, &meta_ok),
        SpatialBoundEvidence::Empty
    );

    // ColumnOrder::Undefined yields SpatialBoundEvidence::Unknown
    assert_eq!(
        extract_rg_bbox_evidence(&valid_rg, bbox_cols, &meta_undef),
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
}

#[test]
fn native_discovery_and_dual_crs_precedence() {
    let mut builder = ParquetFixtureBuilder::new();
    builder.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 3),
        FixtureSchema::leaf("shape", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::leaf("geometry", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::group("nested", Repetition::Required, 1),
        FixtureSchema::leaf("location", PhysicalType::ByteArray, Repetition::Required),
    ]);
    let (bytes, _) = builder.finish();
    let mut meta = parse_file_metadata(&bytes[4..bytes.len() - 8]).unwrap();
    meta.leaves[0].logical_type = Some(LogicalType::Geography {
        crs: None,
        algorithm: None,
    });
    meta.leaves[2].logical_type = Some(LogicalType::Geometry { crs: None });
    let native = parse_geo_metadata(&meta).unwrap().unwrap();
    assert_eq!(native.primary_column(), "shape");
    assert_eq!(native.columns().len(), 1);
    assert_eq!(native.primary().unwrap().edges(), Edges::Spherical);
    assert!(native.primary().unwrap().crs_state().is_default_crs84());

    meta.leaves[1].logical_type = Some(LogicalType::Geometry {
        crs: Some("OGC:CRS84".into()),
    });
    let native = parse_geo_metadata(&meta).unwrap().unwrap();
    assert_eq!(native.primary_column(), "geometry");
    assert!(
        native
            .primary()
            .unwrap()
            .crs_state()
            .declared()
            .unwrap()
            .is_wgs84()
    );

    let legacy_crs = serde_json::json!({"type":"GeographicCRS","name":"legacy declaration"});
    let native_crs = serde_json::json!({"type":"GeographicCRS","name":"native declaration"});
    meta.key_value_metadata_raw.push((b"geo".to_vec(), Some(serde_json::json!({
        "primary_column": "shape", "columns": { "shape": { "crs": legacy_crs, "bbox":[1,2,3,4] } }
    }).to_string().into_bytes())));
    for (crs, expected) in [
        (None, &legacy_crs),
        (Some("EPSG:4326".into()), &legacy_crs),
        (Some(native_crs.to_string()), &native_crs),
    ] {
        meta.leaves[0].logical_type = Some(LogicalType::Geography {
            crs,
            algorithm: Some(EdgeInterpolationAlgorithm::Vincenty),
        });
        let dual = parse_geo_metadata(&meta).unwrap().unwrap();
        assert_eq!(dual.primary_column(), "shape");
        assert_eq!(dual.columns().len(), 2);
        let shape = dual.primary().unwrap();
        assert_eq!(shape.crs_state().declared().unwrap().raw(), expected);
        assert_eq!(shape.edges(), Edges::Vincenty);
        assert_eq!(shape.bbox(), Some([1., 2., 3., 4.]));
    }
}

#[cfg(feature = "writer")]
#[test]
fn native_evidence_handles_wrap_invalid_bounds_and_covering_fallback() {
    use crate::writer::*;
    let columns = [Column::new(
        "geometry",
        ColumnData::Binary(Values::Required(vec![encode_wkb_point(4., 5.)])),
    )];
    let spec = GeoParquetV11Spec {
        mode: GeoParquetWriteMode::Dual1_1And2_0,
        ..Default::default()
    };
    let bytes = write_geoparquet(
        &columns,
        &spec,
        WriterOptions::default().with_compression(CompressionCodec::Uncompressed),
    )
    .unwrap();
    let mut meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata();
    for (xy, expected) in [
        (
            [170., 2., -170., 5.],
            SpatialBoundEvidence::KnownOuterBound([170., 2., -170., 5.]),
        ),
        ([f64::NAN, 2., 4., 5.], SpatialBoundEvidence::Unknown),
        (
            [3., f64::NEG_INFINITY, 4., 5.],
            SpatialBoundEvidence::Unknown,
        ),
        ([3., 2., f64::INFINITY, 5.], SpatialBoundEvidence::Unknown),
        ([3., 2., 4., f64::NAN], SpatialBoundEvidence::Unknown),
        ([3., 5., 4., 2.], SpatialBoundEvidence::Unknown),
    ] {
        let chunk = meta.row_groups[0].columns[0].meta_data.as_mut().unwrap();
        let bbox = chunk
            .geospatial_statistics
            .as_mut()
            .unwrap()
            .bbox
            .as_mut()
            .unwrap();
        [bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax] = xy;
        let evidence = extract_rg_geospatial_evidence(&meta.row_groups[0], 0, &meta);
        assert_eq!(evidence, expected);
        let index = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
        if expected == SpatialBoundEvidence::Unknown {
            assert_eq!(
                index.row_group_bounds(),
                [SpatialBoundEvidence::KnownOuterBound([4., 5., 4., 5.])]
            );
        } else {
            assert_eq!(index.row_group_bounds(), [expected]);
            assert!(evidence.can_prune_for_query([-2., 2., 2., 5.]));
            assert!(!evidence.can_prune_for_query([-180., 2., -175., 5.]));
        }
    }
    meta.row_groups[0].num_rows = 0;
    assert_eq!(
        extract_rg_geospatial_evidence(&meta.row_groups[0], 0, &meta),
        SpatialBoundEvidence::Empty
    );
}
