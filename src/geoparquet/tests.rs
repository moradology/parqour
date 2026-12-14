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
                "orientation": "counterclockwise",
                "epoch": 2020.5,
                "crs": {
                    "type": "ProjectedCRS",
                    "name": "WGS 84 / UTM zone 10N",
                    "id": { "authority": "EPSG", "code": 32610 }
                },
                "bbox": [500000.0, 4190000.0, 0.0, 505000.0, 4200000.0, 100.0],
                "covering": {
                    "bbox": {
                        "zmin": ["bbox", "zmin"],
                        "zmax": ["bbox", "zmax"],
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
        created_by: None,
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
    assert_eq!(col.orientation(), Some("counterclockwise"));
    assert_eq!(col.epoch(), Some(2020.5));
    assert_eq!(col.z_range(), Some([0., 100.]));
    let covering = col.covering_bbox().unwrap();
    assert_eq!(covering.zmin.as_ref().unwrap(), &["bbox", "zmin"]);
    assert_eq!(covering.zmax.as_ref().unwrap(), &["bbox", "zmax"]);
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
        repeated_def_levels: Vec::new(),
        max_rep_level: 0,
        converted_type: None,
        decimal_params: None,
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
            encrypted: false,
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
                        StoredBounds::Modern(lo.to_le_bytes().to_vec(), hi.to_le_bytes().to_vec())
                    },
                    null_count,
                    nan_count: Some(0),
                    is_min_value_exact: Some(true),
                    is_max_value_exact: Some(true),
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
        created_by: None,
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
    assert!(!SpatialBoundEvidence::Unknown.can_prune_geographic([100.0, 100.0, 101.0, 101.0]));
    assert!(SpatialBoundEvidence::Empty.can_prune_geographic([0.0, 0.0, 1.0, 1.0]));
    assert!(known_a.can_prune_geographic([10.0, 10.0, 11.0, 11.0]));
    assert!(!known_a.can_prune_geographic([5.0, 5.0, 6.0, 6.0]));
    assert!(known_a.can_prune_planar(Bbox2D::new(10.0, 10.0, 11.0, 11.0)));
    assert_eq!(
        known_a.merge_planar(known_b),
        SpatialBoundEvidence::KnownOuterBound([0.0, -1.0, 8.0, 5.0])
    );
    assert_eq!(
        known_a.known_outer_bbox(),
        Some(Bbox2D::new(0.0, 0.0, 5.0, 5.0))
    );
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

#[test]
fn native_spherical_line_keeps_geodesic_bow_and_prunes_all_null_group() {
    use crate::test_support::writer::*;
    let mut line = vec![1];
    line.extend(2u32.to_le_bytes());
    line.extend(2u32.to_le_bytes());
    line.extend([-60., 50., 60., 50.].into_iter().flat_map(f64::to_le_bytes));
    // Write vertex extrema, then mark the column as spherical. The fixture
    // writer otherwise expands spherical line bounds to the entire globe.
    let bytes = write_geoparquet(
        &[Column::binary("geometry", vec![Some(line), None])],
        &GeoParquetSpec::new().with_mode(GeoParquetWriteMode::Native2_0),
        &WriterOptions::default().with_row_group_size(1),
    )
    .unwrap();
    let mut meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata();
    meta.leaves[0].logical_type = Some(LogicalType::Geography {
        crs: None,
        algorithm: Some(EdgeInterpolationAlgorithm::Spherical),
    });
    let index = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
    let query = [-5., 60., 5., 70.];
    assert!(!index.can_prune_row_group(0, query));
    assert!(!index.can_prune_file(query));
    assert_eq!(index.row_group_bounds()[1], SpatialBoundEvidence::Empty);
}

#[test]
fn native_evidence_handles_wrap_invalid_bounds_and_covering_fallback() {
    use crate::test_support::writer::*;
    let columns = [Column::new(
        "geometry",
        ColumnData::Binary(Values::Required(vec![encode_wkb_point(4., 5.)])),
    )];
    let spec = GeoParquetSpec::new().with_mode(GeoParquetWriteMode::Dual1_1And2_0);
    let bytes = write_geoparquet(
        &columns,
        &spec,
        &WriterOptions::default().with_compression(CompressionCodec::Uncompressed),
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
        let evidence = extract_rg_geospatial_evidence(&meta.row_groups[0], 0);
        assert_eq!(evidence, expected);
        let index = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
        if expected == SpatialBoundEvidence::Unknown {
            assert_eq!(
                index.row_group_bounds(),
                [SpatialBoundEvidence::KnownOuterBound([4., 5., 4., 5.])]
            );
        } else {
            assert_eq!(index.row_group_bounds(), [expected]);
            assert!(evidence.can_prune_geographic([-2., 2., 2., 5.]));
            assert!(!evidence.can_prune_geographic([-180., 2., -175., 5.]));
        }
    }
    meta.row_groups[0].num_rows = 0;
    assert_eq!(
        extract_rg_geospatial_evidence(&meta.row_groups[0], 0),
        SpatialBoundEvidence::Empty
    );
}

#[test]
fn spatial_pruning_rejects_mismatched_column_cardinality() {
    use crate::test_support::writer::*;
    let bytes = write_geoparquet(
        &[Column::new(
            "geometry",
            ColumnData::Binary(Values::Optional(vec![
                Some(encode_wkb_point(4., 5.)),
                Some(encode_wkb_point(4., 7.)),
            ])),
        )],
        &GeoParquetSpec::new().with_mode(GeoParquetWriteMode::Dual1_1And2_0),
        &WriterOptions::default().with_compression(CompressionCodec::Uncompressed),
    )
    .unwrap();
    let base_meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .metadata()
        .clone();
    let bbox_cols = find_bbox_cols(
        &base_meta,
        parse_geo_metadata(&base_meta)
            .unwrap()
            .as_ref()
            .and_then(|g| g.primary())
            .and_then(GeoColumnMeta::covering_bbox),
    );
    assert!(bbox_cols.is_some());
    // Baseline: unmodified Dual1_1And2_0 fixture produces KnownOuterBound via both native
    // geospatial stats and covering bbox stats.
    assert_eq!(
        extract_rg_geospatial_evidence(&base_meta.row_groups[0], 0),
        SpatialBoundEvidence::KnownOuterBound([4., 5., 4., 7.])
    );
    assert_eq!(
        extract_rg_bbox_evidence(&base_meta.row_groups[0], bbox_cols, &base_meta),
        SpatialBoundEvidence::KnownOuterBound([4., 5., 4., 7.])
    );

    // 1. Nonempty row group with zero-value geometry chunk (`num_values == 0`, `null_count == 0`):
    //    must NOT return `Empty`, and `GeoParquetSpatialIndex` must not prune via covering either.
    let mut zero_geom = base_meta.clone();
    {
        let cm = zero_geom.row_groups[0].columns[0]
            .meta_data
            .as_mut()
            .unwrap();
        cm.num_values = 0;
        cm.geospatial_statistics = None;
        cm.statistics = Some(ColumnStats {
            null_count: Some(0),
            ..Default::default()
        });
    }
    assert_eq!(
        extract_rg_geospatial_evidence(&zero_geom.row_groups[0], 0),
        SpatialBoundEvidence::Unknown
    );
    let idx = GeoParquetSpatialIndex::from_meta(&zero_geom).unwrap();
    assert_eq!(idx.row_group_bounds(), [SpatialBoundEvidence::Unknown]);

    // 2. Nonempty row group with partial geometry chunk (`num_values == 1` vs `num_rows == 2`)
    //    and valid native geospatial bbox: must return `Unknown` in both paths.
    let mut partial_geom = base_meta.clone();
    partial_geom.row_groups[0].columns[0]
        .meta_data
        .as_mut()
        .unwrap()
        .num_values = 1;
    assert_eq!(
        extract_rg_geospatial_evidence(&partial_geom.row_groups[0], 0),
        SpatialBoundEvidence::Unknown
    );
    let idx = GeoParquetSpatialIndex::from_meta(&partial_geom).unwrap();
    assert_eq!(idx.row_group_bounds(), [SpatialBoundEvidence::Unknown]);

    // 3. Nonempty row group with missing geometry `ColumnMetaData` and intact covering stats:
    //    must return `Unknown` (never fall through to covering).
    let mut missing_geom_meta = base_meta.clone();
    missing_geom_meta.row_groups[0].columns[0].meta_data = None;
    assert_eq!(
        extract_rg_geospatial_evidence(&missing_geom_meta.row_groups[0], 0),
        SpatialBoundEvidence::Unknown
    );
    let idx = GeoParquetSpatialIndex::from_meta(&missing_geom_meta).unwrap();
    assert_eq!(idx.row_group_bounds(), [SpatialBoundEvidence::Unknown]);

    // 4. Repeated geometry leaf (`max_rep_level > 0`) with intact covering stats:
    //    must return `Unknown` conservatively.
    let mut repeated_geom = base_meta.clone();
    repeated_geom.leaves[0].max_rep_level = 1;
    let idx = GeoParquetSpatialIndex::from_meta(&repeated_geom).unwrap();
    assert_eq!(idx.row_group_bounds(), [SpatialBoundEvidence::Unknown]);

    // 5. Partially populated covering bbox column (`num_values == 1` vs `num_rows == 2`):
    //    must yield `Unknown` instead of trusting incomplete extrema.
    let mut partial_bbox = base_meta.clone();
    partial_bbox.row_groups[0].columns[0]
        .meta_data
        .as_mut()
        .unwrap()
        .geospatial_statistics = None;
    let xmin_leaf = bbox_cols.unwrap().xmin;
    partial_bbox.row_groups[0].columns[xmin_leaf]
        .meta_data
        .as_mut()
        .unwrap()
        .num_values = 1;
    assert_eq!(
        extract_rg_bbox_evidence(&partial_bbox.row_groups[0], bbox_cols, &partial_bbox),
        SpatialBoundEvidence::Unknown
    );
    let idx = GeoParquetSpatialIndex::from_meta(&partial_bbox).unwrap();
    assert_eq!(idx.row_group_bounds(), [SpatialBoundEvidence::Unknown]);

    // 6. Oversized bbox column (`num_values == 3` vs `num_rows == 2`): also `Unknown`.
    partial_bbox.row_groups[0].columns[xmin_leaf]
        .meta_data
        .as_mut()
        .unwrap()
        .num_values = 3;
    assert_eq!(
        extract_rg_bbox_evidence(&partial_bbox.row_groups[0], bbox_cols, &partial_bbox),
        SpatialBoundEvidence::Unknown
    );
}

#[test]
fn only_selected_geometry_owns_its_covering() {
    use crate::test_support::writer::*;
    let points = |name, x| {
        Column::new(
            name,
            ColumnData::Binary(Values::Required(vec![encode_wkb_point(x, 5.)])),
        )
    };
    let bytes = write_geoparquet(
        &[points("geometry", -20.), points("other", 80.)],
        &GeoParquetSpec::new().with_primary_column("other"),
        &WriterOptions::default().with_compression(CompressionCodec::Uncompressed),
    )
    .unwrap();
    let mut meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata();
    let mut geo: Value = serde_json::from_str(&meta.key_value_metadata["geo"]).unwrap();
    geo["primary_column"] = "geometry".into();
    geo["columns"]["geometry"] = serde_json::json!({"encoding":"WKB"});
    let other = geo["columns"]
        .as_object_mut()
        .unwrap()
        .remove("other")
        .unwrap();
    let query = [-21., 4., -19., 6.];
    for flat in [false, true] {
        if flat {
            for leaf in &mut meta.leaves {
                if leaf.path.len() == 2 {
                    leaf.path.remove(0);
                }
            }
        }
        for covering in [
            Value::Null,
            serde_json::json!({"bbox":{
                "xmin":["wrong","xmin"],"ymin":["wrong","ymin"],"xmax":["wrong","xmax"],"ymax":["wrong","ymax"]
            }}),
        ] {
            geo["columns"]["geometry"]["covering"] = covering;
            set_geo_kv(&mut meta, geo.to_string());
            let index = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
            assert_eq!(index.bbox_cols(), None);
            assert!(!index.can_prune_row_group(0, query));
            assert!(!index.can_prune_file(query));
            let legacy = GeoParquetSpatialIndex::from_meta_with_heuristic_bbox(&meta).unwrap();
            assert!(legacy.can_prune_row_group(0, query));
            assert_eq!(legacy.bbox_cols(), find_bbox_cols_heuristic(&meta));
        }
        if !flat {
            geo["columns"]["other"] = other.clone();
            set_geo_kv(&mut meta, geo.to_string());
            let index = GeoParquetSpatialIndex::for_column(&meta, "other").unwrap();
            assert!(index.crs_state().unwrap().is_wgs84());
            assert!(index.can_prune_row_group(0, query));
            assert!(index.can_prune_file(query));
            assert!(!index.can_prune_row_group(0, [80., 5., 80., 5.]));
            assert_eq!(find_bbox_cols_heuristic(&meta), None);
            assert_eq!(
                GeoParquetSpatialIndex::for_column(&meta, "absent")
                    .unwrap_err()
                    .kind(),
                crate::ErrorKind::NotFound
            );
            let leaf = index.bbox_cols().unwrap().xmin;
            meta.leaves[leaf].max_rep_level = 1;
            assert!(
                GeoParquetSpatialIndex::for_column(&meta, "other")
                    .unwrap()
                    .bbox_cols()
                    .is_none()
            );
            meta.leaves[leaf].max_rep_level = 0;
            geo["columns"].as_object_mut().unwrap().remove("other");
        }
    }
}

fn set_geo_kv(meta: &mut FileMetaData, geo: String) {
    meta.key_value_metadata_raw.retain(|(k, _)| k != b"geo");
    meta.key_value_metadata_raw
        .push((b"geo".to_vec(), Some(geo.as_bytes().to_vec())));
    meta.key_value_metadata.insert("geo".into(), geo);
}

#[test]
fn schema_validation_checks_primary_and_root_scalar_wkb() {
    let mut builder = ParquetFixtureBuilder::new();
    builder.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 1),
        FixtureSchema::leaf("geom", PhysicalType::ByteArray, Repetition::Optional),
    ]);
    let (bytes, _) = builder.finish();
    let mut meta = parse_file_metadata(&bytes[4..bytes.len() - 8]).unwrap();
    set_geo_kv(
        &mut meta,
        r#"{"primary_column":"geom","columns":{"geom":{"encoding":"WKB"}}}"#.into(),
    );
    let mut geo = parse_geo_metadata(&meta).unwrap().unwrap();
    validate_geo_schema(&meta, &geo).unwrap();
    geo.primary_column = "other".into();
    assert!(validate_geo_schema(&meta, &geo).is_err());
    geo.primary_column = "geom".into();
    meta.leaves[0].physical_type = PhysicalType::Double;
    assert!(validate_geo_schema(&meta, &geo).is_err());
    meta.leaves[0].physical_type = PhysicalType::ByteArray;
    meta.leaves[0].max_rep_level = 1;
    assert!(validate_geo_schema(&meta, &geo).is_err());
    meta.leaves[0].max_rep_level = 0;
    meta.leaves[0].path.insert(0, "nested".into());
    assert!(validate_geo_schema(&meta, &geo).is_err());
    geo.columns.clear();
    validate_geo_schema(&meta, &geo).unwrap();
}

#[test]
fn native_index_merges_and_queries_in_the_selected_crs() {
    use crate::test_support::writer::*;
    let columns = [
        Column::binary("geometry", vec![encode_wkb_point(175., 0.); 2]),
        Column::binary("other", vec![encode_wkb_point(0., 0.); 2]),
    ];
    let bytes = write_geoparquet(
        &columns,
        &GeoParquetSpec::new().with_mode(GeoParquetWriteMode::Native2_0),
        &WriterOptions::default().with_row_group_size(1),
    )
    .unwrap();
    let mut meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata();
    for (rg, coords) in meta
        .row_groups
        .iter_mut()
        .zip([[170., -10., -170., 10.], [175., -5., -165., 15.]])
    {
        let bbox = rg.columns[0]
            .meta_data
            .as_mut()
            .unwrap()
            .geospatial_statistics
            .as_mut()
            .unwrap()
            .bbox
            .as_mut()
            .unwrap();
        [bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax] = coords;
    }
    let geo = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
    assert_eq!(
        geo.file_bounds().known_outer_bound(),
        Some([170., -10., -165., 15.])
    );
    for q in [
        [180., 0., 180., 0.],
        [-180., 0., -180., 0.],
        [179., 1., -179., 2.],
    ] {
        assert!(!geo.can_prune_file(q));
        assert!(!geo.can_prune_row_group(0, q));
    }
    let greenwich = [-1., 0., 1., 1.];
    assert!(geo.can_prune_file(greenwich));
    assert!(geo.can_prune_row_group(0, greenwich));
    // Make the native column secondary. Its native statistics still belong to it alone.
    set_geo_kv(
        &mut meta,
        serde_json::json!({
            "primary_column": "other", "columns": {"other": {"encoding": "WKB", "bbox": [0.,0.,0.,0.]}}
        })
        .to_string(),
    );
    assert!(
        !GeoParquetSpatialIndex::from_meta(&meta)
            .unwrap()
            .can_prune_file(greenwich)
    );
    let secondary = GeoParquetSpatialIndex::for_column(&meta, "geometry").unwrap();
    assert_eq!(secondary.row_group_bounds(), geo.row_group_bounds());
    assert_eq!(secondary.file_bounds(), geo.file_bounds());
    for crs in [Value::Null, "EPSG:3857".into(), "EPSG:32610".into()] {
        set_geo_kv(
            &mut meta,
            serde_json::json!({"columns":{"geometry":{"crs":crs}}}).to_string(),
        );
        let planar = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
        assert!(!planar.can_prune_row_group(0, greenwich));
        assert!(!planar.can_prune_file(greenwich));
        let bbox = SpatialBoundEvidence::KnownOuterBound([500000., 1000., 510000., 2000.]);
        assert!(planar.can_prune(bbox, Bbox2D::from(greenwich)));
        assert!(!planar.can_prune(bbox, Bbox2D::new(520000., 2100., 490000., 3000.)));
    }
}

#[test]
fn geographic_bounds_share_poles_and_dateline_endpoints() {
    for pole in [-90., 90.] {
        let point = SpatialBoundEvidence::KnownOuterBound([0., pole, 0., pole]);
        assert!(!point.can_prune_geographic([130., pole, 140., pole]));
        assert!(point.can_prune_geographic([130., -1., 140., 1.]));
    }
    let east = SpatialBoundEvidence::KnownOuterBound([170., 0., 180., 1.]);
    assert!(!east.can_prune_geographic([-180., 0., -170., 1.]));
    let wide = SpatialBoundEvidence::KnownOuterBound([-170., 0., 170., 1.]);
    let wrapped = SpatialBoundEvidence::KnownOuterBound([165., 0., -165., 1.]);
    assert_eq!(
        wide.merge_geographic(wrapped).known_outer_bound(),
        Some([-180., 0., 180., 1.])
    );
}

#[test]
fn non_wgs84_geographic_and_unresolved_crs_pruning_semantics() {
    use crate::test_support::writer::*;

    // Point on the +180° meridian at latitude 10°.
    let bytes = write_geoparquet(
        &[Column::binary(
            "geometry",
            vec![encode_wkb_point(180., 10.)],
        )],
        &GeoParquetSpec::new().with_mode(GeoParquetWriteMode::Dual1_1And2_0),
        &WriterOptions::default().with_compression(CompressionCodec::Uncompressed),
    )
    .unwrap();
    let mut meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata();

    let same_meridian = [-180., 10., -180., 10.];
    let disjoint_lon = [0., 10., 10., 10.];
    let disjoint_lat = [180., 30., 180., 40.];

    // Recognized non-WGS84 geographic CRSs in degrees (string, PROJJSON, CompoundCRS):
    // +180° and -180° at the same latitude MUST NOT be pruned; disjoint lon/lat CAN be pruned.
    let nad83_projjson = serde_json::json!({
        "type": "GeographicCRS",
        "name": "NAD83",
        "coordinate_system": {
            "subtype": "ellipsoidal",
            "axis": [
                {"name": "Geodetic longitude", "direction": "east", "unit": "degree"},
                {"name": "Geodetic latitude", "direction": "north", "unit": "degree"}
            ]
        },
        "id": {"authority": "EPSG", "code": 4269}
    });
    let custom_deg_projjson = serde_json::json!({
        "type": "GeographicCRS",
        "name": "Custom Ellipsoid",
        "coordinate_system": {
            "subtype": "ellipsoidal",
            "axis": [
                {"name": "Lon", "direction": "east", "unit": {"type": "AngularUnit", "name": "degree", "conversion_factor": 0.017453292519943295}},
                {"name": "Lat", "direction": "north", "unit": "degree"}
            ]
        }
    });
    let compound_nad83 = serde_json::json!({
        "type": "CompoundCRS",
        "name": "NAD83 + NAVD88",
        "components": [nad83_projjson, {"type": "VerticalCRS", "name": "NAVD88"}]
    });
    for crs in [
        serde_json::json!("EPSG:4269"),
        serde_json::json!("EPSG:4258"),
        serde_json::json!("OGC:CRS83"),
        nad83_projjson,
        custom_deg_projjson,
        compound_nad83,
    ] {
        set_geo_kv(
            &mut meta,
            serde_json::json!({
                "primary_column": "geometry",
                "columns": {"geometry": {"encoding": "WKB", "crs": crs, "bbox": [180., 10., 180., 10.]}}
            })
            .to_string(),
        );
        let index = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
        assert!(
            !index.can_prune_row_group(0, same_meridian),
            "geographic CRS {crs} must not prune +180 vs -180 row group"
        );
        assert!(
            !index.can_prune_file(same_meridian),
            "geographic CRS {crs} must not prune +180 vs -180 file"
        );
        assert!(
            index.can_prune_row_group(0, disjoint_lon),
            "geographic CRS {crs} should prune disjoint longitude"
        );
        assert!(index.can_prune_file(disjoint_lon));
        assert!(index.can_prune_row_group(0, disjoint_lat));
        assert!(index.can_prune_file(disjoint_lat));
    }

    // Unresolved CRSs (null, unrecognized authority code, non-degree GeographicCRS):
    // decline longitude/X-based pruning, while still allowing Y-based pruning.
    let grad_geog = serde_json::json!({
        "type": "GeographicCRS",
        "name": "NTF (Paris)",
        "coordinate_system": {
            "subtype": "ellipsoidal",
            "axis": [
                {"name": "Lon", "direction": "east", "unit": "grad"},
                {"name": "Lat", "direction": "north", "unit": "grad"}
            ]
        },
        "id": {"authority": "EPSG", "code": 4807}
    });
    for crs in [
        Value::Null,
        serde_json::json!("EPSG:99999"),
        serde_json::json!("EPSG:4807"),
        grad_geog,
    ] {
        set_geo_kv(
            &mut meta,
            serde_json::json!({
                "primary_column": "geometry",
                "columns": {"geometry": {"encoding": "WKB", "crs": crs, "bbox": [180., 10., 180., 10.]}}
            })
            .to_string(),
        );
        let index = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
        assert!(
            !index.can_prune_row_group(0, same_meridian),
            "unresolved CRS {crs} must not prune +180 vs -180 row group"
        );
        assert!(
            !index.can_prune_file(same_meridian),
            "unresolved CRS {crs} must not prune +180 vs -180 file"
        );
        assert!(
            !index.can_prune_row_group(0, disjoint_lon),
            "unresolved CRS {crs} must decline longitude-only pruning"
        );
        assert!(!index.can_prune_file(disjoint_lon));
        assert!(
            index.can_prune_row_group(0, disjoint_lat),
            "unresolved CRS {crs} may still prune disjoint latitude/Y"
        );
        assert!(index.can_prune_file(disjoint_lat));
    }

    // Recognized projected/planar CRS can prune on X as well as Y.
    for crs in [
        serde_json::json!("EPSG:3857"),
        serde_json::json!({"type": "ProjectedCRS", "name": "Custom Projected"}),
    ] {
        set_geo_kv(
            &mut meta,
            serde_json::json!({
                "primary_column": "geometry",
                "columns": {"geometry": {"encoding": "WKB", "crs": crs, "bbox": [180., 10., 180., 10.]}}
            })
            .to_string(),
        );
        let index = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
        assert!(index.can_prune_row_group(0, same_meridian));
        assert!(index.can_prune_file(same_meridian));
        assert!(index.can_prune_row_group(0, disjoint_lon));
        assert!(index.can_prune_row_group(0, disjoint_lat));
    }
}

#[test]
fn separated_covering_boxes_use_the_selected_crs_and_file_extent() {
    use crate::test_support::writer::*;
    let bytes = write_geoparquet(
        &[Column::binary(
            "geometry",
            vec![
                encode_wkb_point(10., 5.),
                encode_wkb_point(20., 8.),
                encode_wkb_point(50., 5.),
                encode_wkb_point(60., 8.),
            ],
        )],
        &GeoParquetSpec::new().with_mode(GeoParquetWriteMode::V1_1),
        &WriterOptions::default()
            .with_row_group_size(2)
            .with_compression(CompressionCodec::Uncompressed),
    )
    .unwrap();
    let mut meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata();
    let original: Value = serde_json::from_str(&meta.key_value_metadata["geo"]).unwrap();
    for (crs, file_bbox, tight) in [
        ("EPSG:3857", Value::Null, true),
        ("OGC:CRS84", serde_json::json!([10., 5., 60., 8.]), true),
        ("OGC:CRS84", serde_json::json!([-180., 5., 60., 8.]), true),
        ("OGC:CRS84", serde_json::json!([10., 5., 180., 8.]), true),
        ("OGC:CRS84", serde_json::json!([-180., 5., 180., 8.]), false),
        ("OGC:CRS84", serde_json::json!([5., 5., -5., 8.]), false),
        ("OGC:CRS84", Value::Null, false),
    ] {
        let mut geo = original.clone();
        let col = &mut geo["columns"]["geometry"];
        col["crs"] = crs.into();
        if file_bbox.is_null() {
            col.as_object_mut().unwrap().remove("bbox");
        } else {
            col["bbox"] = file_bbox;
        }
        set_geo_kv(&mut meta, geo.to_string());
        let index = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
        let query = [10., 5., 20., 8.];
        assert!(!index.can_prune_row_group(0, query));
        assert_eq!(index.can_prune_row_group(1, query), tight);
        assert!(index.can_prune_row_group(0, [0., 9., 10., 10.]));
    }
}

#[test]
fn covering_with_a_wrapping_feature_retains_both_dateline_endpoints() {
    use crate::test_support::writer::*;
    let geometry = Column::binary(
        "geometry",
        vec![
            encode_wkb_polygon(&[vec![[179., 3.], [-179., 3.], [-179., 5.], [179., 3.]]]),
            encode_wkb_point(0., 4.),
        ],
    );
    let boxes = Column::bbox("bbox", [[179., 3., -179., 5.], [0., 4., 0., 4.]]);
    let bytes = write_geoparquet(
        &[geometry, boxes],
        &GeoParquetSpec::new().with_bbox([-180., 3., 180., 5.]),
        &WriterOptions::default().with_compression(CompressionCodec::Uncompressed),
    )
    .unwrap();
    let mut meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata();
    let mut geo: Value = serde_json::from_str(&meta.key_value_metadata["geo"]).unwrap();
    geo["columns"]["geometry"]
        .as_object_mut()
        .unwrap()
        .remove("bbox");
    set_geo_kv(&mut meta, geo.to_string());
    let index = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
    for query in [
        [179.5, 3., -179.5, 5.],
        [180., 4., 180., 4.],
        [-180., 4., -180., 4.],
        [0., 4., 0., 4.],
    ] {
        assert!(!index.can_prune_row_group(0, query));
        assert!(!index.can_prune_file(query));
    }
    assert!(index.can_prune_row_group(0, [179., 6., -179., 7.]));
    assert!(index.can_prune_file([179., 6., -179., 7.]));
    geo["columns"]["geometry"]["edges"] = "spherical".into();
    set_geo_kv(&mut meta, geo.to_string());
    let spherical = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
    assert_eq!(
        spherical.row_group_bounds(),
        &[SpatialBoundEvidence::Unknown]
    );
    assert!(!spherical.can_prune_file([179., 6., -179., 7.]));
}

#[test]
fn disconnected_features_may_have_a_wrapped_extent_inside_an_ordinary_file_bbox() {
    use crate::test_support::writer::*;
    use crate::wkb::{WkbCoord, WkbDims, WkbGeometry, encode_wkb};
    let multi = WkbGeometry::MultiPoint(vec![
        Some(WkbCoord::xy(179., 4.)),
        Some(WkbCoord::xy(-179., 4.)),
    ]);
    let geometry = Column::binary(
        "geometry",
        vec![
            encode_wkb(&multi, WkbDims::Xy, None).unwrap(),
            encode_wkb_point(0., 4.),
        ],
    );
    let boxes = Column::bbox("bbox", [[179., 4., -179., 4.], [0., 4., 0., 4.]]);
    let bytes = write_geoparquet(
        &[geometry, boxes],
        &GeoParquetSpec::new(),
        &WriterOptions::default().with_compression(CompressionCodec::Uncompressed),
    )
    .unwrap();
    let file = crate::ParquetFile::from_slice(&bytes).unwrap();
    let index = GeoParquetSpatialIndex::from_meta(file.metadata()).unwrap();
    assert_eq!(
        index.file_bounds().known_outer_bound(),
        Some([-179., 4., 179., 4.])
    );
    assert_eq!(index.row_group_bounds()[0], index.file_bounds());
    assert!(index.can_prune_row_group(0, [180., 4., 180., 4.]));
    for x in [-179., 0., 179.] {
        assert!(!index.can_prune_row_group(0, [x, 4., x, 4.]));
    }
}

#[test]
fn wrapping_coverings_share_a_dateline_interval() {
    use crate::test_support::writer::*;
    let points = [[170., 2., -175., 5.], [179., 3., -169., 6.]];
    let rows =
        points.map(|[w, s, e, n]| encode_wkb_polygon(&[vec![[w, s], [e, s], [e, n], [w, s]]]));
    let bytes = write_geoparquet(
        &[
            Column::binary("geometry", rows.to_vec()),
            Column::bbox("bbox", points),
        ],
        &GeoParquetSpec::new().with_bbox([170., 2., -169., 6.]),
        &WriterOptions::default(),
    )
    .unwrap();
    let file = crate::ParquetFile::from_slice(&bytes).unwrap();
    let index = GeoParquetSpatialIndex::from_meta(file.metadata()).unwrap();
    assert_eq!(
        index.row_group_bounds()[0].known_outer_bound(),
        Some([170., 2., -169., 6.])
    );
    assert!(index.can_prune_row_group(0, [0., 4., 0., 4.]));
    for x in [170., -169., 180., -180.] {
        assert!(!index.can_prune_row_group(0, [x, 4., x, 4.]));
    }
}

#[test]
fn native_projjson_key_reference_and_empty_crs_resolution() {
    use crate::test_support::writer::*;
    let bytes = write_geoparquet(
        &[Column::binary(
            "geometry",
            vec![encode_wkb_point(-122.4, 37.7)],
        )],
        &GeoParquetSpec::new()
            .with_mode(GeoParquetWriteMode::Native2_0)
            .without_bbox_column(),
        &WriterOptions::default(),
    )
    .unwrap();
    let base_meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata();

    // 1. Empty native CRS string defaults to OGC:CRS84 (same as unset).
    let mut empty_crs = base_meta.clone();
    empty_crs.leaves[0].logical_type = Some(LogicalType::Geometry {
        crs: Some(String::new()),
    });
    let idx = GeoParquetSpatialIndex::from_meta(&empty_crs).unwrap();
    assert_eq!(idx.crs_state(), Some(&GeoCrsState::DefaultCrs84));
    assert!(idx.can_prune_row_group(0, [10., 37., 20., 38.]));

    // 2. Whitespace-only native CRS string is still rejected.
    let mut ws_crs = base_meta.clone();
    ws_crs.leaves[0].logical_type = Some(LogicalType::Geometry {
        crs: Some("   ".to_owned()),
    });
    assert!(matches!(
        parse_geo_metadata(&ws_crs),
        Err(ParquetError::Corrupt { .. })
    ));

    // 3. `projjson:<key_name>` resolves PROJJSON from raw file key-value metadata.
    let mut ref_meta = base_meta.clone();
    ref_meta.leaves[0].logical_type = Some(LogicalType::Geometry {
        crs: Some("projjson:my_crs".to_owned()),
    });
    ref_meta.key_value_metadata_raw.push((
        b"my_crs".to_vec(),
        Some(
            br#"{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","id":{"authority":"EPSG","code":3857}}"#
                .to_vec(),
        ),
    ));
    let idx = GeoParquetSpatialIndex::from_meta(&ref_meta).unwrap();
    let crs = idx.crs_state().unwrap().declared().unwrap();
    assert_eq!(crs.authority(), Some("EPSG"));
    assert_eq!(crs.code(), Some(3857));
    assert_eq!(crs.crs_type(), Some("ProjectedCRS"));
    assert!(idx.can_prune_row_group(0, [10., 37., 20., 38.]));

    // 4. Non-UTF-8 bytes in the referenced PROJJSON key are rejected as Corrupt.
    let mut bad_utf8 = base_meta;
    bad_utf8.leaves[0].logical_type = Some(LogicalType::Geometry {
        crs: Some("projjson:bad_utf8".to_owned()),
    });
    bad_utf8
        .key_value_metadata_raw
        .push((b"bad_utf8".to_vec(), Some(vec![0xFF, 0xFE])));
    assert!(matches!(
        parse_geo_metadata(&bad_utf8),
        Err(ParquetError::Corrupt { .. })
    ));
}

#[test]
fn unresolved_crs_multi_row_prunes_disjoint_y_conservatively() {
    use crate::test_support::writer::*;

    // Two row groups, each containing two disjoint-X points so `max_west > min_east`:
    // RG 0: Y=[0, 0], X in {0, 1}
    // RG 1: Y=[5, 5], X in {0, 1}
    let cols = [
        Column::binary(
            "geometry",
            vec![
                encode_wkb_point(0.0, 0.0),
                encode_wkb_point(1.0, 0.0),
                encode_wkb_point(0.0, 5.0),
                encode_wkb_point(1.0, 5.0),
            ],
        ),
        Column::bbox(
            "bbox",
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 5.0, 0.0, 5.0],
                [1.0, 5.0, 1.0, 5.0],
            ],
        ),
    ];
    let make_geo = |crs: Value, edges: Option<&str>| {
        let mut geom_col = serde_json::json!({
            "encoding": "WKB",
            "geometry_types": ["Point"],
            "crs": crs,
            "covering": {
                "bbox": {
                    "xmin": ["bbox", "xmin"],
                    "ymin": ["bbox", "ymin"],
                    "xmax": ["bbox", "xmax"],
                    "ymax": ["bbox", "ymax"]
                }
            }
        });
        if let Some(e) = edges {
            geom_col["edges"] = Value::String(e.to_owned());
        }
        serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": { "geometry": geom_col }
        })
        .to_string()
    };

    let bytes = write_parquet(
        &cols,
        &WriterOptions::default()
            .with_row_group_size(2)
            .with_key_value("geo", make_geo(Value::Null, None)),
    )
    .unwrap();
    let base_meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata();

    for crs in [Value::Null, serde_json::json!("EPSG:99999")] {
        let mut meta = base_meta.clone();
        set_geo_kv(&mut meta, make_geo(crs.clone(), None));
        let idx = GeoParquetSpatialIndex::from_meta(&meta).unwrap();

        // 2D outer bounds remain Unknown because X could wrap under an unresolved CRS.
        assert_eq!(
            idx.row_group_bounds(),
            &[SpatialBoundEvidence::Unknown, SpatialBoundEvidence::Unknown]
        );
        assert_eq!(idx.file_bounds(), SpatialBoundEvidence::Unknown);

        // Demonstrably disjoint Y queries are pruned at row-group and file level.
        assert!(idx.can_prune_row_group(0, [0.0, 10.0, 1.0, 20.0]));
        assert!(idx.can_prune_row_group(1, [0.0, 10.0, 1.0, 20.0]));
        assert!(idx.can_prune_file([0.0, 10.0, 1.0, 20.0]));
        assert!(idx.can_prune_row_group(0, [0.0, 2.0, 1.0, 3.0]));
        assert!(idx.can_prune_row_group(1, [0.0, 2.0, 1.0, 3.0]));
        // File Y spans [0, 5], so [2, 3] is NOT pruned at file level.
        assert!(!idx.can_prune_file([0.0, 2.0, 1.0, 3.0]));

        // Overlapping Y with disjoint X is NEVER pruned conservatively.
        assert!(!idx.can_prune_row_group(0, [100.0, 0.0, 110.0, 0.0]));
        assert!(!idx.can_prune_row_group(1, [100.0, 5.0, 110.0, 5.0]));
        assert!(!idx.can_prune_file([100.0, 0.0, 110.0, 5.0]));

        // Boundary-touching Y, inverted query X, and non-finite queries are NOT pruned.
        assert!(!idx.can_prune_row_group(0, [0.0, 0.0, 1.0, 10.0]));
        assert!(!idx.can_prune_row_group(0, [10.0, 10.0, 0.0, 20.0]));
        assert!(!idx.can_prune_row_group(0, [0.0, f64::NAN, 1.0, 20.0]));
    }

    // Spherical edges must not prune even on disjoint Y.
    let mut spherical_meta = base_meta.clone();
    set_geo_kv(
        &mut spherical_meta,
        make_geo(Value::Null, Some("spherical")),
    );
    let spherical_idx = GeoParquetSpatialIndex::from_meta(&spherical_meta).unwrap();
    assert!(!spherical_idx.can_prune_row_group(0, [0.0, 10.0, 1.0, 20.0]));
    assert!(!spherical_idx.can_prune_file([0.0, 10.0, 1.0, 20.0]));

    // Preserved validity guards on RG 0 (null, NaN, cardinality, undefined column order):
    // corrupting RG 0 must prevent pruning RG 0 AND prevent file-level pruning, while RG 1
    // remains prunable on disjoint Y.
    let bbox_cols = GeoParquetSpatialIndex::from_meta(&base_meta)
        .unwrap()
        .bbox_cols()
        .unwrap();

    // 1. Non-zero null_count on xmin
    let mut null_meta = base_meta.clone();
    null_meta.row_groups[0].columns[bbox_cols.xmin]
        .meta_data
        .as_mut()
        .unwrap()
        .statistics
        .as_mut()
        .unwrap()
        .null_count = Some(1);
    let null_idx = GeoParquetSpatialIndex::from_meta(&null_meta).unwrap();
    assert!(!null_idx.can_prune_row_group(0, [0.0, 10.0, 1.0, 20.0]));
    assert!(null_idx.can_prune_row_group(1, [0.0, 10.0, 1.0, 20.0]));
    assert!(!null_idx.can_prune_file([0.0, 10.0, 1.0, 20.0]));

    // 2. Absent nan_count on ymin
    let mut nan_meta = base_meta.clone();
    nan_meta.row_groups[0].columns[bbox_cols.ymin]
        .meta_data
        .as_mut()
        .unwrap()
        .statistics
        .as_mut()
        .unwrap()
        .nan_count = None;
    let nan_idx = GeoParquetSpatialIndex::from_meta(&nan_meta).unwrap();
    assert!(!nan_idx.can_prune_row_group(0, [0.0, 10.0, 1.0, 20.0]));
    assert!(!nan_idx.can_prune_file([0.0, 10.0, 1.0, 20.0]));

    // 3. Mismatched cardinality on ymax
    let mut card_meta = base_meta.clone();
    card_meta.row_groups[0].columns[bbox_cols.ymax]
        .meta_data
        .as_mut()
        .unwrap()
        .num_values = 1;
    let card_idx = GeoParquetSpatialIndex::from_meta(&card_meta).unwrap();
    assert!(!card_idx.can_prune_row_group(0, [0.0, 10.0, 1.0, 20.0]));
    assert!(!card_idx.can_prune_file([0.0, 10.0, 1.0, 20.0]));

    // 4. ColumnOrder::Undefined on ymin
    let mut order_meta = base_meta;
    order_meta.column_orders[bbox_cols.ymin] = ColumnOrder::Undefined;
    let order_idx = GeoParquetSpatialIndex::from_meta(&order_meta).unwrap();
    assert!(!order_idx.can_prune_row_group(0, [0.0, 10.0, 1.0, 20.0]));
    assert!(!order_idx.can_prune_file([0.0, 10.0, 1.0, 20.0]));
}

#[test]
fn geo_bbox_float_roundtrip_preserves_exact_f64_bits() {
    let exact = 12.345678901234587_f64;
    let raw = format!(
        r#"{{"version":"1.1.0","primary_column":"geometry","columns":{{"geometry":{{"encoding":"WKB","bbox":[{exact},0.0,13.0,1.0]}}}}}}"#
    );
    let parsed = parse_legacy_geo(&raw).unwrap();
    let bbox = parsed.primary().unwrap().bbox().unwrap();
    assert_eq!(bbox[0].to_bits(), exact.to_bits());
}

#[test]
fn intersecting_row_groups_matches_can_prune_row_group() {
    use crate::test_support::writer::*;
    // Three single-row row groups at x = -50, 0, 50 (all y = 5).
    let wkb: Vec<Vec<u8>> = [-50., 0., 50.]
        .iter()
        .map(|&x| encode_wkb_point(x, 5.))
        .collect();
    let bytes = write_geoparquet(
        &[Column::new(
            "geometry",
            ColumnData::Binary(Values::Required(wkb)),
        )],
        &GeoParquetSpec::new(),
        &WriterOptions::default()
            .with_compression(CompressionCodec::Uncompressed)
            .with_row_group_size(1),
    )
    .unwrap();
    let file = crate::ParquetFile::from_slice(&bytes).unwrap();
    let index = GeoParquetSpatialIndex::from_meta(file.metadata()).unwrap();
    assert_eq!(index.row_group_bounds().len(), 3);

    assert_eq!(index.intersecting_row_groups([-1., 0., 1., 10.]), [1]);
    assert_eq!(index.intersecting_row_groups([-60., 0., 10., 10.]), [0, 1]);
    assert_eq!(
        index.intersecting_row_groups([-100., -10., 100., 10.]),
        [0, 1, 2]
    );
    assert!(
        index
            .intersecting_row_groups([20., 0., 30., 10.])
            .is_empty()
    );
    assert!(
        index
            .intersecting_row_groups([-1., 50., 1., 60.])
            .is_empty()
    );
    for q in [
        [-1., 0., 1., 10.],
        [40., 0., 60., 10.],
        [-100., 0., 100., 3.],
    ] {
        let expected: Vec<usize> = (0..3)
            .filter(|&rg| !index.can_prune_row_group(rg, q))
            .collect();
        assert_eq!(index.intersecting_row_groups(q), expected);
    }
}

#[test]
fn spherical_edges_never_file_prune_on_coordinate_bbox() {
    use crate::test_support::writer::*;
    let bytes = write_geoparquet(
        &[Column::new(
            "geometry",
            ColumnData::Binary(Values::Required(vec![encode_wkb_point(0., 50.)])),
        )],
        &GeoParquetSpec::new(),
        &WriterOptions::default().with_compression(CompressionCodec::Uncompressed),
    )
    .unwrap();
    let mut meta = crate::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata();
    // LINESTRING(-60 50, 60 50): coordinate bbox tops out at 50N, but the
    // great-circle edge reaches ~67.2N and so intersects the query.
    let query = [-5., 60., 5., 70.];
    for (edges, prunes) in [("planar", true), ("spherical", false)] {
        let geo = serde_json::json!({
            "version": "1.1.0", "primary_column": "geometry",
            "columns": {"geometry": {
                "encoding": "WKB", "geometry_types": ["LineString"],
                "edges": edges, "bbox": [-60., 50., 60., 50.]
            }}
        });
        set_geo_kv(&mut meta, geo.to_string());
        let index = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
        assert_eq!(index.can_prune_file(query), prunes, "edges={edges}");
    }
}

#[test]
fn shared_projjson_is_not_cloned_per_geometry_column() {
    const N: usize = 200;
    let mut schema = vec![FixtureSchema::group(
        "schema",
        Repetition::Required,
        N as i32,
    )];
    for i in 0..N {
        schema.push(FixtureSchema::leaf(
            format!("g{i}"),
            PhysicalType::ByteArray,
            Repetition::Required,
        ));
    }
    let mut builder = ParquetFixtureBuilder::new();
    builder.set_schema(schema);
    let (bytes, _) = builder.finish();
    let mut meta = parse_file_metadata(&bytes[4..bytes.len() - 8]).unwrap();
    for leaf in &mut meta.leaves {
        leaf.logical_type = Some(LogicalType::Geometry {
            crs: Some("projjson:big".to_owned()),
        });
    }
    let pad = "x".repeat(256 * 1024);
    let json = serde_json::json!({
        "type": "ProjectedCRS", "name": pad,
        "id": {"authority": "EPSG", "code": 3857}
    })
    .to_string();
    meta.key_value_metadata_raw
        .push((b"big".to_vec(), Some(json.into_bytes())));
    let geo = parse_geo_metadata(&meta).unwrap().unwrap();
    assert_eq!(geo.columns().len(), N);
    let mut raws = geo
        .columns()
        .values()
        .map(|c| c.crs_state().declared().unwrap().raw() as *const Value);
    let first = raws.next().unwrap();
    assert!(raws.all(|p| p == first), "PROJJSON must be shared");
}
