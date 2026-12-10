//! Public reader/writer round trips for GeoParquet metadata and spatial pruning.
#![cfg(all(feature = "geoparquet", feature = "writer"))]

use mini_parquet::geoparquet::{
    Edges, GeoCrs, GeoCrsState, GeoParquetSpatialIndex, SpatialBoundEvidence,
};
use mini_parquet::writer::{
    Column, ColumnData, GeoParquetV11Spec, GeoParquetWriteMode as Mode, Values, WriterOptions,
    encode_wkb_point, write_geoparquet,
};
use mini_parquet::{
    Bounds, ColumnOrder, CompressionCodec, DecodeOptions, EdgeInterpolationAlgorithm as Algorithm,
    LogicalType, ParquetError, ParquetFile, Unbounded,
};
use std::num::NonZeroUsize;

fn options(size: usize) -> WriterOptions {
    WriterOptions::default()
        .with_compression(CompressionCodec::Uncompressed)
        .with_row_group_size(NonZeroUsize::new(size).unwrap())
}

fn point(code: u32, coords: &[f64]) -> Vec<u8> {
    let mut bytes = vec![1];
    bytes.extend(code.to_le_bytes());
    bytes.extend(coords.iter().flat_map(|v| v.to_le_bytes()));
    bytes
}

#[test]
fn auto_metadata_and_covering_survive_a_read_of_the_data_pages() {
    for mode in [Mode::V1_1, Mode::Dual1_1And2_0] {
        let spec = GeoParquetV11Spec {
            mode,
            geometry_types: vec![],
            bbox_column: Some("extent".into()),
            ..Default::default()
        };
        let rows = vec![point(1001, &[4., 3., 12.]), encode_wkb_point(-2., 8.)];
        let cols = [Column::new(
            "geometry",
            ColumnData::Binary(Values::Required(rows.clone())),
        )];
        let bytes = write_geoparquet(&cols, &spec, options(1)).unwrap();
        let file = ParquetFile::from_slice(&bytes).unwrap();
        let meta = file.metadata();
        let index = GeoParquetSpatialIndex::from_meta(meta).unwrap();
        let primary = index.primary_meta().unwrap();
        assert!(meta.key_value_metadata().contains_key("geo"));
        assert_eq!(primary.geometry_types(), ["Point", "Point Z"]);
        assert_eq!(primary.bbox(), Some([-2., 3., 4., 8.]));
        assert_eq!(primary.covering_bbox().unwrap().ymax, ["extent", "ymax"]);
        let native = mode == Mode::Dual1_1And2_0;
        assert_eq!(
            meta.leaves()[0].logical_type(),
            native.then_some(LogicalType::Geometry { crs: None })
        );
        assert_eq!(
            meta.row_groups()[0]
                .column(0)
                .unwrap()
                .geospatial_statistics()
                .is_some(),
            native
        );
        let bbox = index.bbox_cols().unwrap();
        for (i, [x, y]) in [[4., 3.], [-2., 8.]].into_iter().enumerate() {
            let admitted = file
                .plan(i, &[0, bbox.xmin, bbox.xmax, bbox.ymin, bbox.ymax])
                .unwrap()
                .admit(&Unbounded)
                .unwrap();
            let chunks: Vec<_> = admitted
                .ranges()
                .map(|r| r.slice(&bytes).unwrap())
                .collect();
            let mut decoded = admitted.decode(&chunks, &DecodeOptions::default()).unwrap();
            assert_eq!(
                decoded.take(0).unwrap().into_flat_bytes().unwrap(),
                [Some(rows[i].clone())]
            );
            for (idx, value) in [
                (bbox.xmin, x),
                (bbox.xmax, x),
                (bbox.ymin, y),
                (bbox.ymax, y),
            ] {
                assert_eq!(
                    decoded.take(idx).unwrap().into_flat_f64().unwrap(),
                    [Some(value)]
                );
            }
            assert_eq!(
                index.row_group_bounds()[i],
                SpatialBoundEvidence::KnownOuterBound([x, y, x, y])
            );
        }
    }
}

#[test]
fn native_algorithms_crs_and_row_group_pruning_without_a_covering() {
    for (edges, algorithm) in [
        (Edges::Planar, None),
        (Edges::Spherical, Some(Algorithm::Spherical)),
        (Edges::Vincenty, Some(Algorithm::Vincenty)),
        (Edges::Thomas, Some(Algorithm::Thomas)),
        (Edges::Andoyer, Some(Algorithm::Andoyer)),
        (Edges::Karney, Some(Algorithm::Karney)),
        (Edges::Unknown(41), Some(Algorithm::Unknown(41))),
    ] {
        let crs = serde_json::json!("EPSG:4326");
        let spec = GeoParquetV11Spec {
            mode: Mode::Native2_0,
            edges,
            primary_column: "shape".into(),
            bbox_column: None,
            crs: GeoCrsState::Declared(GeoCrs::from_json(&crs).unwrap()),
            ..Default::default()
        };
        let rows = vec![
            point(3001, &[2., 3., -7., 18.]),
            point(1001, &[1., 4., 9.]),
            point(2001, &[5., 2., 3.]),
            encode_wkb_point(50., 60.),
            encode_wkb_point(55., 65.),
        ];
        let cols = [
            Column::new("id", ColumnData::Int32(Values::Required(vec![1; 5]))),
            Column::new("shape", ColumnData::Binary(Values::Required(rows))),
        ];
        let bytes =
            write_geoparquet(&cols, &spec, options(3).with_key_value("geo", "stale")).unwrap();
        let file = ParquetFile::from_slice(&bytes).unwrap();
        let meta = file.metadata();
        assert!(!meta.key_value_metadata().contains_key("geo"));
        let crs = Some("EPSG:4326".to_owned());
        let expected = match algorithm {
            None => LogicalType::Geometry { crs },
            Some(a) => LogicalType::Geography {
                crs,
                algorithm: Some(a),
            },
        };
        assert_eq!(meta.leaves()[1].logical_type(), Some(expected));
        assert_eq!(
            meta.column_orders(),
            [ColumnOrder::TypeDefinedOrder, ColumnOrder::Undefined]
        );
        let chunk = meta.row_groups()[0].column(1).unwrap();
        assert_eq!(chunk.statistics().unwrap().bounds(), Bounds::Missing);
        let stats = chunk.geospatial_statistics().unwrap();
        assert_eq!(stats.geospatial_types, [1001, 2001, 3001]);
        let b = stats.bbox.unwrap();
        assert_eq!([b.xmin, b.xmax, b.ymin, b.ymax], [1., 5., 2., 4.]);
        assert_eq!(
            [b.zmin, b.zmax, b.mmin, b.mmax],
            [Some(-7.), Some(9.), Some(3.), Some(18.)]
        );
        let stats = meta.row_groups()[1]
            .column(1)
            .unwrap()
            .geospatial_statistics()
            .unwrap();
        assert_eq!(stats.geospatial_types, [1]);
        let b = stats.bbox.unwrap();
        assert_eq!([b.zmin, b.zmax, b.mmin, b.mmax], [None; 4]);
        let index = GeoParquetSpatialIndex::from_meta(meta).unwrap();
        assert_eq!(index.primary_column(), "shape");
        assert_eq!(index.primary_meta().unwrap().edges(), edges);
        assert_eq!(
            index.crs_state().unwrap().declared().unwrap().code(),
            Some(4326)
        );
        assert!(index.bbox_cols().is_none());
        let query = [50., 60., 51., 61.];
        assert!(index.row_group_bounds()[0].can_prune_for_query(query));
        assert!(!index.row_group_bounds()[1].can_prune_for_query(query));
    }
}

#[test]
fn all_null_and_point_empty_have_distinct_evidence() {
    let rows = vec![
        None,
        Some(encode_wkb_point(f64::NAN, f64::NAN)),
        Some(encode_wkb_point(3., 5.)),
    ];
    let cols = [Column::new(
        "geometry",
        ColumnData::Binary(Values::Optional(rows)),
    )];
    let spec = GeoParquetV11Spec {
        mode: Mode::Dual1_1And2_0,
        geometry_types: vec![],
        ..Default::default()
    };
    let bytes = write_geoparquet(&cols, &spec, options(1)).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let index = GeoParquetSpatialIndex::from_meta(file.metadata()).unwrap();
    assert!(index.bbox_cols().is_none());
    assert!(index.primary_meta().unwrap().covering_bbox().is_none());
    assert_eq!(
        index.row_group_bounds(),
        [
            SpatialBoundEvidence::Empty,
            SpatialBoundEvidence::Unknown,
            SpatialBoundEvidence::KnownOuterBound([3., 5., 3., 5.])
        ]
    );
    for (i, types) in [vec![], vec![1]].into_iter().enumerate() {
        let stats = file.metadata().row_groups()[i]
            .column(0)
            .unwrap()
            .geospatial_statistics()
            .unwrap();
        assert_eq!(stats.geospatial_types, types);
        assert_eq!(stats.bbox, None);
    }
}

#[test]
fn invalid_geometry_covering_and_wkb_are_input_errors() {
    let int = |name| Column::new(name, ColumnData::Int32(Values::Required(vec![1])));
    let geom = |v| Column::new("geometry", ColumnData::Binary(Values::Required(vec![v])));
    for columns in [
        vec![int("id")],
        vec![int("geometry")],
        vec![geom(encode_wkb_point(1., 2.)), int("bbox")],
        vec![geom(vec![1, 0])],
    ] {
        assert!(matches!(
            write_geoparquet(&columns, &GeoParquetV11Spec::default(), options(1)),
            Err(ParquetError::InvalidInput(_))
        ));
    }
}

#[test]
fn geodesic_edges_are_not_pruned_using_only_vertex_extrema() {
    // The shorter equatorial arc between these longitudes crosses the antimeridian.
    let mut line = vec![1];
    line.extend(2u32.to_le_bytes());
    line.extend(2u32.to_le_bytes());
    line.extend(
        [170f64, 0., -170., 0.]
            .into_iter()
            .flat_map(f64::to_le_bytes),
    );
    let cols = [Column::new(
        "geometry",
        ColumnData::Binary(Values::Required(vec![line])),
    )];
    let spec = GeoParquetV11Spec {
        edges: Edges::Spherical,
        mode: Mode::Dual1_1And2_0,
        geometry_types: vec![],
        ..Default::default()
    };
    let bytes = write_geoparquet(&cols, &spec, options(1)).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let index = GeoParquetSpatialIndex::from_meta(file.metadata()).unwrap();
    assert_eq!(
        index.primary_meta().unwrap().geometry_types(),
        ["LineString"]
    );
    for bound in [index.file_bounds(), index.row_group_bounds()[0]] {
        assert!(!bound.can_prune_for_query([178., -1., 179., 1.]));
    }
}
