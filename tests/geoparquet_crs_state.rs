//! External acceptance tests for GeoParquet 1.1 CRS states (issue #1232).
#![cfg(all(feature = "geoparquet", feature = "writer"))]

#[test]
fn geoparquet_default_unknown_and_declared_crs_are_distinct() {
    use mini_parquet::geoparquet::{GeoCrsState, parse_geo_metadata};

    let default_meta = parquet_metadata(&parquet_fixture(None));
    let default_geo = parse_geo_metadata(&default_meta).unwrap().unwrap();
    assert!(matches!(
        default_geo.primary().unwrap().crs_state(),
        GeoCrsState::DefaultCrs84
    ));

    let unknown_meta = parquet_metadata(&parquet_fixture(Some("null")));
    let unknown_geo = parse_geo_metadata(&unknown_meta).unwrap().unwrap();
    assert!(matches!(
        unknown_geo.primary().unwrap().crs_state(),
        GeoCrsState::Unknown
    ));

    let declared_meta = parquet_metadata(&parquet_fixture(Some(DECLARED_CRS84)));
    let declared_geo = parse_geo_metadata(&declared_meta).unwrap().unwrap();
    assert!(matches!(
        declared_geo.primary().unwrap().crs_state(),
        GeoCrsState::Declared(_)
    ));
}

#[test]
fn geoparquet_crs_state_handles_default_unknown_crs84_projected_and_invalid() {
    use mini_parquet::geoparquet::parse_geo_metadata;
    use mini_parquet::{ErrorKind, ParquetError, Stage};

    // Omitted CRS -> DefaultCrs84, treated as WGS84, no "crs" key written
    let default_meta = parquet_metadata(&parquet_fixture(None));
    let default_raw: serde_json::Value =
        serde_json::from_str(default_meta.key_value_metadata().get("geo").unwrap()).unwrap();
    assert!(
        default_raw["columns"]["geometry"].get("crs").is_none(),
        "omitted CRS must not write a 'crs' key"
    );
    let default_geo = parse_geo_metadata(&default_meta).unwrap().unwrap();
    let default_col = default_geo.primary().unwrap();
    assert!(default_col.crs_state().is_default_crs84());
    assert!(default_col.crs_state().is_wgs84());
    assert!(default_col.crs_state().declared().is_none());

    // Explicit null -> Unknown, NOT WGS84, explicit "crs": null written
    let unknown_meta = parquet_metadata(&parquet_fixture(Some("null")));
    let unknown_raw: serde_json::Value =
        serde_json::from_str(unknown_meta.key_value_metadata().get("geo").unwrap()).unwrap();
    assert_eq!(
        unknown_raw["columns"]["geometry"].get("crs"),
        Some(&serde_json::Value::Null),
        "explicit null CRS must write '\"crs\": null'"
    );
    let unknown_geo = parse_geo_metadata(&unknown_meta).unwrap().unwrap();
    let unknown_col = unknown_geo.primary().unwrap();
    assert!(unknown_col.crs_state().is_unknown());
    assert!(!unknown_col.crs_state().is_wgs84());
    assert!(unknown_col.crs_state().declared().is_none());

    // Explicit CRS84 -> Declared, WGS84
    let crs84_meta = parquet_metadata(&parquet_fixture(Some(DECLARED_CRS84)));
    let crs84_geo = parse_geo_metadata(&crs84_meta).unwrap().unwrap();
    let crs84_col = crs84_geo.primary().unwrap();
    assert!(crs84_col.crs_state().is_wgs84());
    let crs84 = crs84_col.crs_state().declared().unwrap();
    assert_eq!(crs84.authority(), Some("OGC"));
    assert_eq!(crs84.code_str(), Some("CRS84"));
    assert!(crs84.is_wgs84());

    // Explicit projected CRS -> Declared, NOT WGS84
    let proj_meta = parquet_metadata(&parquet_fixture(Some(DECLARED_UTM10N)));
    let proj_geo = parse_geo_metadata(&proj_meta).unwrap().unwrap();
    let proj_col = proj_geo.primary().unwrap();
    assert!(!proj_col.crs_state().is_wgs84());
    let proj = proj_col.crs_state().declared().unwrap();
    assert_eq!(proj.authority(), Some("EPSG"));
    assert_eq!(proj.code(), Some(32610));
    assert!(!proj.is_wgs84());

    // Invalid CRS metadata values -> corrupt GeoParquet metadata
    for invalid_json in ["4326", "true", "[]", "\"\"", "{}"] {
        let bad_meta = parquet_metadata(&parquet_fixture(Some(invalid_json)));
        let err = parse_geo_metadata(&bad_meta)
            .expect_err(&format!("invalid crs value {invalid_json} must fail"));
        assert!(
            matches!(
                err,
                ParquetError::Corrupt {
                    stage: Stage::GeoMetadata,
                    ..
                }
            ),
            "expected corrupt geo metadata for {invalid_json}, got {err:?}"
        );
        assert_eq!(err.kind(), ErrorKind::Corrupt);
    }
}

const DECLARED_CRS84: &str = r#"{
    "type": "GeographicCRS",
    "name": "WGS 84 (CRS84)",
    "datum": {
        "type": "GeodeticReferenceFrame",
        "name": "World Geodetic System 1984",
        "ellipsoid": {"name":"WGS 84","semi_major_axis":6378137,"inverse_flattening":298.257223563}
    },
    "coordinate_system": {
        "subtype":"ellipsoidal",
        "axis":[
            {"name":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":"degree"},
            {"name":"Geodetic latitude","abbreviation":"Lat","direction":"north","unit":"degree"}
        ]
    },
    "id": {"authority":"OGC","code":"CRS84"}
}"#;

const DECLARED_UTM10N: &str = r#"{
    "type": "ProjectedCRS",
    "name": "WGS 84 / UTM zone 10N",
    "id": {"authority": "EPSG", "code": 32610}
}"#;

/// Writes a GeoParquet file whose primary column has the given raw `crs`
/// JSON (`None` omits the key). The `geo` metadata is spliced in by hand so
/// that deliberately invalid CRS values can be written too.
fn parquet_fixture(crs_json: Option<&str>) -> Vec<u8> {
    use mini_parquet::writer::{
        Column, ColumnData, GeoParquetV11Spec, Values, WriterOptions, encode_wkb_point,
        write_parquet,
    };

    let cols = [
        Column::new(
            "elevation",
            ColumnData::Int32(Values::Optional(vec![Some(12), None, Some(19)])),
        ),
        Column::new(
            "geometry",
            ColumnData::Binary(Values::Required(vec![encode_wkb_point(1., 2.); 3])),
        ),
    ];
    let spec = GeoParquetV11Spec {
        geometry_types: vec!["Point".into()],
        bbox_column: None,
        ..GeoParquetV11Spec::default()
    };
    let mut geo: serde_json::Value = serde_json::from_str(&spec.to_json_string()).unwrap();
    if let Some(crs) = crs_json {
        geo["columns"]["geometry"]["crs"] = serde_json::from_str(crs).unwrap();
    }
    let options = WriterOptions::default().with_key_value("geo", geo.to_string());
    write_parquet(&cols, &options).unwrap()
}

fn parquet_metadata(file: &[u8]) -> mini_parquet::FileMetaData {
    mini_parquet::ParquetFile::from_slice(file)
        .unwrap()
        .into_metadata()
}
