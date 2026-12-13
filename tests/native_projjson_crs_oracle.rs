//! Differential oracle for Apache Parquet native GEOMETRY/GEOGRAPHY CRS resolution.
//!
//! Reference: Apache Parquet `Geospatial.md` (`projjson:<key_name>`, inline `<projjson>`,
//! and empty/unset default `OGC:CRS84`) with pinned PROJ 9.8.1 (`pyproj 3.8.0`)
//! PROJJSON definitions. Deterministic query seed: `2026_1213_1920`.
#![cfg(feature = "geoparquet")]

#[path = "../src/test_support/mod.rs"]
mod common;

use common::writer::{
    Column, GeoParquetSpec, GeoParquetWriteMode as Mode, WriterOptions, encode_wkb_point,
    write_geoparquet,
};
use parqour::geoparquet::{Edges, GeoCrs, GeoCrsState, GeoParquetSpatialIndex, parse_geo_metadata};
use parqour::{CompressionCodec, ParquetError, ParquetFile};

const OGC_CRS84_PROJJSON: &str = r#"{"$schema":"https://proj.org/schemas/v0.7/projjson.schema.json","type":"GeographicCRS","name":"WGS 84 (CRS84)","datum_ensemble":{"name":"World Geodetic System 1984 ensemble","members":[{"name":"World Geodetic System 1984 (Transit)","id":{"authority":"EPSG","code":1166}},{"name":"World Geodetic System 1984 (G730)","id":{"authority":"EPSG","code":1152}},{"name":"World Geodetic System 1984 (G873)","id":{"authority":"EPSG","code":1153}},{"name":"World Geodetic System 1984 (G1150)","id":{"authority":"EPSG","code":1154}},{"name":"World Geodetic System 1984 (G1674)","id":{"authority":"EPSG","code":1155}},{"name":"World Geodetic System 1984 (G1762)","id":{"authority":"EPSG","code":1156}},{"name":"World Geodetic System 1984 (G2139)","id":{"authority":"EPSG","code":1309}},{"name":"World Geodetic System 1984 (G2296)","id":{"authority":"EPSG","code":1383}}],"ellipsoid":{"name":"WGS 84","semi_major_axis":6378137,"inverse_flattening":298.257223563},"accuracy":"2.0","id":{"authority":"EPSG","code":6326}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":"degree"},{"name":"Geodetic latitude","abbreviation":"Lat","direction":"north","unit":"degree"}]},"scope":"Not known.","area":"World.","bbox":{"south_latitude":-90,"west_longitude":-180,"north_latitude":90,"east_longitude":180},"id":{"authority":"OGC","code":"CRS84"}}"#;
const EPSG_4326_PROJJSON: &str = r#"{"$schema":"https://proj.org/schemas/v0.7/projjson.schema.json","type":"GeographicCRS","name":"WGS 84","datum_ensemble":{"name":"World Geodetic System 1984 ensemble","members":[{"name":"World Geodetic System 1984 (Transit)","id":{"authority":"EPSG","code":1166}},{"name":"World Geodetic System 1984 (G730)","id":{"authority":"EPSG","code":1152}},{"name":"World Geodetic System 1984 (G873)","id":{"authority":"EPSG","code":1153}},{"name":"World Geodetic System 1984 (G1150)","id":{"authority":"EPSG","code":1154}},{"name":"World Geodetic System 1984 (G1674)","id":{"authority":"EPSG","code":1155}},{"name":"World Geodetic System 1984 (G1762)","id":{"authority":"EPSG","code":1156}},{"name":"World Geodetic System 1984 (G2139)","id":{"authority":"EPSG","code":1309}},{"name":"World Geodetic System 1984 (G2296)","id":{"authority":"EPSG","code":1383}}],"ellipsoid":{"name":"WGS 84","semi_major_axis":6378137,"inverse_flattening":298.257223563},"accuracy":"2.0","id":{"authority":"EPSG","code":6326}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic latitude","abbreviation":"Lat","direction":"north","unit":"degree"},{"name":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":"degree"}]},"scope":"Horizontal component of 3D system.","area":"World.","bbox":{"south_latitude":-90,"west_longitude":-180,"north_latitude":90,"east_longitude":180},"id":{"authority":"EPSG","code":4326}}"#;
const EPSG_3857_PROJJSON: &str = r#"{"$schema":"https://proj.org/schemas/v0.7/projjson.schema.json","type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","base_crs":{"type":"GeographicCRS","name":"WGS 84","datum_ensemble":{"name":"World Geodetic System 1984 ensemble","members":[{"name":"World Geodetic System 1984 (Transit)","id":{"authority":"EPSG","code":1166}},{"name":"World Geodetic System 1984 (G730)","id":{"authority":"EPSG","code":1152}},{"name":"World Geodetic System 1984 (G873)","id":{"authority":"EPSG","code":1153}},{"name":"World Geodetic System 1984 (G1150)","id":{"authority":"EPSG","code":1154}},{"name":"World Geodetic System 1984 (G1674)","id":{"authority":"EPSG","code":1155}},{"name":"World Geodetic System 1984 (G1762)","id":{"authority":"EPSG","code":1156}},{"name":"World Geodetic System 1984 (G2139)","id":{"authority":"EPSG","code":1309}},{"name":"World Geodetic System 1984 (G2296)","id":{"authority":"EPSG","code":1383}}],"ellipsoid":{"name":"WGS 84","semi_major_axis":6378137,"inverse_flattening":298.257223563},"accuracy":"2.0","id":{"authority":"EPSG","code":6326}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic latitude","abbreviation":"Lat","direction":"north","unit":"degree"},{"name":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":"degree"}]},"id":{"authority":"EPSG","code":4326}},"conversion":{"name":"Popular Visualisation Pseudo-Mercator","method":{"name":"Popular Visualisation Pseudo Mercator","id":{"authority":"EPSG","code":1024}},"parameters":[{"name":"Latitude of natural origin","value":0,"unit":"degree","id":{"authority":"EPSG","code":8801}},{"name":"Longitude of natural origin","value":0,"unit":"degree","id":{"authority":"EPSG","code":8802}},{"name":"False easting","value":0,"unit":"metre","id":{"authority":"EPSG","code":8806}},{"name":"False northing","value":0,"unit":"metre","id":{"authority":"EPSG","code":8807}}]},"coordinate_system":{"subtype":"Cartesian","axis":[{"name":"Easting","abbreviation":"X","direction":"east","unit":"metre"},{"name":"Northing","abbreviation":"Y","direction":"north","unit":"metre"}]},"scope":"Web mapping and visualisation.","area":"World between 85.06\u00b0S and 85.06\u00b0N.","bbox":{"south_latitude":-85.06,"west_longitude":-180,"north_latitude":85.06,"east_longitude":180},"id":{"authority":"EPSG","code":3857}}"#;
const EPSG_32631_PROJJSON: &str = r#"{"$schema":"https://proj.org/schemas/v0.7/projjson.schema.json","type":"ProjectedCRS","name":"WGS 84 / UTM zone 31N","base_crs":{"type":"GeographicCRS","name":"WGS 84","datum_ensemble":{"name":"World Geodetic System 1984 ensemble","members":[{"name":"World Geodetic System 1984 (Transit)","id":{"authority":"EPSG","code":1166}},{"name":"World Geodetic System 1984 (G730)","id":{"authority":"EPSG","code":1152}},{"name":"World Geodetic System 1984 (G873)","id":{"authority":"EPSG","code":1153}},{"name":"World Geodetic System 1984 (G1150)","id":{"authority":"EPSG","code":1154}},{"name":"World Geodetic System 1984 (G1674)","id":{"authority":"EPSG","code":1155}},{"name":"World Geodetic System 1984 (G1762)","id":{"authority":"EPSG","code":1156}},{"name":"World Geodetic System 1984 (G2139)","id":{"authority":"EPSG","code":1309}},{"name":"World Geodetic System 1984 (G2296)","id":{"authority":"EPSG","code":1383}}],"ellipsoid":{"name":"WGS 84","semi_major_axis":6378137,"inverse_flattening":298.257223563},"accuracy":"2.0","id":{"authority":"EPSG","code":6326}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic latitude","abbreviation":"Lat","direction":"north","unit":"degree"},{"name":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":"degree"}]},"id":{"authority":"EPSG","code":4326}},"conversion":{"name":"UTM zone 31N","method":{"name":"Transverse Mercator","id":{"authority":"EPSG","code":9807}},"parameters":[{"name":"Latitude of natural origin","value":0,"unit":"degree","id":{"authority":"EPSG","code":8801}},{"name":"Longitude of natural origin","value":3,"unit":"degree","id":{"authority":"EPSG","code":8802}},{"name":"Scale factor at natural origin","value":0.9996,"unit":"unity","id":{"authority":"EPSG","code":8805}},{"name":"False easting","value":500000,"unit":"metre","id":{"authority":"EPSG","code":8806}},{"name":"False northing","value":0,"unit":"metre","id":{"authority":"EPSG","code":8807}}]},"coordinate_system":{"subtype":"Cartesian","axis":[{"name":"Easting","abbreviation":"E","direction":"east","unit":"metre"},{"name":"Northing","abbreviation":"N","direction":"north","unit":"metre"}]},"scope":"Navigation and medium accuracy spatial referencing.","area":"Between 0\u00b0E and 6\u00b0E, northern hemisphere between equator and 84\u00b0N, onshore and offshore. Algeria. Andorra. Belgium. Benin. Burkina Faso. Denmark - North Sea. France. Germany - North Sea. Ghana. Luxembourg. Mali. Netherlands. Niger. Nigeria. Norway. Spain. Togo. United Kingdom (UK) - North Sea.","bbox":{"south_latitude":0,"west_longitude":0,"north_latitude":84,"east_longitude":6},"id":{"authority":"EPSG","code":32631}}"#;
const EPSG_4269_PROJJSON: &str = r#"{"$schema":"https://proj.org/schemas/v0.7/projjson.schema.json","type":"GeographicCRS","name":"NAD83","datum":{"type":"GeodeticReferenceFrame","name":"North American Datum 1983","ellipsoid":{"name":"GRS 1980","semi_major_axis":6378137,"inverse_flattening":298.257222101}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic latitude","abbreviation":"Lat","direction":"north","unit":"degree"},{"name":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":"degree"}]},"scope":"Geodesy.","area":"North America - onshore and offshore: Canada - Alberta; British Columbia; Manitoba; New Brunswick; Newfoundland and Labrador; Northwest Territories; Nova Scotia; Nunavut; Ontario; Prince Edward Island; Quebec; Saskatchewan; Yukon. Puerto Rico. United States (USA) - Alabama; Alaska; Arizona; Arkansas; California; Colorado; Connecticut; Delaware; Florida; Georgia; Hawaii; Idaho; Illinois; Indiana; Iowa; Kansas; Kentucky; Louisiana; Maine; Maryland; Massachusetts; Michigan; Minnesota; Mississippi; Missouri; Montana; Nebraska; Nevada; New Hampshire; New Jersey; New Mexico; New York; North Carolina; North Dakota; Ohio; Oklahoma; Oregon; Pennsylvania; Rhode Island; South Carolina; South Dakota; Tennessee; Texas; Utah; Vermont; Virginia; Washington; West Virginia; Wisconsin; Wyoming. US Virgin Islands. British Virgin Islands.","bbox":{"south_latitude":14.92,"west_longitude":167.65,"north_latitude":86.45,"east_longitude":-40.73},"id":{"authority":"EPSG","code":4269},"remarks":"Longitude is POSITIVE EAST. The adjustment included connections to Greenland and Mexico but the system was not adopted there. For applications with an accuracy of better than 1m replaced by NAD83(HARN) in the US and PRVI and by NAD83(CSRS) in Canada."}"#;
const EPSG_27700_PROJJSON: &str = r#"{"$schema":"https://proj.org/schemas/v0.7/projjson.schema.json","type":"ProjectedCRS","name":"OSGB36 / British National Grid","base_crs":{"type":"GeographicCRS","name":"OSGB36","datum":{"type":"GeodeticReferenceFrame","name":"Ordnance Survey of Great Britain 1936","ellipsoid":{"name":"Airy 1830","semi_major_axis":6377563.396,"inverse_flattening":299.3249646}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic latitude","abbreviation":"Lat","direction":"north","unit":"degree"},{"name":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":"degree"}]},"id":{"authority":"EPSG","code":4277}},"conversion":{"name":"British National Grid","method":{"name":"Transverse Mercator","id":{"authority":"EPSG","code":9807}},"parameters":[{"name":"Latitude of natural origin","value":49,"unit":"degree","id":{"authority":"EPSG","code":8801}},{"name":"Longitude of natural origin","value":-2,"unit":"degree","id":{"authority":"EPSG","code":8802}},{"name":"Scale factor at natural origin","value":0.9996012717,"unit":"unity","id":{"authority":"EPSG","code":8805}},{"name":"False easting","value":400000,"unit":"metre","id":{"authority":"EPSG","code":8806}},{"name":"False northing","value":-100000,"unit":"metre","id":{"authority":"EPSG","code":8807}}]},"coordinate_system":{"subtype":"Cartesian","axis":[{"name":"Easting","abbreviation":"E","direction":"east","unit":"metre"},{"name":"Northing","abbreviation":"N","direction":"north","unit":"metre"}]},"scope":"Engineering survey, topographic mapping.","area":"United Kingdom (UK) - offshore to boundary of UKCS within 49\u00b045'N to 61\u00b0N and 9\u00b0W to 2\u00b0E; onshore Great Britain (England, Wales and Scotland). Isle of Man onshore.","bbox":{"south_latitude":49.75,"west_longitude":-9.01,"north_latitude":61.01,"east_longitude":2.01},"id":{"authority":"EPSG","code":27700}}"#;
const EPSG_7405_PROJJSON: &str = r#"{"$schema":"https://proj.org/schemas/v0.7/projjson.schema.json","type":"CompoundCRS","name":"OSGB36 / British National Grid + ODN height","components":[{"type":"ProjectedCRS","name":"OSGB36 / British National Grid","base_crs":{"type":"GeographicCRS","name":"OSGB36","datum":{"type":"GeodeticReferenceFrame","name":"Ordnance Survey of Great Britain 1936","ellipsoid":{"name":"Airy 1830","semi_major_axis":6377563.396,"inverse_flattening":299.3249646}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic latitude","abbreviation":"Lat","direction":"north","unit":"degree"},{"name":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":"degree"}]},"id":{"authority":"EPSG","code":4277}},"conversion":{"name":"British National Grid","method":{"name":"Transverse Mercator","id":{"authority":"EPSG","code":9807}},"parameters":[{"name":"Latitude of natural origin","value":49,"unit":"degree","id":{"authority":"EPSG","code":8801}},{"name":"Longitude of natural origin","value":-2,"unit":"degree","id":{"authority":"EPSG","code":8802}},{"name":"Scale factor at natural origin","value":0.9996012717,"unit":"unity","id":{"authority":"EPSG","code":8805}},{"name":"False easting","value":400000,"unit":"metre","id":{"authority":"EPSG","code":8806}},{"name":"False northing","value":-100000,"unit":"metre","id":{"authority":"EPSG","code":8807}}]},"coordinate_system":{"subtype":"Cartesian","axis":[{"name":"Easting","abbreviation":"E","direction":"east","unit":"metre"},{"name":"Northing","abbreviation":"N","direction":"north","unit":"metre"}]}},{"type":"VerticalCRS","name":"ODN height","datum":{"type":"VerticalReferenceFrame","name":"Ordnance Datum Newlyn"},"coordinate_system":{"subtype":"vertical","axis":[{"name":"Gravity-related height","abbreviation":"H","direction":"up","unit":"metre"}]}}],"scope":"Engineering survey, topographic mapping.","area":"United Kingdom (UK) - Great Britain onshore - England and Wales - mainland; Scotland - mainland and Inner Hebrides.","bbox":{"south_latitude":49.93,"west_longitude":-7.06,"north_latitude":58.71,"east_longitude":1.8},"id":{"authority":"EPSG","code":7405}}"#;
const EPSG_4807_PROJJSON: &str = r#"{"$schema":"https://proj.org/schemas/v0.7/projjson.schema.json","type":"GeographicCRS","name":"NTF (Paris)","datum":{"type":"GeodeticReferenceFrame","name":"Nouvelle Triangulation Francaise (Paris)","ellipsoid":{"name":"Clarke 1880 (IGN)","semi_major_axis":6378249.2,"semi_minor_axis":6356515},"prime_meridian":{"name":"Paris","longitude":{"value":2.5969213,"unit":{"type":"AngularUnit","name":"grad","conversion_factor":0.0157079632679489}}}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic latitude","abbreviation":"Lat","direction":"north","unit":{"type":"AngularUnit","name":"grad","conversion_factor":0.0157079632679489}},{"name":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":{"type":"AngularUnit","name":"grad","conversion_factor":0.0157079632679489}}]},"scope":"Geodesy.","area":"France - onshore - mainland and Corsica.","bbox":{"south_latitude":41.31,"west_longitude":-4.87,"north_latitude":51.14,"east_longitude":9.63},"id":{"authority":"EPSG","code":4807}}"#;

fn writer_opts(rg_size: usize) -> WriterOptions {
    WriterOptions::default()
        .with_compression(CompressionCodec::Uncompressed)
        .with_row_group_size(rg_size)
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        lo + u * (hi - lo)
    }
}

fn make_native_parquet(
    crs_str: &str,
    kv_entries: &[(&str, &str)],
    edges: Edges,
    rows: Vec<Vec<u8>>,
    rg_size: usize,
) -> Vec<u8> {
    let crs = GeoCrs::from_json(&serde_json::Value::String(crs_str.to_owned())).unwrap();
    let spec = GeoParquetSpec::new()
        .with_mode(Mode::Native2_0)
        .with_edges(edges)
        .without_bbox_column()
        .with_crs(GeoCrsState::Declared(crs));
    let cols = [Column::binary("geometry", rows)];
    let mut opts = writer_opts(rg_size);
    for &(k, v) in kv_entries {
        opts = opts.with_key_value(k, v);
    }
    write_geoparquet(&cols, &spec, &opts).unwrap()
}

fn make_native_parquet_inline_projjson(
    projjson_str: &str,
    edges: Edges,
    rows: Vec<Vec<u8>>,
    rg_size: usize,
) -> Vec<u8> {
    let val: serde_json::Value = serde_json::from_str(projjson_str).unwrap();
    let crs = GeoCrs::from_json(&val).unwrap();
    let spec = GeoParquetSpec::new()
        .with_mode(Mode::Native2_0)
        .with_edges(edges)
        .without_bbox_column()
        .with_crs(GeoCrsState::Declared(crs));
    let cols = [Column::binary("geometry", rows)];
    write_geoparquet(&cols, &spec, &writer_opts(rg_size)).unwrap()
}

#[test]
fn projjson_key_reference_matches_inline_projjson_across_proj_9_8_1_crss() {
    let cases: &[(&str, &str, &str, bool, &str)] = &[
        (
            "OGC:CRS84",
            "projjson_crs84",
            OGC_CRS84_PROJJSON,
            true,
            "geographic",
        ),
        (
            "EPSG:4326",
            "projjson_4326",
            EPSG_4326_PROJJSON,
            true,
            "geographic",
        ),
        (
            "EPSG:3857",
            "projjson_3857",
            EPSG_3857_PROJJSON,
            false,
            "planar",
        ),
        (
            "EPSG:32631",
            "projjson_32631",
            EPSG_32631_PROJJSON,
            false,
            "planar",
        ),
        (
            "EPSG:4269",
            "projjson_4269",
            EPSG_4269_PROJJSON,
            false,
            "geographic",
        ),
        (
            "EPSG:27700",
            "projjson_27700",
            EPSG_27700_PROJJSON,
            false,
            "planar",
        ),
        (
            "EPSG:7405",
            "projjson_7405",
            EPSG_7405_PROJJSON,
            false,
            "planar",
        ),
        (
            "EPSG:4807",
            "projjson_4807",
            EPSG_4807_PROJJSON,
            false,
            "unresolved",
        ),
    ];

    let mut rng = SplitMix64(2026_1213_1920);
    let mut total_checks = 0usize;
    let mut failures = Vec::new();

    for &(label, key_name, projjson, expect_wgs84, semantics) in cases {
        let rows = match semantics {
            "planar" => vec![
                encode_wkb_point(500_000.0, 4_500_000.0),
                encode_wkb_point(510_000.0, 4_510_000.0),
                encode_wkb_point(800_000.0, 4_500_000.0),
            ],
            _ => vec![
                encode_wkb_point(-122.4, 37.7),
                encode_wkb_point(-122.0, 37.9),
                encode_wkb_point(175.0, 37.7),
            ],
        };

        let inline_bytes =
            make_native_parquet_inline_projjson(projjson, Edges::Planar, rows.clone(), 2);
        let ref_crs = format!("projjson:{key_name}");
        let ref_bytes =
            make_native_parquet(&ref_crs, &[(key_name, projjson)], Edges::Planar, rows, 2);

        let inline_file = ParquetFile::from_slice(&inline_bytes).unwrap();
        let ref_file = ParquetFile::from_slice(&ref_bytes).unwrap();
        let inline_idx = GeoParquetSpatialIndex::from_meta(inline_file.metadata()).unwrap();
        let ref_idx = GeoParquetSpatialIndex::from_meta(ref_file.metadata()).unwrap();

        let inline_crs = inline_idx.crs_state().unwrap().declared().unwrap();
        let ref_crs_parsed = ref_idx.crs_state().unwrap().declared().unwrap();

        total_checks += 1;
        if ref_crs_parsed != inline_crs {
            failures.push(format!(
                "{label}: parsed GeoCrs mismatch: ref={ref_crs_parsed:?} vs inline={inline_crs:?}"
            ));
        }

        total_checks += 1;
        if ref_crs_parsed.is_wgs84() != expect_wgs84 {
            failures.push(format!(
                "{label}: is_wgs84 mismatch: got {} expected {expect_wgs84}",
                ref_crs_parsed.is_wgs84()
            ));
        }

        total_checks += 1;
        if ref_idx.row_group_bounds() != inline_idx.row_group_bounds()
            || ref_idx.file_bounds() != inline_idx.file_bounds()
        {
            failures.push(format!(
                "{label}: spatial bounds mismatch: ref=({:?}, {:?}) vs inline=({:?}, {:?})",
                ref_idx.row_group_bounds(),
                ref_idx.file_bounds(),
                inline_idx.row_group_bounds(),
                inline_idx.file_bounds(),
            ));
        }

        // Targeted X-only disjoint query (same Y range, disjoint X range) to verify
        // planar/geographic CRS semantics are preserved through `projjson:<key_name>`.
        let x_disjoint_query = match semantics {
            "planar" => [100_000.0, 4_500_000.0, 200_000.0, 4_510_000.0],
            _ => [10.0, 37.5, 20.0, 38.0],
        };
        let expect_x_prune = semantics != "unresolved";
        total_checks += 1;
        let ref_prune_rg0 = ref_idx.can_prune_row_group(0, x_disjoint_query);
        let inline_prune_rg0 = inline_idx.can_prune_row_group(0, x_disjoint_query);
        if ref_prune_rg0 != inline_prune_rg0 || ref_prune_rg0 != expect_x_prune {
            failures.push(format!(
                "{label}: X-disjoint rg0 prune mismatch: ref={ref_prune_rg0} inline={inline_prune_rg0} expected={expect_x_prune}"
            ));
        }

        // 24 seeded queries per CRS comparing ref vs inline pruning decisions.
        for q_idx in 0..24 {
            let query = match semantics {
                "planar" => {
                    let x0 = rng.next_range(0.0, 900_000.0);
                    let y0 = rng.next_range(4_400_000.0, 4_600_000.0);
                    [
                        x0,
                        y0,
                        x0 + rng.next_range(0.0, 100_000.0),
                        y0 + rng.next_range(0.0, 20_000.0),
                    ]
                }
                _ => {
                    let w = rng.next_range(-180.0, 180.0);
                    let e = rng.next_range(-180.0, 180.0);
                    let s = rng.next_range(-85.0, 80.0);
                    let n = (s + rng.next_range(0.0, 15.0)).min(90.0);
                    [w, s, e, n]
                }
            };
            total_checks += 3;
            if ref_idx.can_prune_file(query) != inline_idx.can_prune_file(query)
                || ref_idx.can_prune_row_group(0, query) != inline_idx.can_prune_row_group(0, query)
                || ref_idx.can_prune_row_group(1, query) != inline_idx.can_prune_row_group(1, query)
            {
                failures.push(format!(
                    "{label} seeded q#{q_idx} ({query:?}): prune mismatch between projjson:<key> and inline"
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "{} / {total_checks} checks failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn projjson_key_reference_works_for_geography_and_overrides_legacy_geo() {
    // Geography logical type with projjson:<key_name>
    let rows = vec![
        encode_wkb_point(-122.4, 37.7),
        encode_wkb_point(175.0, 37.7),
    ];
    let bytes = make_native_parquet(
        "projjson:crs_key",
        &[("crs_key", OGC_CRS84_PROJJSON)],
        Edges::Spherical,
        rows,
        1,
    );
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let idx = GeoParquetSpatialIndex::from_meta(file.metadata()).unwrap();
    let primary = idx.primary_meta().unwrap();
    assert_eq!(primary.edges(), Edges::Spherical);
    assert!(primary.crs_state().is_wgs84());
    assert_eq!(
        primary.crs_state().declared().unwrap().authority(),
        Some("OGC")
    );
    assert_eq!(
        primary.crs_state().declared().unwrap().code_str(),
        Some("CRS84")
    );
    assert!(idx.can_prune_row_group(0, [10.0, 37.0, 20.0, 38.0]));
}

#[test]
fn malformed_projjson_key_references_are_rejected() {
    let rows = vec![encode_wkb_point(0.0, 0.0)];

    // 1. Missing key
    let bytes = make_native_parquet(
        "projjson:does_not_exist",
        &[],
        Edges::Planar,
        rows.clone(),
        1,
    );
    let meta = ParquetFile::from_slice(&bytes).unwrap().into_metadata();
    assert!(matches!(
        parse_geo_metadata(&meta),
        Err(ParquetError::Corrupt { .. })
    ));

    // 2. Empty key name ("projjson:")
    let bytes = make_native_parquet("projjson:", &[], Edges::Planar, rows.clone(), 1);
    let meta = ParquetFile::from_slice(&bytes).unwrap().into_metadata();
    assert!(matches!(
        parse_geo_metadata(&meta),
        Err(ParquetError::Corrupt { .. })
    ));

    // 3. Invalid JSON in referenced key_value_metadata
    let bytes = make_native_parquet(
        "projjson:bad_json",
        &[("bad_json", "{not json")],
        Edges::Planar,
        rows.clone(),
        1,
    );
    let meta = ParquetFile::from_slice(&bytes).unwrap().into_metadata();
    assert!(matches!(
        parse_geo_metadata(&meta),
        Err(ParquetError::Corrupt { .. })
    ));

    // 4. Non-object JSON (string, array, null, empty object) in referenced key_value_metadata
    for (k, v) in [
        ("str_val", "\"EPSG:4326\""),
        ("arr_val", "[]"),
        ("null_val", "null"),
        ("empty_obj", "{}"),
    ] {
        let bytes = make_native_parquet(
            &format!("projjson:{k}"),
            &[(k, v)],
            Edges::Planar,
            rows.clone(),
            1,
        );
        let meta = ParquetFile::from_slice(&bytes).unwrap().into_metadata();
        assert!(
            matches!(parse_geo_metadata(&meta), Err(ParquetError::Corrupt { .. })),
            "expected Corrupt for projjson:{k}"
        );
    }
}
