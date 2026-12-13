#![cfg(feature = "geoparquet")]
#![forbid(unsafe_code)]

#[path = "oracle/wkb_corpus.rs"]
mod corpus;

use geo_traits::*;
use geo_types::{
    Geometry, GeometryCollection, LineString, MultiLineString, MultiPoint, MultiPolygon, Point,
    Polygon,
};
use parqour::wkb::*;
use wkb::Endianness;
use wkb::writer::{WriteOptions, write_geometry};

#[derive(Default)]
struct Vertices {
    xy: Vec<[u64; 2]>,
    empty_points: usize,
}

impl WkbVisitor for Vertices {
    fn on_empty_point(&mut self, _: WkbDims) -> Result<(), WkbDecodeError> {
        self.empty_points += 1;
        Ok(())
    }
    fn on_point(&mut self, xy: [f64; 2]) -> Result<(), WkbDecodeError> {
        self.xy.push(xy.map(f64::to_bits));
        Ok(())
    }
    fn on_ring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        self.xy.extend(coords.map(|xy| xy.map(f64::to_bits)));
        Ok(())
    }
    fn on_linestring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        self.on_ring(coords)
    }
}

#[test]
fn georust_to_parqour() {
    let a = [-179.125, -0.0];
    let b = [179.75, -4.5];
    let shell = vec![a, b, [5., 52.], a];
    let hole = vec![[1., 1.], [2., 3.], [4., 1.], [1., 1.]];
    let polygon = Polygon::new(shell.clone().into(), vec![hole.clone().into()]);
    let rings = [shell, hole].concat();
    let p = Point::from(a);
    let line = LineString::from(vec![a, b]);
    let cases: Vec<(i32, Geometry, Vec<[f64; 2]>)> = vec![
        (1, p.into(), vec![a]),
        (2, line.clone().into(), vec![a, b]),
        (3, polygon.clone().into(), rings.clone()),
        (
            4,
            MultiPoint::from(vec![p, Point::from(b)]).into(),
            vec![a, b],
        ),
        (
            5,
            MultiLineString::new(vec![line.clone(), line.clone()]).into(),
            vec![a, b, a, b],
        ),
        (6, MultiPolygon::new(vec![polygon]).into(), rings),
        (
            7,
            Geometry::GeometryCollection(GeometryCollection::new_from(vec![p.into(), line.into()])),
            vec![a, a, b],
        ),
        (1, Point::new(f64::NAN, f64::NAN).into(), vec![]),
        (2, LineString::new(vec![]).into(), vec![]),
        (3, Polygon::empty().into(), vec![]),
        (4, MultiPoint::new(vec![]).into(), vec![]),
        (5, MultiLineString::new(vec![]).into(), vec![]),
        (6, MultiPolygon::new(vec![]).into(), vec![]),
        (
            7,
            Geometry::GeometryCollection(GeometryCollection::empty()),
            vec![],
        ),
    ];
    for (kind, geom, coords) in cases {
        for endianness in [Endianness::LittleEndian, Endianness::BigEndian] {
            let mut bytes = Vec::new();
            write_geometry(&mut bytes, &geom, &WriteOptions { endianness }).unwrap();
            let mut vertices = Vertices::default();
            assert_eq!(
                walk_wkb(&bytes, parqour::wkb::WkbValidation::Strict, &mut vertices).unwrap(),
                bytes.len()
            );
            assert_eq!(
                vertices.xy,
                coords
                    .iter()
                    .map(|p| p.map(f64::to_bits))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                vertices.empty_points,
                usize::from(kind == 1 && coords.is_empty())
            );
            let summary = wkb_summary(&bytes).unwrap();
            assert_eq!(summary.geospatial_types, [kind]);
            let bounds = coords.iter().map(|&[x, y]| [x, y, x, y]).reduce(|p, q| {
                [
                    p[0].min(q[0]),
                    p[1].min(q[1]),
                    p[2].max(q[2]),
                    p[3].max(q[3]),
                ]
            });
            assert_eq!(
                summary.bounds.map(|b| [b.xmin, b.ymin, b.xmax, b.ymax]),
                bounds
            );
        }
    }
}

type Bits = Vec<Vec<u64>>;

fn bits(c: impl CoordTrait<T = f64>) -> Vec<u64> {
    (0..c.dim().size())
        .map(|i| c.nth_or_panic(i).to_bits())
        .collect()
}

fn line_bits(line: &impl LineStringTrait<T = f64>, out: &mut Bits) {
    out.extend(line.coords().map(bits));
}

fn polygon_bits(poly: &impl PolygonTrait<T = f64>, out: &mut Bits) {
    for ring in poly.exterior().into_iter().chain(poly.interiors()) {
        line_bits(&ring, out);
    }
}

fn inspect(g: &impl GeometryTrait<T = f64>, dims: Dimensions, out: &mut Bits) -> i32 {
    assert_eq!(g.dim(), dims);
    match g.as_type() {
        GeometryType::Point(p) => {
            out.extend(p.coord().map(bits));
            1
        }
        GeometryType::LineString(l) => {
            line_bits(l, out);
            2
        }
        GeometryType::Polygon(p) => {
            polygon_bits(p, out);
            3
        }
        GeometryType::MultiPoint(m) => {
            out.extend(m.points().filter_map(|p| p.coord().map(bits)));
            4
        }
        GeometryType::MultiLineString(m) => {
            for l in m.line_strings() {
                line_bits(&l, out);
            }
            5
        }
        GeometryType::MultiPolygon(m) => {
            for p in m.polygons() {
                polygon_bits(&p, out);
            }
            6
        }
        GeometryType::GeometryCollection(c) => {
            for g in c.geometries() {
                inspect(&g, dims, out);
            }
            7
        }
        _ => panic!("unexpected non-WKB geometry"),
    }
}

fn check(bytes: &[u8], code: i32, srid: Option<u32>, expected: Bits, name: &str) {
    let g = wkb::reader::read_wkb(bytes).unwrap();
    assert_eq!(g.buf(), bytes, "{name}: consumed bytes");
    // wkb 0.9.3 skips the EWKB SRID during parsing and exposes it only in buf().
    let header = u32::from_le_bytes(g.buf()[1..5].try_into().unwrap());
    let actual_srid =
        (header & 0x2000_0000 != 0).then(|| u32::from_le_bytes(g.buf()[5..9].try_into().unwrap()));
    assert_eq!(actual_srid, srid, "{name}: SRID");
    let dims = [
        Dimensions::Xy,
        Dimensions::Xyz,
        Dimensions::Xym,
        Dimensions::Xyzm,
    ][(code / 1000) as usize];
    let mut coords = vec![];
    assert_eq!(inspect(&g, dims, &mut coords), code % 1000, "{name}: type");
    assert_eq!(coords, expected, "{name}: ordinates");
}

#[test]
fn parqour_to_georust() {
    for case in corpus::cases() {
        let bytes = encode_wkb(&case.geometry, case.dims, case.srid).unwrap();
        let expected = case
            .vertices
            .iter()
            .map(|c| corpus::ordinates(c).into_iter().map(f64::to_bits).collect())
            .collect();
        check(&bytes, case.code, case.srid, expected, &case.name);
    }
}

#[test]
fn convenience_encoders_to_georust() {
    let rect = [[-8.5, -1.], [2., -1.], [2., 9.], [-8.5, 9.]];
    let rings = vec![rect.to_vec()];
    let mut closed = rect.to_vec();
    closed.push(rect[0]);
    for (bytes, kind, coords) in [
        (encode_wkb_point(-0.0, 3.), 1, vec![[-0.0, 3.]]),
        (encode_wkb_polygon(&rings), 3, closed.clone()),
        (encode_wkb_multipolygon(&[rings]), 6, closed.clone()),
        (encode_wkb_bbox_polygon([-8.5, -1., 2., 9.]), 3, closed),
    ] {
        check(
            &bytes,
            kind,
            None,
            coords
                .iter()
                .map(|p| p.map(f64::to_bits).to_vec())
                .collect(),
            "convenience encoder",
        );
    }
}

/// Regression oracle for #102: strict WKB validation must reject dimensionally
/// incompatible `Multi*` children (e.g. `MultiPointZ (1004)` containing XY `Point (1)`,
/// or XY `MultiPoint (4)` containing `PointZ (1001)`).
#[test]
#[ignore = "tracks #102: strict WKB accepts dimensionally incompatible Multi* children"]
fn strict_wkb_rejects_dimensionally_incompatible_multi_children_102() {
    // Little-endian MultiPointZ (1004), 1 child: XY Point (1) at (1.0, 2.0)
    let mut mpz_with_xy = Vec::new();
    mpz_with_xy.push(1u8);
    mpz_with_xy.extend_from_slice(&1004u32.to_le_bytes());
    mpz_with_xy.extend_from_slice(&1u32.to_le_bytes());
    mpz_with_xy.push(1u8);
    mpz_with_xy.extend_from_slice(&1u32.to_le_bytes());
    mpz_with_xy.extend_from_slice(&1.0f64.to_le_bytes());
    mpz_with_xy.extend_from_slice(&2.0f64.to_le_bytes());
    assert!(
        parqour::wkb::wkb_summary(&mpz_with_xy).is_err(),
        "strict WKB must reject MultiPointZ containing XY Point"
    );

    // Little-endian XY MultiPoint (4), 1 child: PointZ (1001) at (1.0, 2.0, 3.0)
    let mut mpxy_with_z = Vec::new();
    mpxy_with_z.push(1u8);
    mpxy_with_z.extend_from_slice(&4u32.to_le_bytes());
    mpxy_with_z.extend_from_slice(&1u32.to_le_bytes());
    mpxy_with_z.push(1u8);
    mpxy_with_z.extend_from_slice(&1001u32.to_le_bytes());
    mpxy_with_z.extend_from_slice(&1.0f64.to_le_bytes());
    mpxy_with_z.extend_from_slice(&2.0f64.to_le_bytes());
    mpxy_with_z.extend_from_slice(&3.0f64.to_le_bytes());
    assert!(
        parqour::wkb::wkb_summary(&mpxy_with_z).is_err(),
        "strict WKB must reject XY MultiPoint containing PointZ"
    );
}
