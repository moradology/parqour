//! Source geometries and expected vertex order, independent of either WKB codec.
use mini_parquet::wkb::{WkbCoord, WkbDims, WkbGeometry as G};

pub struct Case {
    pub name: String,
    pub geometry: G,
    pub dims: WkbDims,
    pub code: i32,
    pub srid: Option<u32>,
    pub vertices: Vec<WkbCoord>,
}

pub fn cases() -> Vec<Case> {
    use WkbDims::*;
    let mut cases = Vec::new();
    for (dims, band) in [(Xy, 0), (Xyz, 1000), (Xym, 2000), (Xyzm, 3000)] {
        let coord = |x, y, z, m| WkbCoord {
            x,
            y,
            z: matches!(dims, Xyz | Xyzm).then_some(z),
            m: matches!(dims, Xym | Xyzm).then_some(m),
        };
        let a = coord(-179.75, -0.0, 12.25, -80.5);
        let b = coord(179.25, -3.125, -3.5, 100.25);
        let c = coord(1.75, 42.5, 7.125, -2.0);
        let h0 = coord(0.0, 10.0, 1.0, 1.0);
        let h1 = coord(0.0, 20.0, 2.0, 2.0);
        let h2 = coord(10.0, 20.0, 3.0, 3.0);
        let h3 = coord(10.0, 10.0, 4.0, 4.0);
        let outer = vec![
            coord(-20.0, -20.0, 0.5, -1.0),
            coord(40.0, -20.0, 1.5, -2.0),
            coord(40.0, 40.0, 2.5, -3.0),
            coord(-20.0, 40.0, 3.5, -4.0),
            coord(-20.0, -20.0, 0.5, -1.0),
        ];
        let hole = vec![h0, h1, h2, h3, h0];
        let poly_with_hole = vec![outer.clone(), hole.clone()];
        let poly_with_hole_verts: Vec<WkbCoord> =
            outer.iter().chain(&hole).copied().collect();
        let line = vec![b, a];
        let ring = vec![a, b, c, a];
        let polygon = vec![ring.clone()];
        let multi_poly_rings = vec![poly_with_hole.clone(), polygon.clone()];
        let multi_poly_rings_verts: Vec<WkbCoord> = poly_with_hole_verts
            .iter()
            .chain(&ring)
            .copied()
            .collect();
        let point = G::Point(Some(c));
        for (name, kind, geometry, vertices, srid) in [
            ("point", 1, point.clone(), vec![c], None),
            ("line", 2, G::LineString(line.clone()), line.clone(), None),
            (
                "polygon",
                3,
                G::Polygon(polygon.clone()),
                ring.clone(),
                None,
            ),
            (
                "polygon_hole",
                3,
                G::Polygon(poly_with_hole),
                poly_with_hole_verts,
                None,
            ),
            (
                "multipoint",
                4,
                G::MultiPoint(vec![Some(a), Some(c)]),
                vec![a, c],
                None,
            ),
            (
                "multiline",
                5,
                G::MultiLineString(vec![line.clone(), vec![a, c]]),
                vec![b, a, a, c],
                None,
            ),
            (
                "multipolygon",
                6,
                G::MultiPolygon(vec![polygon]),
                ring,
                None,
            ),
            (
                "multipolygon_multi_ring",
                6,
                G::MultiPolygon(multi_poly_rings),
                multi_poly_rings_verts,
                None,
            ),
            (
                "collection",
                7,
                G::GeometryCollection(vec![point.clone(), G::LineString(line)]),
                vec![c, b, a],
                None,
            ),
            ("empty_point", 1, G::Point(None), vec![], None),
            ("srid", 1, point, vec![c], Some(4326)),
        ] {
            cases.push(Case {
                name: format!("{name}_{dims:?}"),
                geometry,
                dims,
                code: band + kind,
                srid,
                vertices,
            });
        }
    }
    cases
}

pub fn ordinates(c: &WkbCoord) -> Vec<f64> {
    [Some(c.x), Some(c.y), c.z, c.m]
        .into_iter()
        .flatten()
        .collect()
}
