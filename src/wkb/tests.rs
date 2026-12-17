use super::*;
use crate::test_support::writer::encode::*;

#[derive(Default)]
struct Counter {
    points: usize,
    coords: usize,
    polygons: usize,
    rings: usize,
    srids: Vec<u32>,
}

impl WkbVisitor for Counter {
    fn on_srid(&mut self, srid: u32) -> Result<(), WkbDecodeError> {
        self.srids.push(srid);
        Ok(())
    }
    fn on_point(&mut self, _xy: [f64; 2]) -> Result<(), WkbDecodeError> {
        self.points += 1;
        Ok(())
    }
    fn on_linestring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        self.coords += coords.len();
        Ok(())
    }
    fn begin_polygon(&mut self, _num_rings: usize) -> Result<(), WkbDecodeError> {
        self.polygons += 1;
        Ok(())
    }
    fn on_ring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        self.rings += 1;
        self.coords += coords.len();
        Ok(())
    }
}

#[test]
fn encoders_roundtrip_and_truncated_srid_on_unsupported_type_is_malformed() {
    let pt = encode_wkb_point(12.5, -34.25);
    let mut c = Counter::default();
    assert_eq!(walk_wkb(&pt, WkbValidation::Strict, &mut c), Ok(pt.len()));
    assert_eq!(c.points, 1);

    let poly = encode_wkb_bbox_polygon([0.0, 1.0, 2.0, 3.0]);
    let mut c = Counter::default();
    assert_eq!(
        walk_wkb(&poly, WkbValidation::Strict, &mut c),
        Ok(poly.len())
    );
    assert_eq!((c.polygons, c.rings, c.coords), (1, 1, 5));

    let mp = encode_wkb_multipolygon(&[
        vec![vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]],
        vec![vec![[2.0, 2.0], [3.0, 2.0], [2.0, 3.0], [2.0, 2.0]]],
    ]);
    let mut c = Counter::default();
    assert_eq!(walk_wkb(&mp, WkbValidation::Strict, &mut c), Ok(mp.len()));
    assert_eq!((c.polygons, c.rings, c.coords), (2, 2, 8));

    // CircularString (type 8) with EWKB SRID flag: 0..=3 trailing SRID bytes must be
    // Malformed, while a complete 4-byte SRID returns UnsupportedType.
    let hdr = [1u8, 8, 0, 0, 0x20];
    for extra in 0..=3 {
        let mut buf = hdr.to_vec();
        buf.extend(std::iter::repeat_n(0u8, extra));
        assert!(matches!(
            walk_wkb(&buf, WkbValidation::Strict, &mut Counter::default()),
            Err(WkbDecodeError::Malformed(_))
        ));
    }
    let mut full = hdr.to_vec();
    full.extend_from_slice(&4326u32.to_le_bytes());
    assert!(matches!(
        walk_wkb(&full, WkbValidation::Strict, &mut Counter::default()),
        Err(WkbDecodeError::UnsupportedType(_))
    ));
}

#[test]
fn big_endian_ewkb_srid_and_depth_bounds() {
    let mut be = vec![0u8];
    be.extend_from_slice(&(1u32 | 0x8000_0000 | 0x2000_0000).to_be_bytes());
    be.extend_from_slice(&4326u32.to_be_bytes());
    be.extend_from_slice(&1.0f64.to_be_bytes());
    be.extend_from_slice(&2.0f64.to_be_bytes());
    be.extend_from_slice(&3.0f64.to_be_bytes());
    be.push(0xFF);
    let mut c = Counter::default();
    assert!(matches!(
        walk_wkb(&be, WkbValidation::Strict, &mut Counter::default()),
        Err(WkbDecodeError::Malformed(_))
    ));
    assert_eq!(
        walk_wkb(&be, WkbValidation::AllowTrailingBytes, &mut c),
        Ok(be.len() - 1)
    );
    assert_eq!((c.srids, c.points), (vec![4326], 1));

    let make_nested = |levels: usize| {
        let mut b = Vec::new();
        for _ in 0..levels {
            b.push(1u8);
            b.extend_from_slice(&7u32.to_le_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
        }
        b.extend_from_slice(&encode_wkb_point(0.0, 0.0));
        b
    };
    assert!(
        walk_wkb(
            &make_nested(8),
            WkbValidation::Strict,
            &mut Counter::default()
        )
        .is_ok()
    );
    assert!(matches!(
        walk_wkb(
            &make_nested(9),
            WkbValidation::Strict,
            &mut Counter::default()
        ),
        Err(WkbDecodeError::Malformed(_))
    ));
}

fn word(out: &mut Vec<u8>, n: u32, le: bool) {
    out.extend(if le { n.to_le_bytes() } else { n.to_be_bytes() });
}

// Independent wire fixtures. Nested headers use the opposite byte order.
fn fixture(kind: u32, band: u32, le: bool) -> Vec<u8> {
    let mut b = vec![u8::from(le)];
    word(&mut b, 1000 * band + kind, le);
    if kind != 1 {
        word(&mut b, 1, le);
    }
    if kind == 3 {
        word(&mut b, 1, le);
    }
    if kind >= 4 {
        b.extend(fixture(if kind == 7 { 1 } else { kind - 3 }, band, !le));
    } else {
        let mut ordinates = vec![-2.5f64, 3.25];
        if band == 1 || band == 3 {
            ordinates.push(7.25);
        }
        if band >= 2 {
            ordinates.push(-8.5);
        }
        for v in ordinates {
            b.extend(if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
    }
    b
}

const LAYOUTS: [WkbDims; 4] = [WkbDims::Xy, WkbDims::Xyz, WkbDims::Xym, WkbDims::Xyzm];

#[test]
fn wire_matrix_and_checked_encoder_roundtrips() {
    for (band, dims) in LAYOUTS.into_iter().enumerate() {
        let z = matches!(band, 1 | 3).then_some(7.25);
        let m = (band >= 2).then_some(-8.5);
        let c = WkbCoord {
            x: -2.5,
            y: 3.25,
            z,
            m,
        };
        let p = WkbGeometry::Point(Some(c));
        let line = vec![c];
        let poly = vec![line.clone()];
        let inputs = [
            p.clone(),
            WkbGeometry::LineString(line.clone()),
            WkbGeometry::Polygon(poly.clone()),
            WkbGeometry::MultiPoint(vec![Some(c)]),
            WkbGeometry::MultiLineString(vec![line]),
            WkbGeometry::MultiPolygon(vec![poly]),
            WkbGeometry::GeometryCollection(vec![p]),
        ];
        for (i, input) in inputs.iter().enumerate() {
            let kind = i as u32 + 1;
            let expected = WkbSummary {
                geospatial_types: vec![(band * 1000 + i + 1) as i32],
                bounds: Some(WkbBounds {
                    xmin: c.x,
                    xmax: c.x,
                    ymin: c.y,
                    ymax: c.y,
                    zmin: z,
                    zmax: z,
                    mmin: m,
                    mmax: m,
                }),
            };
            for le in [false, true] {
                let wire = fixture(kind, band as u32, le);
                assert_eq!(wkb_summary(&wire).unwrap(), expected);
                for end in 0..wire.len() {
                    assert!(matches!(
                        wkb_summary(&wire[..end]),
                        Err(WkbDecodeError::Malformed(_))
                    ));
                }
            }
            for srid in [None, Some(4326)] {
                let bytes = encode_wkb(input, dims, srid).unwrap();
                let mut counter = Counter::default();
                assert_eq!(
                    walk_wkb(&bytes, WkbValidation::Strict, &mut counter),
                    Ok(bytes.len())
                );
                assert_eq!(counter.srids, srid.into_iter().collect::<Vec<_>>());
                assert_eq!(wkb_summary(&bytes).unwrap(), expected);
            }
        }
    }
}

#[test]
fn dimensional_flags_are_unioned() {
    for iso_band in 0..4 {
        for flags in 0..4 {
            let mut b = fixture(1, iso_band | flags, true);
            let code = (1000 * iso_band + 1) | ((flags & 1) << 31) | ((flags & 2) << 29);
            b[1..5].copy_from_slice(&code.to_le_bytes());
            assert_eq!(
                wkb_summary(&b).unwrap().geospatial_types,
                [((iso_band | flags) * 1000 + 1) as i32]
            );
            b[4] |= 0x10;
            assert!(matches!(wkb_summary(&b), Err(WkbDecodeError::Malformed(_))));
        }
    }
}

#[derive(Default)]
struct EmptyPoints(Vec<WkbDims>);
impl WkbVisitor for EmptyPoints {
    fn on_empty_point(&mut self, dims: WkbDims) -> Result<(), WkbDecodeError> {
        self.0.push(dims);
        Ok(())
    }
}
#[test]
fn empty_points_and_invalid_ordinates() {
    for (band, dims) in LAYOUTS.into_iter().enumerate() {
        let empty = encode_wkb(&WkbGeometry::Point(None), dims, None).unwrap();
        let mut visitor = EmptyPoints::default();
        walk_wkb(&empty, WkbValidation::Strict, &mut visitor).unwrap();
        assert_eq!(visitor.0, [dims]);
        let summary = wkb_summary(&empty).unwrap();
        assert!(summary.is_empty());
        assert_eq!(summary.geospatial_types, [(band * 1000 + 1) as i32]);
        for kind in 1..=3 {
            let b = fixture(kind, band as u32, true);
            let start = b.len() - dims.stride();
            for at in (start..b.len()).step_by(8) {
                for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let mut bad = b.clone();
                    bad[at..at + 8].copy_from_slice(&v.to_le_bytes());
                    assert!(matches!(
                        walk_wkb(&bad, WkbValidation::Strict, &mut Counter::default()),
                        Err(WkbDecodeError::NonFinite(_))
                    ));
                }
            }
        }
    }
}

#[test]
fn merged_summary_tracks_each_axis_and_empty_types() {
    let mut s = wkb_summary(&fixture(1, 1, true)).unwrap();
    let a = WkbCoord {
        x: -10.,
        y: 15.,
        z: None,
        m: Some(24.),
    };
    let b = WkbCoord {
        x: 22.,
        y: -9.,
        z: None,
        m: Some(13.),
    };
    let line = encode_wkb(&WkbGeometry::LineString(vec![a, b]), WkbDims::Xym, None).unwrap();
    let l = wkb_summary(&line).unwrap();
    s.merge(&l);
    s.merge(&l);
    let mut mixed = vec![1, 7, 0, 0, 0, 2, 0, 0, 0];
    mixed.extend(encode_wkb(&WkbGeometry::Point(None), WkbDims::Xyzm, None).unwrap());
    mixed.extend(line);
    let group = wkb_summary(&mixed).unwrap();
    assert_eq!(group.bounds, l.bounds);
    s.merge(&group);
    let empty = encode_wkb(&WkbGeometry::Point(None), WkbDims::Xyzm, None).unwrap();
    s.merge(&wkb_summary(&empty).unwrap());
    assert_eq!(s.geospatial_types, [7, 1001, 2002, 3001]);
    assert_eq!(
        s.bounds,
        Some(WkbBounds {
            xmin: -10.,
            xmax: 22.,
            ymin: -9.,
            ymax: 15.,
            zmin: Some(7.25),
            zmax: Some(7.25),
            mmin: Some(13.),
            mmax: Some(24.)
        })
    );
}

#[test]
fn count_kind_order_and_trailing_errors() {
    for kind in 2..=7 {
        let mut b = fixture(kind, 0, true);
        b[5..9].fill(255);
        assert!(matches!(wkb_summary(&b), Err(WkbDecodeError::Malformed(_))));
    }
    for multi in 4..=6 {
        let mut b = vec![1, multi, 0, 0, 0, 1, 0, 0, 0];
        b.extend(fixture(7, 0, false));
        assert!(matches!(wkb_summary(&b), Err(WkbDecodeError::Malformed(_))));
        assert_eq!(
            walk_wkb(&b, WkbValidation::Lenient, &mut Counter::default()),
            Ok(b.len())
        );
    }
    let mut b = fixture(1, 0, true);
    b.push(0);
    assert!(matches!(wkb_summary(&b), Err(WkbDecodeError::Malformed(_))));
    assert!(matches!(
        walk_wkb(&b, WkbValidation::Strict, &mut Counter::default()),
        Err(WkbDecodeError::Malformed(_))
    ));
    b[0] = 2;
    assert!(walk_wkb(&b, WkbValidation::Lenient, &mut Counter::default()).is_err());
}

#[test]
fn encoder_rejects_invalid_inputs_and_closes_rings() {
    let p = WkbCoord {
        x: 1.,
        y: 2.,
        z: None,
        m: None,
    };
    assert_eq!(
        encode_wkb(&WkbGeometry::Point(Some(p)), WkbDims::Xym, None),
        Err(WkbEncodeError::DimensionMismatch)
    );
    let bad = WkbCoord { y: f64::NAN, ..p };
    assert_eq!(
        encode_wkb(&WkbGeometry::LineString(vec![bad]), WkbDims::Xy, None),
        Err(WkbEncodeError::NonFinite)
    );
    let mut nested = WkbGeometry::Point(None);
    for _ in 0..=MAX_WKB_DEPTH {
        nested = WkbGeometry::GeometryCollection(vec![nested]);
    }
    assert_eq!(
        encode_wkb(&nested, WkbDims::Xy, None),
        Err(WkbEncodeError::Depth)
    );
    let poly = WkbGeometry::Polygon(vec![vec![
        p,
        WkbCoord { x: 3., ..p },
        WkbCoord { y: 4., ..p },
    ]]);
    assert_eq!(
        encode_wkb(&poly, WkbDims::Xy, None).unwrap(),
        encode_wkb_polygon(&[vec![[1., 2.], [3., 2.], [1., 4.]]])
    );
}

#[test]
fn visitor_sees_nested_codes_and_raw_vertex_layout() {
    struct Inspect {
        codes: Vec<u32>,
    }
    impl WkbVisitor for Inspect {
        fn on_geometry_header(
            &mut self,
            kind: WkbKind,
            dims: WkbDims,
            code: u32,
        ) -> Result<(), WkbDecodeError> {
            assert_eq!(kind.iso_type_code(dims), code);
            self.codes.push(code);
            Ok(())
        }
        fn on_linestring(&mut self, mut coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
            assert_eq!(coords.dims(), WkbDims::Xym);
            assert!(!coords.is_little_endian());
            assert_eq!(&coords.as_bytes()[16..], &(-8.5f64).to_be_bytes());
            assert_eq!(coords.clone().next(), Some([-2.5, 3.25]));
            assert_eq!(coords.next_coord().unwrap().m, Some(-8.5));
            assert!(coords.as_bytes().is_empty());
            Ok(())
        }
    }
    let mut v = Inspect { codes: vec![] };
    walk_wkb(&fixture(5, 2, true), WkbValidation::Strict, &mut v).unwrap();
    assert_eq!(v.codes, [2005, 2002]);
}

#[test]
fn sequence_bounds_match_scalar_reduction_and_iteration() {
    for dims in LAYOUTS {
        for little in [false, true] {
            for n in 0..18 {
                let mut wire = vec![u8::from(little)];
                word(&mut wire, WkbKind::LineString.iso_type_code(dims), little);
                word(&mut wire, n, little);
                let mut expected = Vec::new();
                let mut lo = [f64::INFINITY; 4];
                let mut hi = [f64::NEG_INFINITY; 4];
                let axes = dims.stride() / 8;
                for i in 0..n {
                    let values = [
                        if i % 2 == 0 { -0.0 } else { 0.0 },
                        f64::from((i * 17) % 11) - 5.0,
                        if i % 3 == 0 { f64::MAX } else { -f64::MAX },
                        f64::from_bits(u64::from(i) + 1),
                    ];
                    expected.push(values);
                    for (axis, v) in values[..axes].iter().copied().enumerate() {
                        lo[axis] = lo[axis].min(v);
                        hi[axis] = hi[axis].max(v);
                        wire.extend(if little {
                            v.to_le_bytes()
                        } else {
                            v.to_be_bytes()
                        });
                    }
                }

                let mut coords = WkbCoordIter {
                    bytes: &wire[9..],
                    dims,
                    little,
                };
                for (i, values) in expected.iter().enumerate() {
                    assert_eq!(coords.len(), expected.len() - i);
                    assert_eq!(coords.clone().next(), Some([values[0], values[1]]));
                    let c = coords.next_coord().unwrap();
                    assert_eq!(c.x.to_bits(), values[0].to_bits());
                    assert_eq!(c.y, values[1]);
                    assert_eq!(c.z, dims.has_z().then_some(values[2]));
                    assert_eq!(c.m, dims.has_m().then_some(values[axes - 1]));
                }
                assert!(coords.next().is_none() && coords.next_coord().is_none());
                let bounds = wkb_summary(&wire).unwrap().bounds;
                if n == 0 {
                    assert!(bounds.is_none());
                    continue;
                }
                let b = bounds.unwrap();
                for (actual, expected) in [
                    (Some(b.xmin), Some(lo[0])),
                    (Some(b.xmax), Some(hi[0])),
                    (Some(b.ymin), Some(lo[1])),
                    (Some(b.ymax), Some(hi[1])),
                    (b.zmin, dims.has_z().then_some(lo[2])),
                    (b.zmax, dims.has_z().then_some(hi[2])),
                    (b.mmin, dims.has_m().then_some(lo[axes - 1])),
                    (b.mmax, dims.has_m().then_some(hi[axes - 1])),
                ] {
                    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
                }
            }
        }
    }
}

#[test]
fn nonfinite_in_any_lane_rejected_before_sequence_callback() {
    for dims in LAYOUTS {
        for little in [false, true] {
            let mut line = vec![u8::from(little)];
            word(&mut line, WkbKind::LineString.iso_type_code(dims), little);
            word(&mut line, 131, little);
            line.resize(9 + 131 * dims.stride(), 0);
            for offset in (9..line.len()).step_by(8) {
                for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    line[offset..offset + 8].copy_from_slice(&if little {
                        bad.to_le_bytes()
                    } else {
                        bad.to_be_bytes()
                    });
                    let mut counter = Counter::default();
                    assert!(matches!(
                        walk_wkb(&line, WkbValidation::Strict, &mut counter),
                        Err(WkbDecodeError::NonFinite(_))
                    ));
                    assert_eq!(counter.coords, 0);
                    assert!(matches!(
                        wkb_summary(&line),
                        Err(WkbDecodeError::NonFinite(_))
                    ));
                }
                line[offset..offset + 8].fill(0);
            }
        }
    }
}

#[test]
fn polygon_writer_preserves_all_ordinate_bits_and_ring_counts() {
    let nan = f64::from_bits(0x7ff8_0123_4567_89ab);
    let rings = vec![
        vec![],
        vec![[-0.0, nan]],
        vec![[1.0, 2.0], [-0.0, nan]],
        vec![[3., 4.], [3., 4.]],
        (0..33).map(|i| [f64::from(i), nan]).collect(),
    ];
    let mut wire = vec![1, 3, 0, 0, 0, 5, 0, 0, 0];
    for (ring, count) in rings.iter().zip([0, 1, 3, 2, 34]) {
        word(&mut wire, count, true);
        for point in ring.iter().cycle().take(count as usize) {
            for value in point {
                wire.extend(value.to_le_bytes());
            }
        }
    }
    assert_eq!(encode_wkb_polygon(&rings), wire);

    // Slice-based and *_into encoders produce identical output without intermediate Vecs.
    let ring_slice: &[[f64; 2]] = &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let mut buf = Vec::new();
    encode_wkb_polygon_into(&[ring_slice], &mut buf);
    assert_eq!(buf, encode_wkb_polygon(&[ring_slice]));
    let mut mp_buf = Vec::new();
    encode_wkb_multipolygon_into(&[&[ring_slice][..]], &mut mp_buf);
    assert_eq!(mp_buf, encode_wkb_multipolygon(&[&[ring_slice][..]]));

    let mut pt_buf = Vec::new();
    encode_wkb_point_into(1.5, -2.5, &mut pt_buf);
    assert_eq!(pt_buf, encode_wkb_point(1.5, -2.5));

    let mut summary = WkbSummary::default();
    let row = summary.observe_wkb(&buf).unwrap();
    assert_eq!(row.iso_type_code, 3);
    assert_eq!(summary.geospatial_types, vec![3]);
    assert_eq!(
        WkbCoord::xy(1., 2.),
        WkbCoord {
            x: 1.,
            y: 2.,
            z: None,
            m: None
        }
    );
    assert_eq!(
        WkbCoord::xyz(1., 2., 3.),
        WkbCoord {
            x: 1.,
            y: 2.,
            z: Some(3.),
            m: None
        }
    );
}

#[test]
fn xy_polygon_summaries_match_walker_on_wire_boundaries() {
    let outer = vec![[-0.0, 0.0], [4., 4.], [4., 0.], [-0.0, 0.0]];
    let hole = vec![[1., 1.], [2., 2.], [2., 1.], [1., 1.]];
    let rings = vec![outer, vec![], hole];
    let poly = encode_wkb_polygon(&rings);
    let multi = encode_wkb_multipolygon(&[vec![], rings]);
    let check = |bytes: &[u8]| {
        assert_eq!(wkb_row_summary(bytes), summary::walker_summary(bytes));
    };
    for bytes in [&poly, &multi] {
        for end in 0..=bytes.len() {
            check(&bytes[..end]);
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        check(&trailing);
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = bytes.clone();
            let last = bad.len() - 8;
            bad[last..].copy_from_slice(&value.to_le_bytes());
            check(&bad);
        }
    }
    check(&encode_wkb_polygon(&[Vec::<[f64; 2]>::new()]));
    let mut mixed_endian = multi.clone();
    mixed_endian[5..9].copy_from_slice(&3u32.to_le_bytes());
    mixed_endian.extend(fixture(3, 0, false));
    assert!(wkb_row_summary(&mixed_endian).is_ok());
    check(&mixed_endian);
    let mut invalid_child = multi;
    invalid_child[10] = 2;
    check(&invalid_child);
}

#[test]
fn strict_multi_children_require_matching_dimensions() {
    for multi_kind in [4u32, 5, 6] {
        let child_kind = multi_kind - 3;
        for parent_band in 0u32..4 {
            for child_band in 0u32..4 {
                let mut wkb = vec![1u8];
                word(&mut wkb, 1000 * parent_band + multi_kind, true);
                word(&mut wkb, 1, true);
                wkb.extend(fixture(child_kind, child_band, true));

                if parent_band == child_band {
                    assert!(wkb_summary(&wkb).is_ok());
                    assert_eq!(
                        walk_wkb(&wkb, WkbValidation::Strict, &mut Counter::default()),
                        Ok(wkb.len())
                    );
                } else {
                    assert!(matches!(
                        wkb_summary(&wkb),
                        Err(WkbDecodeError::Malformed(_))
                    ));
                    assert!(matches!(
                        walk_wkb(&wkb, WkbValidation::Strict, &mut Counter::default()),
                        Err(WkbDecodeError::Malformed(_))
                    ));
                    assert!(matches!(
                        walk_wkb(
                            &wkb,
                            WkbValidation::AllowTrailingBytes,
                            &mut Counter::default()
                        ),
                        Err(WkbDecodeError::Malformed(_))
                    ));
                    assert_eq!(
                        walk_wkb(&wkb, WkbValidation::Lenient, &mut Counter::default()),
                        Ok(wkb.len())
                    );
                }
            }
        }
    }

    // Matching dimensions expressed via EWKB Z flag on child inside ISO MultiPointZ is accepted.
    let mut ewkb_child = vec![1u8];
    word(&mut ewkb_child, 1004, true);
    word(&mut ewkb_child, 1, true);
    let mut pt_z = fixture(1, 1, true);
    pt_z[1..5].copy_from_slice(&(1u32 | 0x8000_0000).to_le_bytes());
    ewkb_child.extend(pt_z);
    assert!(wkb_summary(&ewkb_child).is_ok());

    // GeometryCollection remains free to hold heterogeneous child dimensions under Strict.
    let mut gc = vec![1u8];
    word(&mut gc, 1007, true); // GeometryCollectionZ
    word(&mut gc, 2, true);
    gc.extend(fixture(1, 0, true)); // XY Point
    gc.extend(fixture(2, 2, true)); // XYM LineString
    assert_eq!(
        walk_wkb(&gc, WkbValidation::Strict, &mut Counter::default()),
        Ok(gc.len())
    );
    assert!(wkb_summary(&gc).is_ok());
}
