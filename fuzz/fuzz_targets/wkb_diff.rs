//! Differential fuzzer for `parqour::wkb` (`walk_wkb`, `wkb_row_summary`, `wkb_summary`,
//! and LE encoders) against the `wkb 0.9.3` reference crate.
//!
//! Mode 0: raw bytes fed to `walk_wkb` (Strict + AllowTrailingBytes + Lenient), `wkb_row_summary`,
//! `wkb_summary`, and `wkb::reader::read_wkb`.
//!
//! Mode 1: structured WKB generator (Point, LineString, Polygon, Multi*, GeometryCollection,
//! XY/XYZ/XYM/XYZM, LE/BE, ISO/EWKB SRID, empty geometries, NaN/Inf, deep nesting, plus
//! single-byte mutations) cross-checked against `wkb::reader::read_wkb`.
#![no_main]

use arbitrary::{Arbitrary, Unstructured};
use geo_traits::{
    CoordTrait, Dimensions, GeometryCollectionTrait, GeometryTrait, GeometryType, LineStringTrait,
    MultiLineStringTrait, MultiPointTrait, MultiPolygonTrait, PointTrait, PolygonTrait,
};
use libfuzzer_sys::fuzz_target;
use parqour::wkb::{
    WkbCoordIter, WkbDecodeError, WkbDims, WkbKind, WkbValidation, WkbVisitor, walk_wkb,
    wkb_row_summary, wkb_summary,
};
use parqour_fuzz::writer::{encode_wkb_multipolygon, encode_wkb_polygon, encode_wkb_point};

#[derive(Default)]
struct OurCollector {
    xy: Vec<[f64; 2]>,
    kinds: Vec<WkbKind>,
    dims: Vec<WkbDims>,
    srids: Vec<u32>,
}

impl WkbVisitor for OurCollector {
    fn on_geometry_header(
        &mut self,
        kind: WkbKind,
        dims: WkbDims,
        _count: u32,
    ) -> Result<(), WkbDecodeError> {
        self.kinds.push(kind);
        self.dims.push(dims);
        Ok(())
    }

    fn on_srid(&mut self, srid: u32) -> Result<(), WkbDecodeError> {
        self.srids.push(srid);
        Ok(())
    }

    fn on_point(&mut self, xy: [f64; 2]) -> Result<(), WkbDecodeError> {
        self.xy.push(xy);
        Ok(())
    }

    fn on_linestring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        for c in coords {
            self.xy.push(c);
        }
        Ok(())
    }

    fn on_ring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        for c in coords {
            self.xy.push(c);
        }
        Ok(())
    }
}

fn push_ref_coord(
    c: &impl CoordTrait<T = f64>,
    out: &mut Vec<[f64; 2]>,
    has_non_finite: &mut bool,
) {
    let x = c.x();
    let y = c.y();
    let (z, m) = match c.dim() {
        Dimensions::Xy => (None, None),
        Dimensions::Xyz => (c.nth(2), None),
        Dimensions::Xym => (None, c.nth(2)),
        Dimensions::Xyzm => (c.nth(2), c.nth(3)),
        _ => (None, None),
    };
    if !x.is_finite()
        || !y.is_finite()
        || z.is_some_and(|v| !v.is_finite())
        || m.is_some_and(|v| !v.is_finite())
    {
        *has_non_finite = true;
    }
    out.push([x, y]);
}

fn collect_ref_xy(
    geom: &impl GeometryTrait<T = f64>,
    out: &mut Vec<[f64; 2]>,
    has_non_finite: &mut bool,
) {
    match geom.as_type() {
        GeometryType::Point(p) => {
            if let Some(c) = p.coord() {
                if c.x().is_nan() && c.y().is_nan() {
                    return;
                }
                push_ref_coord(&c, out, has_non_finite);
            }
        }
        GeometryType::LineString(ls) => {
            for c in ls.coords() {
                push_ref_coord(&c, out, has_non_finite);
            }
        }
        GeometryType::Polygon(poly) => {
            if let Some(ext) = poly.exterior() {
                for c in ext.coords() {
                    push_ref_coord(&c, out, has_non_finite);
                }
            }
            for ring in poly.interiors() {
                for c in ring.coords() {
                    push_ref_coord(&c, out, has_non_finite);
                }
            }
        }
        GeometryType::MultiPoint(mp) => {
            for pt in mp.points() {
                if let Some(c) = pt.coord() {
                    if c.x().is_nan() && c.y().is_nan() {
                        continue;
                    }
                    push_ref_coord(&c, out, has_non_finite);
                }
            }
        }
        GeometryType::MultiLineString(mls) => {
            for ls in mls.line_strings() {
                for c in ls.coords() {
                    push_ref_coord(&c, out, has_non_finite);
                }
            }
        }
        GeometryType::MultiPolygon(mpoly) => {
            for poly in mpoly.polygons() {
                if let Some(ext) = poly.exterior() {
                    for c in ext.coords() {
                        push_ref_coord(&c, out, has_non_finite);
                    }
                }
                for ring in poly.interiors() {
                    for c in ring.coords() {
                        push_ref_coord(&c, out, has_non_finite);
                    }
                }
            }
        }
        GeometryType::GeometryCollection(gc) => {
            for g in gc.geometries() {
                collect_ref_xy(&g, out, has_non_finite);
            }
        }
        _ => {}
    }
}

fn check_wkb_bytes(bytes: &[u8]) {
    let mut strict_col = OurCollector::default();
    let strict_res = walk_wkb(bytes, WkbValidation::Strict, &mut strict_col);

    let mut trail_col = OurCollector::default();
    let trail_res = walk_wkb(bytes, WkbValidation::AllowTrailingBytes, &mut trail_col);

    let mut lenient_col = OurCollector::default();
    let lenient_res = walk_wkb(bytes, WkbValidation::Lenient, &mut lenient_col);

    let row_sum = wkb_row_summary(bytes);
    let full_sum = wkb_summary(bytes);

    // Monotonicity: Strict <= AllowTrailingBytes <= Lenient.
    if let Ok(n) = &strict_res {
        assert_eq!(*n, bytes.len());
        assert_eq!(
            trail_res.as_ref().expect("AllowTrailingBytes rejected what Strict accepted"),
            n
        );
        assert_eq!(
            lenient_res.as_ref().expect("Lenient rejected what Strict accepted"),
            n
        );
        assert_eq!(strict_col.xy.len(), lenient_col.xy.len());
        assert!(row_sum.is_ok(), "wkb_row_summary failed when Strict succeeded");
        assert!(full_sum.is_ok(), "wkb_summary failed when Strict succeeded");
    }
    if let Ok(n) = &trail_res {
        assert_eq!(
            lenient_res.as_ref().expect("Lenient rejected what AllowTrailingBytes accepted"),
            n
        );
    }

    // Check bbox consistency between walk_wkb and wkb_row_summary.
    if let (Ok(_), Ok(summary)) = (&strict_res, &row_sum) {
        if strict_col.xy.is_empty() {
            assert!(
                summary.bounds.is_none(),
                "summary reported bounds for empty geometry"
            );
        } else {
            let b = summary
                .bounds
                .expect("summary missed bounds for non-empty geometry");
            let mut xmin = f64::INFINITY;
            let mut ymin = f64::INFINITY;
            let mut xmax = f64::NEG_INFINITY;
            let mut ymax = f64::NEG_INFINITY;
            for &[x, y] in &strict_col.xy {
                xmin = xmin.min(x);
                ymin = ymin.min(y);
                xmax = xmax.max(x);
                ymax = ymax.max(y);
            }
            assert_eq!(
                [b.xmin, b.ymin, b.xmax, b.ymax],
                [xmin, ymin, xmax, ymax],
                "summary bbox != walked coords bbox"
            );
        }
    }

    // Differential check against `wkb 0.9.3` when both succeed.
    if let (Ok(consumed), Ok(ref_geom)) = (&strict_res, wkb::reader::read_wkb(bytes)) {
        assert_eq!(*consumed, bytes.len());
        if !ref_has_known_divergence(&ref_geom) {
            let mut ref_xy = Vec::new();
            let mut ref_non_finite = false;
            collect_ref_xy(&ref_geom, &mut ref_xy, &mut ref_non_finite);
            if !ref_non_finite {
                assert_eq!(
                    strict_col.xy.len(),
                    ref_xy.len(),
                    "vertex count mismatch vs wkb 0.9.3: ours={} ref={} bytes={bytes:02x?}",
                    strict_col.xy.len(),
                    ref_xy.len()
                );
                for (i, (a, b)) in strict_col.xy.iter().zip(&ref_xy).enumerate() {
                    assert_eq!(
                        [a[0].to_bits(), a[1].to_bits()],
                        [b[0].to_bits(), b[1].to_bits()],
                        "vertex {i} mismatch vs wkb 0.9.3"
                    );
                }
            }
        }
    }
}

fn header_mixes_ewkb_and_iso_band(buf: &[u8]) -> bool {
    let Some(&[order, b0, b1, b2, b3]) = buf.first_chunk::<5>() else {
        return true;
    };
    let code = match order {
        0 => u32::from_be_bytes([b0, b1, b2, b3]),
        1 => u32::from_le_bytes([b0, b1, b2, b3]),
        _ => return true,
    };
    (code & 0xe000_0000) != 0 && (code & 0x1fff_ffff) >= 1000
}

/// Skip the differential check against `wkb 0.9.3` on inputs where `wkb 0.9.3` is known to
/// misparse or panic:
/// 1. `WkbGeometryCode::get_type` computes `code / 1000` before stripping EWKB flags (`0xe000_0000`),
///    dropping any ISO dimensional band (`1000`/`2000`/`3000`) combined with EWKB Z/M/SRID flags,
///    whereas `parqour::wkb` unions ISO bands and EWKB flags.
/// 2. `MultiPoint::try_new` assumes every child `Point` omits an EWKB SRID (`0x2000_0000`) and
///    matches the parent's byte order, panicking in `MultiPoint::point_unchecked` otherwise.
/// 3. `MultiLineString::try_new` and `MultiPolygon::try_new` reuse the parent's byte order instead
///    of reading each child's byte-order tag.
fn ref_has_known_divergence(geom: &wkb::reader::Wkb<'_>) -> bool {
    let buf = geom.buf();
    if header_mixes_ewkb_and_iso_band(buf) {
        return true;
    }
    let Some(&parent_order) = buf.first() else {
        return true;
    };
    let parent_be = parent_order == 0;
    match geom.as_type() {
        GeometryType::MultiPoint(mp) => {
            for i in 0..mp.num_points() {
                let off = mp.point_offset(i as u64) as usize;
                let Some(&[order, b0, b1, b2, b3]) =
                    buf.get(off..).and_then(|s| s.first_chunk::<5>())
                else {
                    return true;
                };
                if order != parent_order {
                    return true;
                }
                let code = if parent_be {
                    u32::from_be_bytes([b0, b1, b2, b3])
                } else {
                    u32::from_le_bytes([b0, b1, b2, b3])
                };
                if code & 0x2000_0000 != 0 {
                    return true;
                }
            }
            false
        }
        GeometryType::MultiLineString(mls) => mls
            .line_strings()
            .any(|ls| ls.buf().first() != Some(&parent_order)),
        GeometryType::MultiPolygon(mpoly) => mpoly
            .polygons()
            .any(|poly| poly.buf().first() != Some(&parent_order)),
        GeometryType::GeometryCollection(gc) => {
            gc.geometries().any(|g| ref_has_known_divergence(g))
        }
        _ => false,
    }
}

#[derive(Arbitrary, Debug)]
enum GenGeom {
    Point(f64, f64),
    Polygon(Vec<Vec<(f64, f64)>>),
    MultiPolygon(Vec<Vec<Vec<(f64, f64)>>>),
    /// Arbitrary BE/LE ISO or EWKB with Z/M/ZM and optional SRID.
    Wire {
        big_endian: bool,
        ewkb: bool,
        has_z: bool,
        has_m: bool,
        srid: Option<u32>,
        kind: u8,
        coords: Vec<(f64, f64, f64, f64)>,
    },
}

#[derive(Arbitrary, Debug)]
struct EncInput {
    geom: GenGeom,
    corrupt: Option<(u16, u8)>,
    truncate: u8,
    trailing: u8,
}

fn finite_coord(x: f64, y: f64) -> [f64; 2] {
    [
        if x.is_finite() { x } else { 0.0 },
        if y.is_finite() { y } else { 0.0 },
    ]
}

fn write_u32(out: &mut Vec<u8>, v: u32, be: bool) {
    out.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
}

fn write_f64(out: &mut Vec<u8>, v: f64, be: bool) {
    out.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
}

fn build_wire(
    be: bool,
    ewkb: bool,
    has_z: bool,
    has_m: bool,
    srid: Option<u32>,
    kind_sel: u8,
    coords: &[(f64, f64, f64, f64)],
) -> Vec<u8> {
    let mut out = Vec::new();
    let kind = (kind_sel % 7) + 1;
    let mut code = u32::from(kind);
    if ewkb {
        if has_z {
            code |= 0x8000_0000;
        }
        if has_m {
            code |= 0x4000_0000;
        }
        if srid.is_some() {
            code |= 0x2000_0000;
        }
    } else {
        code += match (has_z, has_m) {
            (false, false) => 0,
            (true, false) => 1000,
            (false, true) => 2000,
            (true, true) => 3000,
        };
    }
    out.push(if be { 0 } else { 1 });
    write_u32(&mut out, code, be);
    if ewkb {
        if let Some(s) = srid {
            write_u32(&mut out, s, be);
        }
    }
    let write_c = |out: &mut Vec<u8>, (x, y, z, m): (f64, f64, f64, f64)| {
        write_f64(out, x, be);
        write_f64(out, y, be);
        if has_z {
            write_f64(out, z, be);
        }
        if has_m {
            write_f64(out, m, be);
        }
    };
    match kind {
        1 => {
            let c = coords.first().copied().unwrap_or((f64::NAN, f64::NAN, f64::NAN, f64::NAN));
            write_c(&mut out, c);
        }
        2 => {
            let n = coords.len().min(16);
            write_u32(&mut out, n as u32, be);
            for &c in &coords[..n] {
                write_c(&mut out, c);
            }
        }
        3 => {
            let n = coords.len().min(16);
            write_u32(&mut out, 1, be);
            write_u32(&mut out, n as u32, be);
            for &c in &coords[..n] {
                write_c(&mut out, c);
            }
        }
        4 => {
            let n = coords.len().min(8);
            write_u32(&mut out, n as u32, be);
            for &c in &coords[..n] {
                out.extend_from_slice(&build_wire(be, ewkb, has_z, has_m, None, 0, &[c]));
            }
        }
        5 => {
            let n = coords.len().min(4);
            write_u32(&mut out, n as u32, be);
            for i in 0..n {
                out.extend_from_slice(&build_wire(be, ewkb, has_z, has_m, None, 1, &coords[..=i]));
            }
        }
        6 => {
            let n = coords.len().min(2);
            write_u32(&mut out, n as u32, be);
            for i in 0..n {
                out.extend_from_slice(&build_wire(be, ewkb, has_z, has_m, None, 2, &coords[..=i]));
            }
        }
        _ => {
            // GeometryCollection with mixed Point + LineString
            write_u32(&mut out, 2, be);
            out.extend_from_slice(&build_wire(be, ewkb, has_z, has_m, None, 0, coords));
            out.extend_from_slice(&build_wire(be, ewkb, has_z, has_m, None, 1, coords));
        }
    }
    out
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };

    if mode & 1 == 0 {
        check_wkb_bytes(rest);
    } else {
        let mut u = Unstructured::new(rest);
        let Ok(input) = EncInput::arbitrary(&mut u) else {
            return;
        };
        let encoded = match &input.geom {
            GenGeom::Point(x, y) => {
                let [x, y] = finite_coord(*x, *y);
                let b = encode_wkb_point(x, y);
                let mut col = OurCollector::default();
                walk_wkb(&b, WkbValidation::Strict, &mut col).expect("point encode");
                wkb::reader::read_wkb(&b).expect("wkb 0.9.3 point");
                b
            }
            GenGeom::Polygon(rings) => {
                let r: Vec<Vec<[f64; 2]>> = rings
                    .iter()
                    .take(8)
                    .map(|ring| {
                        ring.iter()
                            .take(16)
                            .map(|&(x, y)| finite_coord(x, y))
                            .collect()
                    })
                    .collect();
                let b = encode_wkb_polygon(&r);
                let mut col = OurCollector::default();
                walk_wkb(&b, WkbValidation::Strict, &mut col).expect("polygon encode");
                wkb::reader::read_wkb(&b).expect("wkb 0.9.3 polygon");
                b
            }
            GenGeom::MultiPolygon(polys) => {
                let p: Vec<Vec<Vec<[f64; 2]>>> = polys
                    .iter()
                    .take(4)
                    .map(|rings| {
                        rings
                            .iter()
                            .take(4)
                            .map(|ring| {
                                ring.iter()
                                    .take(12)
                                    .map(|&(x, y)| finite_coord(x, y))
                                    .collect()
                            })
                            .collect()
                    })
                    .collect();
                let b = encode_wkb_multipolygon(&p);
                let mut col = OurCollector::default();
                walk_wkb(&b, WkbValidation::Strict, &mut col).expect("multipolygon encode");
                wkb::reader::read_wkb(&b).expect("wkb 0.9.3 multipolygon");
                b
            }
            GenGeom::Wire {
                big_endian,
                ewkb,
                has_z,
                has_m,
                srid,
                kind,
                coords,
            } => build_wire(*big_endian, *ewkb, *has_z, *has_m, *srid, *kind, coords),
        };

        check_wkb_bytes(&encoded);

        // Now mutate and check differential invariants.
        let mut mutated = encoded;
        if let Some((at, xor)) = input.corrupt {
            if !mutated.is_empty() && xor != 0 {
                let idx = usize::from(at) % mutated.len();
                mutated[idx] ^= xor;
            }
        }
        if input.truncate > 0 {
            let new_len = mutated.len().saturating_sub(usize::from(input.truncate));
            mutated.truncate(new_len);
        }
        if input.trailing > 0 {
            mutated.extend(std::iter::repeat_n(
                0x42,
                usize::from(input.trailing).min(16),
            ));
        }
        check_wkb_bytes(&mutated);
    }
});
