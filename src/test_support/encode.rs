#![allow(dead_code)]
use parqour::wkb::{MAX_WKB_DEPTH, WkbCoord, WkbDims, WkbKind};

/// Append an ISO little-endian WKB `Point` (`wkbType = 1`) into `out`.
pub fn encode_wkb_point_into(x: f64, y: f64, out: &mut Vec<u8>) {
    out.reserve(21);
    out.push(1u8);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&x.to_le_bytes());
    out.extend_from_slice(&y.to_le_bytes());
}

/// Encode an ISO little-endian WKB `Point` (`wkbType = 1`).
pub fn encode_wkb_point(x: f64, y: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(21);
    encode_wkb_point_into(x, y, &mut out);
    out
}

/// Append an ISO little-endian WKB `Polygon` (`wkbType = 3`) from `[exterior, hole1, ...]` into `out`.
///
/// Rings with at least 2 points are automatically closed if `first != last`.
pub fn encode_wkb_polygon_into<R: AsRef<[[f64; 2]]>>(rings: &[R], out: &mut Vec<u8>) {
    out.reserve(polygon_size(rings));
    write_polygon(out, rings);
}

/// Encode an ISO little-endian WKB `Polygon` (`wkbType = 3`) from `[exterior, hole1, ...]`.
/// Rings with at least 2 points are automatically closed if `first != last`.
pub fn encode_wkb_polygon<R: AsRef<[[f64; 2]]>>(rings: &[R]) -> Vec<u8> {
    let mut out = Vec::with_capacity(polygon_size(rings));
    write_polygon(&mut out, rings);
    out
}

fn polygon_size<R: AsRef<[[f64; 2]]>>(rings: &[R]) -> usize {
    9 + rings
        .iter()
        .map(|r| {
            let ring = r.as_ref();
            4 + 16 * (ring.len() + usize::from(needs_close(ring)))
        })
        .sum::<usize>()
}

fn needs_close<T: PartialEq>(ring: &[T]) -> bool {
    ring.len() >= 2 && ring.first() != ring.last()
}

fn write_polygon<R: AsRef<[[f64; 2]]>>(out: &mut Vec<u8>, rings: &[R]) {
    out.push(1u8);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(rings.len() as u32).to_le_bytes());
    for ring in rings {
        let ring = ring.as_ref();
        let needs_close = needs_close(ring);
        let n_pts = ring.len() + usize::from(needs_close);
        out.extend_from_slice(&(n_pts as u32).to_le_bytes());
        // Convert a block at a time so each append has one capacity check.
        // On little-endian machines these conversions are plain copies.
        let (blocks, tail) = ring.as_chunks::<16>();
        for block in blocks {
            let bytes = block.map(|point| point.map(f64::to_le_bytes));
            out.extend_from_slice(bytes.as_flattened().as_flattened());
        }
        for point in tail {
            out.extend_from_slice(point.map(f64::to_le_bytes).as_flattened());
        }
        if needs_close {
            let first = ring[0];
            out.extend_from_slice(&first[0].to_le_bytes());
            out.extend_from_slice(&first[1].to_le_bytes());
        }
    }
}

/// Append an ISO little-endian WKB `MultiPolygon` (`wkbType = 6`) into `out`.
pub fn encode_wkb_multipolygon_into<P, R>(polygons: &[P], out: &mut Vec<u8>)
where
    P: AsRef<[R]>,
    R: AsRef<[[f64; 2]]>,
{
    out.reserve(
        9 + polygons
            .iter()
            .map(|p| polygon_size(p.as_ref()))
            .sum::<usize>(),
    );
    out.push(1u8);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&(polygons.len() as u32).to_le_bytes());
    for poly in polygons {
        write_polygon(out, poly.as_ref());
    }
}

/// Encode an ISO little-endian WKB `MultiPolygon` (`wkbType = 6`).
pub fn encode_wkb_multipolygon<P, R>(polygons: &[P]) -> Vec<u8>
where
    P: AsRef<[R]>,
    R: AsRef<[[f64; 2]]>,
{
    let mut out = Vec::new();
    encode_wkb_multipolygon_into(polygons, &mut out);
    out
}

/// Append an axis-aligned bounding box as a CCW WKB `Polygon` into `out`.
///
/// Accepts either a typed [`parqour::Bbox2D`] or `[xmin, ymin, xmax, ymax]`.
pub fn encode_wkb_bbox_polygon_into(bbox: impl Into<parqour::Bbox2D>, out: &mut Vec<u8>) {
    let [xmin, ymin, xmax, ymax] = bbox.into().to_xy_array();
    let ring = [
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
        [xmin, ymin],
    ];
    encode_wkb_polygon_into(&[ring], out);
}

/// Encode an axis-aligned bounding box as a CCW WKB `Polygon`.
///
/// Accepts either a typed [`parqour::Bbox2D`] or `[xmin, ymin, xmax, ymax]`.
pub fn encode_wkb_bbox_polygon(bbox: impl Into<parqour::Bbox2D>) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + 4 + 5 * 16);
    encode_wkb_bbox_polygon_into(bbox, &mut out);
    out
}

/// Failure to represent a geometry in the requested layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum WkbEncodeError {
    /// A count or the total encoded byte length exceeds its representation.
    #[error("WKB count or size overflow")]
    Overflow,
    /// The coordinate's optional axes differ from the requested dimensions.
    #[error("WKB coordinate dimension mismatch")]
    DimensionMismatch,
    /// An ordinary coordinate contains NaN or infinity.
    #[error("non-finite WKB coordinate")]
    NonFinite,
    /// The geometry exceeds the decoder's nesting limit.
    #[error("WKB nesting depth exceeds limit")]
    Depth,
}

/// Input for the checked little-endian encoder. A missing point denotes POINT EMPTY.
#[derive(Debug, Clone, PartialEq)]
pub enum WkbGeometry {
    /// One finite point or POINT EMPTY.
    Point(Option<WkbCoord>),
    /// Ordered vertices.
    LineString(Vec<WkbCoord>),
    /// Exterior ring followed by holes.
    Polygon(Vec<Vec<WkbCoord>>),
    /// Point members, including empty points.
    MultiPoint(Vec<Option<WkbCoord>>),
    /// Line string members.
    MultiLineString(Vec<Vec<WkbCoord>>),
    /// Polygon members.
    MultiPolygon(Vec<Vec<Vec<WkbCoord>>>),
    /// Arbitrary geometry members.
    GeometryCollection(Vec<WkbGeometry>),
}

/// Append any simple feature with one coordinate layout throughout into `out`.
///
/// Rings with at least two vertices are closed automatically. An SRID selects EWKB flags
/// throughout and writes the SRID on the outer geometry only. On error, `out` is left unchanged.
pub fn encode_wkb_into(
    geometry: &WkbGeometry,
    dims: WkbDims,
    srid: Option<u32>,
    out: &mut Vec<u8>,
) -> Result<(), WkbEncodeError> {
    let mut encoder = Encoder {
        dims,
        ewkb: srid.is_some(),
        size: 0,
        output: None,
    };
    encoder.geometry(geometry, srid, 0)?;
    out.try_reserve(encoder.size)
        .map_err(|_| WkbEncodeError::Overflow)?;
    encoder.output = Some(out);
    encoder.geometry(geometry, srid, 0)
}

/// Encode any simple feature with one coordinate layout throughout. Rings with
/// at least two vertices are closed automatically. An SRID selects EWKB flags
/// throughout and writes the SRID on the outer geometry only.
pub fn encode_wkb(
    geometry: &WkbGeometry,
    dims: WkbDims,
    srid: Option<u32>,
) -> Result<Vec<u8>, WkbEncodeError> {
    let mut out = Vec::new();
    encode_wkb_into(geometry, dims, srid, &mut out)?;
    Ok(out)
}

// Share the layout between the sizing pass and the writing pass.
struct Encoder<'a> {
    dims: WkbDims,
    ewkb: bool,
    size: usize,
    output: Option<&'a mut Vec<u8>>,
}

impl Encoder<'_> {
    fn bytes(&mut self, b: &[u8]) -> Result<(), WkbEncodeError> {
        if let Some(out) = &mut self.output {
            out.extend_from_slice(b);
        } else {
            self.size = self
                .size
                .checked_add(b.len())
                .ok_or(WkbEncodeError::Overflow)?;
        }
        Ok(())
    }

    fn count(&mut self, n: usize) -> Result<(), WkbEncodeError> {
        self.bytes(
            &u32::try_from(n)
                .map_err(|_| WkbEncodeError::Overflow)?
                .to_le_bytes(),
        )
    }

    fn header(&mut self, kind: WkbKind, srid: Option<u32>) -> Result<(), WkbEncodeError> {
        let code = if self.ewkb {
            kind as u32
                | (u32::from(matches!(self.dims, WkbDims::Xyz | WkbDims::Xyzm)) << 31)
                | (u32::from(matches!(self.dims, WkbDims::Xym | WkbDims::Xyzm)) << 30)
                | (u32::from(srid.is_some()) << 29)
        } else {
            kind.iso_type_code(self.dims)
        };
        self.bytes(&[1])?;
        self.bytes(&code.to_le_bytes())?;
        if let Some(id) = srid {
            self.bytes(&id.to_le_bytes())?;
        }
        Ok(())
    }

    fn stride(&self) -> usize {
        match self.dims {
            WkbDims::Xy => 16,
            WkbDims::Xyz | WkbDims::Xym => 24,
            WkbDims::Xyzm => 32,
        }
    }

    fn coord(&mut self, c: WkbCoord) -> Result<(), WkbEncodeError> {
        if let Some(out) = &mut self.output {
            // The sizing pass validated every coordinate before allocation.
            out.extend_from_slice(&c.x.to_le_bytes());
            out.extend_from_slice(&c.y.to_le_bytes());
            if let Some(z) = c.z {
                out.extend_from_slice(&z.to_le_bytes());
            }
            if let Some(m) = c.m {
                out.extend_from_slice(&m.to_le_bytes());
            }
        } else {
            if matches!(self.dims, WkbDims::Xyz | WkbDims::Xyzm) != c.z.is_some()
                || matches!(self.dims, WkbDims::Xym | WkbDims::Xyzm) != c.m.is_some()
            {
                return Err(WkbEncodeError::DimensionMismatch);
            }
            if !c.x.is_finite()
                || !c.y.is_finite()
                || c.z.is_some_and(|v| !v.is_finite())
                || c.m.is_some_and(|v| !v.is_finite())
            {
                return Err(WkbEncodeError::NonFinite);
            }
            self.size = self
                .size
                .checked_add(self.stride())
                .ok_or(WkbEncodeError::Overflow)?;
        }
        Ok(())
    }
    fn point(&mut self, point: Option<WkbCoord>, srid: Option<u32>) -> Result<(), WkbEncodeError> {
        self.header(WkbKind::Point, srid)?;
        if let Some(c) = point {
            self.coord(c)
        } else {
            for _ in 0..self.stride() / 8 {
                self.bytes(&f64::NAN.to_le_bytes())?;
            }
            Ok(())
        }
    }
    fn vertices(&mut self, coords: &[WkbCoord], ring: bool) -> Result<(), WkbEncodeError> {
        let close = ring && needs_close(coords);
        self.count(coords.len() + usize::from(close))?;
        for &c in coords {
            self.coord(c)?;
        }
        if close {
            self.coord(coords[0])?;
        }
        Ok(())
    }
    fn line(&mut self, coords: &[WkbCoord], srid: Option<u32>) -> Result<(), WkbEncodeError> {
        self.header(WkbKind::LineString, srid)?;
        self.vertices(coords, false)
    }
    fn polygon(
        &mut self,
        rings: &[Vec<WkbCoord>],
        srid: Option<u32>,
    ) -> Result<(), WkbEncodeError> {
        self.header(WkbKind::Polygon, srid)?;
        self.count(rings.len())?;
        for ring in rings {
            self.vertices(ring, true)?;
        }
        Ok(())
    }
    fn collection(
        &mut self,
        kind: WkbKind,
        count: usize,
        srid: Option<u32>,
        depth: u8,
    ) -> Result<(), WkbEncodeError> {
        if count > 0 && depth >= MAX_WKB_DEPTH {
            return Err(WkbEncodeError::Depth);
        }
        self.header(kind, srid)?;
        self.count(count)
    }
    fn geometry(
        &mut self,
        g: &WkbGeometry,
        srid: Option<u32>,
        depth: u8,
    ) -> Result<(), WkbEncodeError> {
        match g {
            WkbGeometry::Point(p) => self.point(*p, srid)?,
            WkbGeometry::LineString(line) => self.line(line, srid)?,
            WkbGeometry::Polygon(poly) => self.polygon(poly, srid)?,
            WkbGeometry::MultiPoint(points) => {
                self.collection(WkbKind::MultiPoint, points.len(), srid, depth)?;
                for &p in points {
                    self.point(p, None)?;
                }
            }
            WkbGeometry::MultiLineString(lines) => {
                self.collection(WkbKind::MultiLineString, lines.len(), srid, depth)?;
                for l in lines {
                    self.line(l, None)?;
                }
            }
            WkbGeometry::MultiPolygon(polys) => {
                self.collection(WkbKind::MultiPolygon, polys.len(), srid, depth)?;
                for p in polys {
                    self.polygon(p, None)?;
                }
            }
            WkbGeometry::GeometryCollection(children) => {
                self.collection(WkbKind::GeometryCollection, children.len(), srid, depth)?;
                for c in children {
                    self.geometry(c, None, depth + 1)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn count_boundary_without_allocating_vertices() {
    let mut out = Vec::new();
    let mut encoder = Encoder {
        dims: WkbDims::Xy,
        ewkb: false,
        size: 0,
        output: Some(&mut out),
    };
    encoder.count(u32::MAX as usize).unwrap();
    assert_eq!(
        encoder.count(u32::MAX as usize + 1),
        Err(WkbEncodeError::Overflow)
    );
    assert_eq!(out, u32::MAX.to_le_bytes());
}
