//! Pure-Rust, zero-`unsafe`, bounds-checked ISO WKB / EWKB streaming decoder.
//!
//! ```
//! use parqour::wkb::{WkbDecodeError, WkbValidation, WkbVisitor, walk_wkb, wkb_row_summary};
//!
//! let mut bytes = vec![1, 1, 0, 0, 0]; // little-endian POINT
//! bytes.extend(12.5_f64.to_le_bytes());
//! bytes.extend((-34.25_f64).to_le_bytes());
//! let summary = wkb_row_summary(&bytes)?;
//! assert_eq!(summary.iso_type_code, 1);
//! assert_eq!(summary.bounds.unwrap().to_xy_array(), [12.5, -34.25, 12.5, -34.25]);
//!
//! struct PointCounter(usize);
//! impl WkbVisitor for PointCounter {
//!     fn on_point(&mut self, _xy: [f64; 2]) -> Result<(), WkbDecodeError> {
//!         self.0 += 1;
//!         Ok(())
//!     }
//! }
//! let mut counter = PointCounter(0);
//! assert_eq!(walk_wkb(&bytes, WkbValidation::Strict, &mut counter)?, bytes.len());
//! assert_eq!(counter.0, 1);
//! # Ok::<(), WkbDecodeError>(())
//! ```

use std::fmt;

mod summary;

pub use summary::*;

/// Maximum nesting depth for recursive WKB collections (`Multi*` / `GeometryCollection`).
pub const MAX_WKB_DEPTH: u8 = 8;

/// Simple-feature ISO WKB geometry kinds (`1..=7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WkbKind {
    /// ISO Point geometry.
    Point = 1,
    /// ISO LineString geometry.
    LineString = 2,
    /// ISO Polygon geometry.
    Polygon = 3,
    /// ISO MultiPoint geometry.
    MultiPoint = 4,
    /// ISO MultiLineString geometry.
    MultiLineString = 5,
    /// ISO MultiPolygon geometry.
    MultiPolygon = 6,
    /// ISO GeometryCollection geometry.
    GeometryCollection = 7,
}

impl WkbKind {
    /// Canonical ISO code including the dimensional band.
    #[inline]
    pub const fn iso_type_code(self, dims: WkbDims) -> u32 {
        self as u32 + 1000 * dims as u32
    }

    fn from_code(code: u32) -> Option<Self> {
        match code {
            1 => Some(Self::Point),
            2 => Some(Self::LineString),
            3 => Some(Self::Polygon),
            4 => Some(Self::MultiPoint),
            5 => Some(Self::MultiLineString),
            6 => Some(Self::MultiPolygon),
            7 => Some(Self::GeometryCollection),
            _ => None,
        }
    }

    fn expected_child_code(self) -> Option<u32> {
        match self {
            Self::MultiPoint => Some(1),
            Self::MultiLineString => Some(2),
            Self::MultiPolygon => Some(3),
            _ => None,
        }
    }
}

/// Structured error returned when decoding an ISO WKB / EWKB geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum WkbDecodeError {
    /// Valid ISO WKB geometry type outside the supported simple-feature subset (`kind > 7`).
    UnsupportedType(String),
    /// Geometry contains a non-finite coordinate (`NaN` or `±Inf` outside `POINT EMPTY`).
    NonFinite(String),
    /// Genuinely empty, truncated, corrupted, over-nested, or trailing-garbage WKB payload.
    Malformed(String),
}

impl fmt::Display for WkbDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedType(msg) | Self::NonFinite(msg) | Self::Malformed(msg) => {
                f.write_str(msg)
            }
        }
    }
}

impl std::error::Error for WkbDecodeError {}

/// Coordinate layout in wire order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WkbDims {
    /// Two planar ordinates.
    Xy,
    /// XY plus elevation.
    Xyz,
    /// XY plus measure.
    Xym,
    /// XY plus elevation and measure.
    Xyzm,
}

impl WkbDims {
    fn has_z(self) -> bool {
        matches!(self, Self::Xyz | Self::Xyzm)
    }
    fn has_m(self) -> bool {
        matches!(self, Self::Xym | Self::Xyzm)
    }
    fn stride(self) -> usize {
        8 * (2 + usize::from(self.has_z()) + usize::from(self.has_m()))
    }
}

/// A coordinate with optional elevation and measure.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct WkbCoord {
    /// X ordinate.
    pub x: f64,
    /// Y ordinate.
    pub y: f64,
    /// Elevation.
    pub z: Option<f64>,
    /// Measure.
    pub m: Option<f64>,
}

impl WkbCoord {
    /// Construct a 2D XY coordinate.
    #[inline]
    pub const fn xy(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            z: None,
            m: None,
        }
    }

    /// Construct a 3D XYZ coordinate.
    #[inline]
    pub const fn xyz(x: f64, y: f64, z: f64) -> Self {
        Self {
            x,
            y,
            z: Some(z),
            m: None,
        }
    }

    /// Construct an XYM coordinate with measure.
    #[inline]
    pub const fn xym(x: f64, y: f64, m: f64) -> Self {
        Self {
            x,
            y,
            z: None,
            m: Some(m),
        }
    }

    /// Construct a 4D XYZM coordinate with elevation and measure.
    #[inline]
    pub const fn xyzm(x: f64, y: f64, z: f64, m: f64) -> Self {
        Self {
            x,
            y,
            z: Some(z),
            m: Some(m),
        }
    }

    #[inline]
    fn finite(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.z.is_none_or(f64::is_finite)
            && self.m.is_none_or(f64::is_finite)
    }
}

/// Borrowed iterator over validated vertices. Iteration yields XY pairs.
#[derive(Debug, Clone)]
pub struct WkbCoordIter<'a> {
    bytes: &'a [u8],
    dims: WkbDims,
    little: bool,
}

impl<'a> WkbCoordIter<'a> {
    /// Layout of each vertex.
    #[inline]
    pub fn dims(&self) -> WkbDims {
        self.dims
    }
    /// Whether ordinates are little endian.
    #[inline]
    pub fn is_little_endian(&self) -> bool {
        self.little
    }
    /// Unconsumed tightly packed coordinate bytes.
    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }
    #[inline]
    fn next_words(&mut self) -> Option<&'a [[u8; 8]]> {
        let (chunk, rest) = self.bytes.split_at_checked(self.dims.stride())?;
        self.bytes = rest;
        Some(chunk.as_chunks::<8>().0)
    }

    /// Advance by one vertex and return every ordinate.
    #[inline]
    pub fn next_coord(&mut self) -> Option<WkbCoord> {
        let words = self.next_words()?;
        let read = |i: usize| read_ordinate(words[i], self.little);
        Some(WkbCoord {
            x: read(0),
            y: read(1),
            z: self.dims.has_z().then(|| read(2)),
            m: self.dims.has_m().then(|| read(words.len() - 1)),
        })
    }

    fn validate(&self) -> Result<(), WkbDecodeError> {
        // Every ordinate has the same wire representation, including Z and M.
        // Reduce blocks so LLVM can check multiple words together and a
        // bad ordinate near the start of a long line still fails promptly.
        let finite = |little| {
            self.bytes.as_chunks::<8>().0.chunks(256).all(|block| {
                block.iter().fold(true, |ok, &word| {
                    ok & read_ordinate(word, little).is_finite()
                })
            })
        };
        let all_finite = if self.little {
            finite(true)
        } else {
            finite(false)
        };
        if all_finite {
            Ok(())
        } else {
            Err(non_finite())
        }
    }
}

#[inline]
fn read_ordinate(word: [u8; 8], little: bool) -> f64 {
    if little {
        f64::from_le_bytes(word)
    } else {
        f64::from_be_bytes(word)
    }
}

#[cold]
fn non_finite() -> WkbDecodeError {
    WkbDecodeError::NonFinite("non-finite WKB coordinate".into())
}

impl Iterator for WkbCoordIter<'_> {
    type Item = [f64; 2];
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let words = self.next_words()?;
        Some([
            read_ordinate(words[0], self.little),
            read_ordinate(words[1], self.little),
        ])
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.bytes.len() / self.dims.stride();
        (n, Some(n))
    }
}

impl ExactSizeIterator for WkbCoordIter<'_> {}

/// Streaming callback interface for [`walk_wkb`].
pub trait WkbVisitor {
    /// Called for every geometry, including children, before its body.
    fn on_geometry_header(
        &mut self,
        _kind: WkbKind,
        _dims: WkbDims,
        _iso_code: u32,
    ) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    /// Called for a point with all NaN ordinates.
    fn on_empty_point(&mut self, _dims: WkbDims) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    /// Receives every ordinate of a finite point. Defaults to the XY callback.
    fn on_point_coord(&mut self, coord: WkbCoord) -> Result<(), WkbDecodeError> {
        self.on_point([coord.x, coord.y])
    }
    /// Receives an explicit EWKB spatial reference identifier.
    fn on_srid(&mut self, _srid: u32) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    /// Receives the XY ordinates of a finite point.
    fn on_point(&mut self, _xy: [f64; 2]) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    /// Visits a line string.
    fn on_linestring(&mut self, _coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    /// Starts a polygon with the given ring count.
    fn begin_polygon(&mut self, _num_rings: usize) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    /// Visits a polygon ring in wire order.
    fn on_ring(&mut self, _coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    /// Finishes a polygon.
    fn end_polygon(&mut self) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    /// Starts a multi-geometry or geometry collection.
    fn begin_collection(
        &mut self,
        _kind: WkbKind,
        _num_children: usize,
    ) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    /// Finishes a multi-geometry or geometry collection.
    fn end_collection(&mut self, _kind: WkbKind) -> Result<(), WkbDecodeError> {
        Ok(())
    }
}

#[inline]
pub(crate) fn walk_wkb_inner(
    wkb: &[u8],
    enforce_child_kind: bool,
    validate_coords: bool,
    visitor: &mut impl WkbVisitor,
) -> Result<usize, WkbDecodeError> {
    if wkb.is_empty() {
        return Err(WkbDecodeError::Malformed(
            "empty WKB geometry buffer".into(),
        ));
    }
    // An unflagged XY point has a fixed header and body. Handle complete
    // points here without setting up the recursive collection cursor.
    if let Some((point, _)) = wkb.split_first_chunk::<21>() {
        let little = match point[..5] {
            [1, 1, 0, 0, 0] => Some(true),
            [0, 0, 0, 0, 1] => Some(false),
            _ => None,
        };
        if let Some(little) = little {
            visitor.on_geometry_header(WkbKind::Point, WkbDims::Xy, 1)?;
            let words = point[5..].as_chunks::<8>().0;
            let coord = WkbCoord {
                x: read_ordinate(words[0], little),
                y: read_ordinate(words[1], little),
                z: None,
                m: None,
            };
            visit_point(visitor, coord, WkbDims::Xy)?;
            return Ok(21);
        }
    }
    let mut cursor = WkbCursor {
        bytes: wkb,
        at: 0,
        enforce_child_kind,
        validate_coords,
    };
    cursor.walk_geometry(visitor, None, 0)?;
    Ok(cursor.at)
}

/// Validation strictness for [`walk_wkb`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WkbValidation {
    /// Enforce matching child geometry type tags and coordinate dimensions inside
    /// `MultiPoint` / `MultiLineString` / `MultiPolygon` AND reject trailing bytes after the
    /// geometry (matches [`wkb_summary`]).
    #[default]
    Strict,
    /// Enforce matching child geometry type tags and coordinate dimensions, but allow trailing
    /// bytes after the geometry (returning the exact number of bytes consumed).
    AllowTrailingBytes,
    /// Relax child geometry type tags and coordinate dimensions in `Multi*` collections and allow
    /// trailing bytes (returning the exact number of bytes consumed).
    Lenient,
}

/// Walk one ISO WKB / EWKB geometry from `wkb`, invoking `visitor` for each element.
///
/// Under [`WkbValidation::Strict`], children of `MultiPoint`, `MultiLineString`, and
/// `MultiPolygon` must carry the matching WKB type tag and coordinate dimensions, and trailing
/// bytes after the geometry are rejected with [`WkbDecodeError::Malformed`]. Returns the number of
/// bytes consumed.
#[inline]
pub fn walk_wkb(
    wkb: &[u8],
    validation: WkbValidation,
    visitor: &mut impl WkbVisitor,
) -> Result<usize, WkbDecodeError> {
    let enforce_child_kind = !matches!(validation, WkbValidation::Lenient);
    let consumed = walk_wkb_inner(wkb, enforce_child_kind, true, visitor)?;
    if matches!(validation, WkbValidation::Strict) && consumed != wkb.len() {
        return Err(WkbDecodeError::Malformed(
            "trailing bytes after WKB geometry".into(),
        ));
    }
    Ok(consumed)
}

#[inline]
fn visit_point(
    visitor: &mut impl WkbVisitor,
    coord: WkbCoord,
    dims: WkbDims,
) -> Result<(), WkbDecodeError> {
    if coord.finite() {
        visitor.on_point_coord(coord)
    } else if coord.x.is_nan()
        && coord.y.is_nan()
        && coord.z.is_none_or(f64::is_nan)
        && coord.m.is_none_or(f64::is_nan)
    {
        visitor.on_empty_point(dims)
    } else {
        Err(non_finite())
    }
}

struct WkbCursor<'a> {
    bytes: &'a [u8],
    at: usize,
    enforce_child_kind: bool,
    validate_coords: bool,
}

impl<'a> WkbCursor<'a> {
    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], WkbDecodeError> {
        let end = self
            .at
            .checked_add(n)
            .ok_or_else(|| WkbDecodeError::Malformed("WKB offset overflow".into()))?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| WkbDecodeError::Malformed("truncated WKB geometry payload".into()))?;
        self.at = end;
        Ok(slice)
    }

    #[inline]
    fn u32(&mut self, little: bool) -> Result<u32, WkbDecodeError> {
        let b: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| WkbDecodeError::Malformed("truncated WKB geometry payload".into()))?;
        Ok(if little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    fn take_coords(
        &mut self,
        count: usize,
        dims: WkbDims,
        little: bool,
        overflow_msg: &'static str,
        trunc_msg: &'static str,
    ) -> Result<WkbCoordIter<'a>, WkbDecodeError> {
        let need = count
            .checked_mul(dims.stride())
            .ok_or_else(|| WkbDecodeError::Malformed(overflow_msg.into()))?;
        if need > self.remaining() {
            return Err(WkbDecodeError::Malformed(trunc_msg.into()));
        }
        let bytes = self.take(need)?;
        Ok(WkbCoordIter {
            bytes,
            dims,
            little,
        })
    }

    fn walk_geometry(
        &mut self,
        visitor: &mut impl WkbVisitor,
        expected_child: Option<(u32, WkbDims)>,
        depth: u8,
    ) -> Result<(), WkbDecodeError> {
        if depth > MAX_WKB_DEPTH {
            return Err(WkbDecodeError::Malformed(
                "WKB geometry nesting depth exceeds limit".into(),
            ));
        }
        let little = match self.take(1)?[0] {
            0 => false,
            1 => true,
            order => {
                return Err(WkbDecodeError::Malformed(format!(
                    "invalid WKB byte order tag {order}"
                )));
            }
        };
        let code = self.u32(little)?;
        let (has_z, has_m, has_srid) = (
            code & 0x8000_0000 != 0,
            code & 0x4000_0000 != 0,
            code & 0x2000_0000 != 0,
        );
        let plain = code & 0x1fff_ffff;
        let band = plain / 1000;
        if band > 3 {
            return Err(WkbDecodeError::Malformed(format!(
                "invalid WKB type or flags {code:#x}"
            )));
        }
        let kind_code = plain % 1000;
        let dims = match (
            has_z || matches!(band, 1 | 3),
            has_m || matches!(band, 2 | 3),
        ) {
            (false, false) => WkbDims::Xy,
            (true, false) => WkbDims::Xyz,
            (false, true) => WkbDims::Xym,
            (true, true) => WkbDims::Xyzm,
        };
        if let Some((expected_kind, expected_dims)) = expected_child {
            if kind_code != expected_kind {
                return Err(WkbDecodeError::Malformed(format!(
                    "unexpected child WKB geometry type {kind_code}, expected {expected_kind}"
                )));
            }
            if dims != expected_dims {
                return Err(WkbDecodeError::Malformed(format!(
                    "unexpected child WKB coordinate dimensions {dims:?}, expected {expected_dims:?}"
                )));
            }
        }
        if has_srid {
            let srid = self.u32(little)?;
            visitor.on_srid(srid)?;
        }
        let kind = match WkbKind::from_code(kind_code) {
            Some(k) => k,
            None if kind_code == 0 => {
                return Err(WkbDecodeError::Malformed(
                    "invalid WKB geometry type 0".into(),
                ));
            }
            None => {
                return Err(WkbDecodeError::UnsupportedType(format!(
                    "unsupported WKB geometry type {kind_code}"
                )));
            }
        };
        visitor.on_geometry_header(kind, dims, kind.iso_type_code(dims))?;
        match kind {
            WkbKind::Point => {
                let mut iter = self.take_coords(
                    1,
                    dims,
                    little,
                    "WKB Point offset overflow",
                    "truncated WKB geometry payload",
                )?;
                let coord = iter.next_coord().ok_or_else(|| {
                    WkbDecodeError::Malformed("truncated WKB geometry payload".into())
                })?;
                visit_point(visitor, coord, dims)
            }
            WkbKind::LineString => {
                let n = self.u32(little)? as usize;
                let coords = self.take_coords(
                    n,
                    dims,
                    little,
                    "WKB LineString vertex count overflow",
                    "truncated WKB LineString: vertex count exceeds payload",
                )?;
                if self.validate_coords {
                    coords.validate()?;
                }
                visitor.on_linestring(coords)
            }
            WkbKind::Polygon => {
                let rings = self.u32(little)? as usize;
                let min_hdr = rings.checked_mul(4).ok_or_else(|| {
                    WkbDecodeError::Malformed("WKB Polygon ring count overflow".into())
                })?;
                if min_hdr > self.remaining() {
                    return Err(WkbDecodeError::Malformed(
                        "truncated WKB Polygon: ring count exceeds payload".into(),
                    ));
                }
                visitor.begin_polygon(rings)?;
                for _ in 0..rings {
                    let n = self.u32(little)? as usize;
                    let coords = self.take_coords(
                        n,
                        dims,
                        little,
                        "WKB Polygon ring vertex count overflow",
                        "truncated WKB Polygon ring: vertex count exceeds payload",
                    )?;
                    if self.validate_coords {
                        coords.validate()?;
                    }
                    visitor.on_ring(coords)?;
                }
                visitor.end_polygon()
            }
            WkbKind::MultiPoint
            | WkbKind::MultiLineString
            | WkbKind::MultiPolygon
            | WkbKind::GeometryCollection => {
                let n = self.u32(little)? as usize;
                if n > self.remaining() / 5 {
                    return Err(WkbDecodeError::Malformed(
                        "truncated WKB collection: child count exceeds payload".into(),
                    ));
                }
                let child_expected = self
                    .enforce_child_kind
                    .then(|| kind.expected_child_code().map(|code| (code, dims)))
                    .flatten();
                visitor.begin_collection(kind, n)?;
                for _ in 0..n {
                    self.walk_geometry(visitor, child_expected, depth + 1)?;
                }
                visitor.end_collection(kind)
            }
        }
    }
}

#[cfg(test)]
mod tests;
