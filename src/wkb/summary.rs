use super::{
    WkbCoord, WkbCoordIter, WkbDecodeError, WkbDims, WkbKind, WkbVisitor, walk_wkb_inner,
};

/// Finite axis-aligned coordinate bounds.
pub type WkbBounds = crate::GeoBoundingBox;

/// Envelope and ISO type code of a single WKB geometry (stack-allocated, zero heap allocations).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WkbRowSummary {
    /// Absent when the geometry is empty.
    pub bounds: Option<WkbBounds>,
    /// Canonical ISO WKB type code (including dimensional band, e.g. `1`, `1003`).
    pub iso_type_code: i32,
}

impl WkbRowSummary {
    /// Whether the geometry contains zero finite coordinates.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.bounds.is_none()
    }
}

/// Envelope and sorted unique ISO type codes of top-level geometry values.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct WkbSummary {
    /// Absent when every geometry is empty.
    pub bounds: Option<WkbBounds>,
    /// ISO types of the summarized values, including empty geometries.
    pub geospatial_types: Vec<i32>,
}

impl From<WkbRowSummary> for WkbSummary {
    #[inline]
    fn from(row: WkbRowSummary) -> Self {
        Self {
            bounds: row.bounds,
            geospatial_types: vec![row.iso_type_code],
        }
    }
}

impl WkbSummary {
    /// Whether the summary contains zero finite coordinates.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bounds.is_none()
    }

    /// Merge a single-row summary without allocating a per-row type vector.
    #[inline]
    pub fn include_row(&mut self, row: WkbRowSummary) {
        if let Some(b) = row.bounds {
            self.include(b);
        }
        if let Err(pos) = self.geospatial_types.binary_search(&row.iso_type_code) {
            self.geospatial_types.insert(pos, row.iso_type_code);
        }
    }

    /// Summarize `wkb` in a single vertex pass and merge it into `self`, returning the row's
    /// stack-allocated summary.
    #[inline]
    pub fn observe_wkb(&mut self, wkb: &[u8]) -> Result<WkbRowSummary, WkbDecodeError> {
        let row = wkb_row_summary(wkb)?;
        self.include_row(row);
        Ok(row)
    }

    /// Combine envelopes and union the type lists.
    pub fn merge(&mut self, other: &Self) {
        if let Some(b) = other.bounds {
            self.include(b);
        }
        for code in &other.geospatial_types {
            if let Err(pos) = self.geospatial_types.binary_search(code) {
                self.geospatial_types.insert(pos, *code);
            }
        }
    }

    fn include(&mut self, other: WkbBounds) {
        merge_bounds(&mut self.bounds, other);
    }
}

#[inline]
fn merge_bounds(dst: &mut Option<WkbBounds>, other: WkbBounds) {
    let Some(b) = dst else {
        *dst = Some(other);
        return;
    };
    b.xmin = b.xmin.min(other.xmin);
    b.xmax = b.xmax.max(other.xmax);
    b.ymin = b.ymin.min(other.ymin);
    b.ymax = b.ymax.max(other.ymax);
    if let Some(v) = other.zmin {
        b.zmin = Some(b.zmin.map_or(v, |prev| prev.min(v)));
    }
    if let Some(v) = other.zmax {
        b.zmax = Some(b.zmax.map_or(v, |prev| prev.max(v)));
    }
    if let Some(v) = other.mmin {
        b.mmin = Some(b.mmin.map_or(v, |prev| prev.min(v)));
    }
    if let Some(v) = other.mmax {
        b.mmax = Some(b.mmax.map_or(v, |prev| prev.max(v)));
    }
}

// Validate finiteness and reduce tightly packed vertices in a single wire-order pass.
fn axis_bounds<const N: usize, const LITTLE: bool>(
    coords: &WkbCoordIter<'_>,
) -> Result<Option<WkbBounds>, WkbDecodeError> {
    let words = coords.bytes.as_chunks::<8>().0;
    let (vertices, _) = words.as_chunks::<N>();
    let Some((first, rest)) = vertices.split_first() else {
        return Ok(None);
    };
    let mut lo = first.map(|w| super::read_ordinate(w, LITTLE));
    let mut hi = lo;
    let mut all_finite = lo.iter().fold(true, |ok, v| ok & v.is_finite());
    // Reduce adjacent groups first to shorten the dependency on the
    // running extrema while checking finiteness in the same pass.
    let (groups, tail) = rest.as_chunks::<4>();
    for group in groups {
        for axis in 0..N {
            let [a, b, c, d] = group.map(|v| super::read_ordinate(v[axis], LITTLE));
            all_finite &= a.is_finite() & b.is_finite() & c.is_finite() & d.is_finite();
            lo[axis] = lo[axis].min(a.min(b).min(c.min(d)));
            hi[axis] = hi[axis].max(a.max(b).max(c.max(d)));
        }
    }
    for vertex in tail {
        for axis in 0..N {
            let value = super::read_ordinate(vertex[axis], LITTLE);
            all_finite &= value.is_finite();
            lo[axis] = lo[axis].min(value);
            hi[axis] = hi[axis].max(value);
        }
    }
    if !all_finite {
        return Err(super::non_finite());
    }
    let dims = coords.dims;
    Ok(Some(WkbBounds {
        xmin: lo[0],
        xmax: hi[0],
        ymin: lo[1],
        ymax: hi[1],
        zmin: dims.has_z().then(|| lo[2]),
        zmax: dims.has_z().then(|| hi[2]),
        mmin: dims.has_m().then(|| lo[N - 1]),
        mmax: dims.has_m().then(|| hi[N - 1]),
    }))
}

fn sequence_bounds<const LITTLE: bool>(
    coords: &WkbCoordIter<'_>,
) -> Result<Option<WkbBounds>, WkbDecodeError> {
    match coords.dims {
        WkbDims::Xy => axis_bounds::<2, LITTLE>(coords),
        WkbDims::Xyz | WkbDims::Xym => axis_bounds::<3, LITTLE>(coords),
        WkbDims::Xyzm => axis_bounds::<4, LITTLE>(coords),
    }
}

struct SummaryVisitor {
    // Zero is outside the supported ISO type codes.
    code: i32,
    bounds: Option<WkbBounds>,
}

impl WkbVisitor for SummaryVisitor {
    fn on_geometry_header(
        &mut self,
        _: WkbKind,
        _: WkbDims,
        code: u32,
    ) -> Result<(), WkbDecodeError> {
        if self.code == 0 {
            self.code = code as i32;
        }
        Ok(())
    }
    fn on_point_coord(&mut self, c: WkbCoord) -> Result<(), WkbDecodeError> {
        merge_bounds(
            &mut self.bounds,
            WkbBounds {
                xmin: c.x,
                xmax: c.x,
                ymin: c.y,
                ymax: c.y,
                zmin: c.z,
                zmax: c.z,
                mmin: c.m,
                mmax: c.m,
            },
        );
        Ok(())
    }
    fn on_ring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        let bounds = if coords.little {
            sequence_bounds::<true>(&coords)?
        } else {
            sequence_bounds::<false>(&coords)?
        };
        if let Some(bounds) = bounds {
            merge_bounds(&mut self.bounds, bounds);
        }
        Ok(())
    }
    fn on_linestring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        self.on_ring(coords)
    }
}

/// Summarize one complete geometry without heap allocation.
///
/// Validates finiteness and reduces bounds in a single vertex pass, rejecting trailing bytes
/// and invalid multi-geometry children.
pub fn wkb_row_summary(wkb: &[u8]) -> Result<WkbRowSummary, WkbDecodeError> {
    let mut visitor = SummaryVisitor {
        code: 0,
        bounds: None,
    };
    if walk_wkb_inner(wkb, true, false, &mut visitor)? != wkb.len() {
        return Err(WkbDecodeError::Malformed(
            "trailing bytes after WKB geometry".into(),
        ));
    }
    Ok(WkbRowSummary {
        bounds: visitor.bounds,
        iso_type_code: visitor.code,
    })
}

/// Summarize exactly one complete geometry. Rejects trailing bytes and invalid multi-geometry children.
///
/// Prefer [`wkb_row_summary`] or [`WkbSummary::observe_wkb`] in loops to avoid allocating a
/// per-row `Vec<i32>`.
pub fn wkb_summary(wkb: &[u8]) -> Result<WkbSummary, WkbDecodeError> {
    wkb_row_summary(wkb).map(WkbSummary::from)
}
