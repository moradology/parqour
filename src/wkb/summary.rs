use super::{WkbCoord, WkbCoordIter, WkbDecodeError, WkbDims, WkbKind, WkbVisitor, walk_wkb};

/// Finite axis-aligned coordinate bounds.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct WkbBounds {
    /// Minimum X ordinate.
    pub xmin: f64,
    /// Maximum X ordinate.
    pub xmax: f64,
    /// Minimum Y ordinate.
    pub ymin: f64,
    /// Maximum Y ordinate.
    pub ymax: f64,
    /// Minimum Z ordinate.
    pub zmin: Option<f64>,
    /// Maximum Z ordinate.
    pub zmax: Option<f64>,
    /// Minimum M ordinate.
    pub mmin: Option<f64>,
    /// Maximum M ordinate.
    pub mmax: Option<f64>,
}

/// Envelope and sorted unique ISO type codes of top-level geometry values.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct WkbSummary {
    /// Absent when every geometry is empty.
    pub bounds: Option<WkbBounds>,
    /// ISO types of the summarized values, including empty geometries.
    pub geospatial_types: Vec<i32>,
}

impl WkbSummary {
    /// Whether the summary contains zero finite coordinates.
    pub fn is_empty(&self) -> bool {
        self.bounds.is_none()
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
        let Some(b) = &mut self.bounds else {
            self.bounds = Some(other);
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
}

// Reduce tightly packed vertices in wire order. The walker has already
// checked every ordinate for finiteness before delivering this slice.
fn axis_bounds<const N: usize, const LITTLE: bool>(coords: &WkbCoordIter<'_>) -> Option<WkbBounds> {
    let words = coords.bytes.as_chunks::<8>().0;
    let (vertices, _) = words.as_chunks::<N>();
    let (first, rest) = vertices.split_first()?;
    let mut lo = first.map(|w| super::read_ordinate(w, LITTLE));
    let mut hi = lo;
    // Reduce adjacent groups first to shorten the dependency on the
    // running extrema while retaining wire order within each reduction.
    let (groups, tail) = rest.as_chunks::<4>();
    for group in groups {
        for axis in 0..N {
            let [a, b, c, d] = group.map(|v| super::read_ordinate(v[axis], LITTLE));
            lo[axis] = lo[axis].min(a.min(b).min(c.min(d)));
            hi[axis] = hi[axis].max(a.max(b).max(c.max(d)));
        }
    }
    for vertex in tail {
        for axis in 0..N {
            let value = super::read_ordinate(vertex[axis], LITTLE);
            lo[axis] = lo[axis].min(value);
            hi[axis] = hi[axis].max(value);
        }
    }
    let dims = coords.dims;
    Some(WkbBounds {
        xmin: lo[0],
        xmax: hi[0],
        ymin: lo[1],
        ymax: hi[1],
        zmin: dims.has_z().then(|| lo[2]),
        zmax: dims.has_z().then(|| hi[2]),
        mmin: dims.has_m().then(|| lo[N - 1]),
        mmax: dims.has_m().then(|| hi[N - 1]),
    })
}

fn sequence_bounds<const LITTLE: bool>(coords: &WkbCoordIter<'_>) -> Option<WkbBounds> {
    match coords.dims {
        WkbDims::Xy => axis_bounds::<2, LITTLE>(coords),
        WkbDims::Xyz | WkbDims::Xym => axis_bounds::<3, LITTLE>(coords),
        WkbDims::Xyzm => axis_bounds::<4, LITTLE>(coords),
    }
}

struct SummaryVisitor {
    // Zero is outside the supported ISO type codes.
    code: i32,
    summary: WkbSummary,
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
        self.summary.include(WkbBounds {
            xmin: c.x,
            xmax: c.x,
            ymin: c.y,
            ymax: c.y,
            zmin: c.z,
            zmax: c.z,
            mmin: c.m,
            mmax: c.m,
        });
        Ok(())
    }
    fn on_ring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        let bounds = if coords.little {
            sequence_bounds::<true>(&coords)
        } else {
            sequence_bounds::<false>(&coords)
        };
        if let Some(bounds) = bounds {
            self.summary.include(bounds);
        }
        Ok(())
    }
    fn on_linestring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        self.on_ring(coords)
    }
}

/// Summarize exactly one complete geometry. Rejects trailing bytes and invalid multi-geometry children.
pub fn wkb_summary(wkb: &[u8]) -> Result<WkbSummary, WkbDecodeError> {
    let mut visitor = SummaryVisitor {
        code: 0,
        summary: WkbSummary::default(),
    };
    if walk_wkb(wkb, true, &mut visitor)? != wkb.len() {
        return Err(WkbDecodeError::Malformed(
            "trailing bytes after WKB geometry".into(),
        ));
    }
    visitor.summary.geospatial_types = vec![visitor.code];
    Ok(visitor.summary)
}
