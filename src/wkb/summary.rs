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

struct SummaryVisitor(WkbSummary);

impl WkbVisitor for SummaryVisitor {
    fn on_geometry_header(
        &mut self,
        _: WkbKind,
        _: WkbDims,
        code: u32,
    ) -> Result<(), WkbDecodeError> {
        if self.0.geospatial_types.is_empty() {
            self.0.geospatial_types.push(code as i32);
        }
        Ok(())
    }
    fn on_point_coord(&mut self, c: WkbCoord) -> Result<(), WkbDecodeError> {
        self.0.include(WkbBounds {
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
    fn on_ring(&mut self, mut coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        while let Some(c) = coords.next_coord() {
            self.on_point_coord(c)?;
        }
        Ok(())
    }
    fn on_linestring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        self.on_ring(coords)
    }
}

/// Summarize exactly one complete geometry. Rejects trailing bytes and invalid multi-geometry children.
pub fn wkb_summary(wkb: &[u8]) -> Result<WkbSummary, WkbDecodeError> {
    let mut visitor = SummaryVisitor(WkbSummary::default());
    if walk_wkb(wkb, true, &mut visitor)? != wkb.len() {
        return Err(WkbDecodeError::Malformed(
            "trailing bytes after WKB geometry".into(),
        ));
    }
    Ok(visitor.0)
}
