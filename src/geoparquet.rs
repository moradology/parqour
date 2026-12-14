//! GeoParquet legacy and native metadata parser and row-group bbox pruning helpers.
//!
//! ```no_run
//! use parqour::geoparquet::GeoParquetSpatialIndex;
//! use parqour::{Bbox2D, ParquetFile};
//!
//! let bytes = std::fs::read("example.parquet").unwrap();
//! let file = ParquetFile::from_slice(&bytes)?;
//! let index = GeoParquetSpatialIndex::from_meta(file.metadata())?;
//! let query = Bbox2D::new(-123.0, 37.0, -122.0, 38.0);
//! for rg in 0..file.num_row_groups() {
//!     if !index.can_prune_row_group(rg, query) {
//!         println!("row group {rg} may intersect query");
//!     }
//! }
//! # Ok::<(), parqour::ParquetError>(())
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;

use crate::metadata::{Bbox2D, FileMetaData, LeafColumn, PhysicalType, RowGroupMetaData};
use crate::{EdgeInterpolationAlgorithm, LogicalType, ParquetError, Stage};

/// Leaf column indices of a GeoParquet 1.1 `covering.bbox` or conventional `bbox.{xmin,ymin,xmax,ymax}` struct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BboxCols {
    /// Leaf index of the `xmin` column.
    pub xmin: usize,
    /// Leaf index of the `ymin` column.
    pub ymin: usize,
    /// Leaf index of the `xmax` column.
    pub xmax: usize,
    /// Leaf index of the `ymax` column.
    pub ymax: usize,
}

impl BboxCols {
    /// Return all four leaf indices in `[xmin, ymin, xmax, ymax]` order.
    #[inline]
    pub const fn leaves(self) -> [usize; 4] {
        [self.xmin, self.ymin, self.xmax, self.ymax]
    }
}

/// Explicit spatial pruning evidence for a row group, file, or partition.
///
/// Distinguishes proven-empty units from units with unknown bounds so callers never
/// silently drop a nonempty unit with missing/partial statistics when aggregating bounds
/// or deciding whether a spatial query can prune a file, partition, or row group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpatialBoundEvidence {
    /// Unit is proven to contain no non-null geometries and can always be skipped spatially.
    Empty,
    /// Unit has a proven outer 2D bounding box `[xmin, ymin, xmax, ymax]` covering all rows.
    /// Geographic bounds can cross the antimeridian (west > east).
    KnownOuterBound([f64; 4]),
    /// Spatial extent cannot be proven (e.g., missing bbox columns/statistics, non-zero or
    /// unknown `null_count` on optional bbox columns, legacy `min`/`max` statistics,
    /// `ColumnOrder::Undefined`, or a nonempty child with `Unknown` bounds).
    /// Must NOT be pruned spatially.
    Unknown,
}

impl SpatialBoundEvidence {
    /// Return the proven outer `[xmin, ymin, xmax, ymax]` bound, if known.
    #[inline]
    pub fn known_outer_bound(self) -> Option<[f64; 4]> {
        match self {
            Self::KnownOuterBound(b) => Some(b),
            Self::Empty | Self::Unknown => None,
        }
    }

    /// Return the proven outer bound as a typed [`Bbox2D`], if known.
    #[inline]
    pub fn known_outer_bbox(self) -> Option<Bbox2D> {
        self.known_outer_bound().map(Bbox2D::from_xy_array)
    }

    /// Test disjointness in geographic longitude/latitude degrees. West may exceed east
    /// on either side of the comparison for an arc crossing the antimeridian.
    #[inline]
    pub fn can_prune_geographic(self, query: impl Into<Bbox2D>) -> bool {
        let query = query.into().to_xy_array();
        let Self::KnownOuterBound(bound) = self else {
            return self == Self::Empty;
        };
        if !valid_geographic(bound) || !valid_geographic(query) {
            return false;
        }
        let [_, south, _, north] = bound;
        let [_, qs, _, qn] = query;
        if north < qs || qn < south {
            return true;
        }
        // All longitudes meet at each pole.
        if (north == 90. && qn == 90.) || (south == -90. && qs == -90.) {
            return false;
        }
        longitude_intervals(bound).iter().all(|&(w, e)| {
            longitude_intervals(query).iter().all(|&(a, b)| {
                (e < a || b < w) && !(w == -180. && b == 180. || a == -180. && e == 180.)
            })
        })
    }

    /// Test planar disjointness in the column's coordinate units. Non-finite or
    /// inverted bounds and queries cannot exclude a nonempty unit.
    #[inline]
    pub fn can_prune_planar(self, query: impl Into<Bbox2D>) -> bool {
        let query = query.into().to_xy_array();
        let Self::KnownOuterBound(bound) = self else {
            return self == Self::Empty;
        };
        let valid = |b: [f64; 4]| b.iter().all(|v| v.is_finite()) && b[0] <= b[2] && b[1] <= b[3];
        valid(bound)
            && valid(query)
            && (bound[2] < query[0]
                || query[2] < bound[0]
                || bound[3] < query[1]
                || query[3] < bound[1])
    }

    /// Test disjointness on the Y axis only, declining X/longitude-based pruning when
    /// coordinate wrap semantics are unresolved.
    #[inline]
    fn can_prune_y_only(self, query: impl Into<Bbox2D>) -> bool {
        let query = query.into().to_xy_array();
        let Self::KnownOuterBound(bound) = self else {
            return self == Self::Empty;
        };
        let valid = |b: [f64; 4]| b.iter().all(|v| v.is_finite()) && b[0] <= b[2] && b[1] <= b[3];
        valid(bound) && valid(query) && (bound[3] < query[1] || query[3] < bound[1])
    }

    /// Combine geographic bounds using the complement of the largest uncovered
    /// longitude gap. Empty children are ignored and unknown bounds propagate.
    pub fn merge_geographic(self, other: Self) -> Self {
        let (Self::KnownOuterBound(a), Self::KnownOuterBound(b)) = (self, other) else {
            return self.merge_planar(other);
        };
        if !valid_geographic(a) || !valid_geographic(b) {
            return Self::Unknown;
        }
        let [a0, a1] = longitude_intervals(a);
        let [b0, b1] = longitude_intervals(b);
        let mut intervals = [a0, a1, b0, b1];
        intervals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let first = intervals[0].0;
        let mut end = intervals[0].1;
        let (mut west, mut east, mut gap) = (-180., 180., 0.);
        for &(start, stop) in &intervals[1..] {
            if start - end > gap {
                (west, east, gap) = (start, end, start - end);
            }
            end = end.max(stop);
        }
        if (180. - end) + (first + 180.) > gap {
            (west, east) = (first, end);
        }
        Self::KnownOuterBound([west, a[1].min(b[1]), east, a[3].max(b[3])])
    }

    /// Combine two planar spatial bound evidences across sibling row groups or partitions.
    ///
    /// - [`Self::Empty`] is the identity element.
    /// - [`Self::Unknown`] is absorbing (any nonempty unknown child makes the aggregate `Unknown`).
    /// - Two valid [`Self::KnownOuterBound`] values combine to their 2D union.
    #[inline]
    pub fn merge_planar(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, x) | (x, Self::Empty) => x,
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::KnownOuterBound(a), Self::KnownOuterBound(b)) => {
                if a.iter().all(|v| v.is_finite())
                    && b.iter().all(|v| v.is_finite())
                    && a[0] <= a[2]
                    && a[1] <= a[3]
                    && b[0] <= b[2]
                    && b[1] <= b[3]
                {
                    Self::KnownOuterBound([
                        a[0].min(b[0]),
                        a[1].min(b[1]),
                        a[2].max(b[2]),
                        a[3].max(b[3]),
                    ])
                } else {
                    Self::Unknown
                }
            }
        }
    }
}

/// Y-axis-only spatial pruning evidence used for [`CrsSemantics::Unresolved`] where
/// horizontal (X/longitude) wrap semantics cannot be assumed but vertical (Y/latitude)
/// intervals remain valid outer bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
enum YBoundEvidence {
    Empty,
    Known([f64; 2]),
    Unknown,
}

impl YBoundEvidence {
    #[inline]
    fn from_spatial(ev: SpatialBoundEvidence) -> Self {
        match ev {
            SpatialBoundEvidence::Empty => Self::Empty,
            SpatialBoundEvidence::KnownOuterBound([_, ymin, _, ymax])
                if ymin.is_finite() && ymax.is_finite() && ymin <= ymax =>
            {
                Self::Known([ymin, ymax])
            }
            SpatialBoundEvidence::KnownOuterBound(_) | SpatialBoundEvidence::Unknown => {
                Self::Unknown
            }
        }
    }

    #[inline]
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, x) | (x, Self::Empty) => x,
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::Known([y0, y1]), Self::Known([y2, y3]))
                if y0.is_finite()
                    && y1.is_finite()
                    && y2.is_finite()
                    && y3.is_finite()
                    && y0 <= y1
                    && y2 <= y3 =>
            {
                Self::Known([y0.min(y2), y1.max(y3)])
            }
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn can_prune(self, query: Bbox2D) -> bool {
        let query = query.to_xy_array();
        let Self::Known([ymin, ymax]) = self else {
            return self == Self::Empty;
        };
        let valid_query =
            query.iter().all(|v| v.is_finite()) && query[0] <= query[2] && query[1] <= query[3];
        ymin.is_finite()
            && ymax.is_finite()
            && ymin <= ymax
            && valid_query
            && (ymax < query[1] || query[3] < ymin)
    }
}

fn valid_geographic([w, s, e, n]: [f64; 4]) -> bool {
    (-180.0..=180.).contains(&w) && (-180.0..=180.).contains(&e) && s >= -90. && n <= 90. && s <= n
}

fn longitude_intervals([w, _, e, _]: [f64; 4]) -> [(f64, f64); 2] {
    if w > e {
        [(w, 180.), (-180., e)]
    } else {
        [(w, e); 2]
    }
}

/// Column paths inside `columns.<col>.covering.bbox`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BboxCovering {
    /// Schema path of the `xmin` leaf.
    pub xmin: Vec<String>,
    /// Schema path of the `ymin` leaf.
    pub ymin: Vec<String>,
    /// Schema path of the `xmax` leaf.
    pub xmax: Vec<String>,
    /// Schema path of the `ymax` leaf.
    pub ymax: Vec<String>,
    /// Schema path of the lower Z leaf when both Z paths are declared.
    pub zmin: Option<Vec<String>>,
    /// Schema path of the upper Z leaf when both Z paths are declared.
    pub zmax: Option<Vec<String>>,
}

/// GeoParquet 1.1 CRS state for a geometry column (`columns.<col>.crs`).
///
/// GeoParquet 1.1 distinguishes three states:
/// - [`GeoCrsState::DefaultCrs84`]: `"crs"` key is omitted — coordinates default to `OGC:CRS84` (WGS84 lon/lat).
/// - [`GeoCrsState::Unknown`]: `"crs": null` was explicitly written — coordinate reference system is unknown.
/// - [`GeoCrsState::Declared`]: `"crs"` is a declared PROJJSON object or CRS identifier string.
#[derive(Debug, Clone, PartialEq)]
pub enum GeoCrsState {
    /// `"crs"` field was omitted; GeoParquet 1.1 defines this as default `OGC:CRS84`.
    DefaultCrs84,
    /// `"crs": null` was explicitly written; GeoParquet 1.1 defines this as an unknown CRS.
    Unknown,
    /// `"crs"` was explicitly declared (PROJJSON object or string identifier).
    Declared(GeoCrs),
}

impl GeoCrsState {
    /// Return `true` when `"crs"` was omitted and defaults to `OGC:CRS84`.
    #[inline]
    pub fn is_default_crs84(&self) -> bool {
        matches!(self, Self::DefaultCrs84)
    }

    /// Return `true` when `"crs": null` explicitly declared an unknown CRS.
    #[inline]
    pub fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }

    /// Return the declared [`GeoCrs`], if any.
    #[inline]
    pub fn declared(&self) -> Option<&GeoCrs> {
        match self {
            Self::Declared(crs) => Some(crs),
            Self::DefaultCrs84 | Self::Unknown => None,
        }
    }

    /// Return `true` when coordinates are known to be geographic WGS84 lon/lat
    /// (omitted default `OGC:CRS84`, or explicitly declared `EPSG:4326` / `OGC:CRS84`).
    ///
    /// Returns `false` for [`GeoCrsState::Unknown`] and non-WGS84 declared CRSs.
    #[inline]
    pub fn is_wgs84(&self) -> bool {
        match self {
            Self::DefaultCrs84 => true,
            Self::Unknown => false,
            Self::Declared(crs) => crs.is_wgs84(),
        }
    }

    #[inline]
    fn pruning_semantics(&self) -> CrsSemantics {
        match self {
            Self::DefaultCrs84 => CrsSemantics::GeographicDegrees,
            Self::Unknown => CrsSemantics::Unresolved,
            Self::Declared(crs) => crs.pruning_semantics(0),
        }
    }
}

/// Coordinate semantics for spatial bound aggregation and pruning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CrsSemantics {
    /// Recognized geographic longitude/latitude coordinates in degrees.
    GeographicDegrees,
    /// Recognized planar / projected / engineering CRS where X does not wrap.
    Planar,
    /// Coordinate semantics are unknown or cannot be safely classified.
    Unresolved,
}

/// Parsed GeoParquet `columns.<col>.crs` value (PROJJSON object or string identifier).
#[derive(Debug, Clone, PartialEq)]
pub struct GeoCrs {
    authority: Option<String>,
    code: Option<i64>,
    code_str: Option<String>,
    name: Option<String>,
    crs_type: Option<String>,
    raw: Arc<Value>,
}

impl GeoCrs {
    /// Authority name (e.g. `EPSG`, `OGC`) from PROJJSON `id.authority` or the `AUTH:` prefix
    /// of a string CRS.
    #[inline]
    pub fn authority(&self) -> Option<&str> {
        self.authority.as_deref()
    }

    /// Numeric authority code, when the code parses as an integer.
    #[inline]
    pub fn code(&self) -> Option<i64> {
        self.code
    }

    /// Authority code as a string (e.g. `4326`, `CRS84`); for a string CRS without `:`, the
    /// whole string.
    #[inline]
    pub fn code_str(&self) -> Option<&str> {
        self.code_str.as_deref()
    }

    /// PROJJSON `name`, or the trimmed CRS string.
    #[inline]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// PROJJSON `type` (e.g. `GeographicCRS`, `ProjectedCRS`).
    #[inline]
    pub fn crs_type(&self) -> Option<&str> {
        self.crs_type.as_deref()
    }

    /// The original JSON value.
    #[inline]
    pub fn raw(&self) -> &Value {
        &self.raw
    }

    /// Parse a declared GeoParquet `crs` JSON value (non-null PROJJSON object or non-empty string).
    fn parse_declared(val: &Value) -> Result<Self, &'static str> {
        match val {
            Value::String(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return Err("empty CRS string");
                }
                let (authority, code, code_str) =
                    if let Some((auth, rest)) = trimmed.split_once(':') {
                        let c_num = rest.trim().parse::<i64>().ok();
                        (
                            Some(auth.trim().to_string()),
                            c_num,
                            Some(rest.trim().to_string()),
                        )
                    } else {
                        (None, None, Some(trimmed.to_string()))
                    };
                Ok(Self {
                    authority,
                    code,
                    code_str,
                    name: Some(trimmed.to_string()),
                    crs_type: None,
                    raw: Arc::new(val.clone()),
                })
            }
            Value::Object(map) => {
                if map.is_empty() {
                    return Err("empty PROJJSON object");
                }
                let id = val.get("id");
                let authority = id
                    .and_then(|i| i.get("authority"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let code = id.and_then(|i| {
                    i.get("code").and_then(Value::as_i64).or_else(|| {
                        i.get("code")
                            .and_then(Value::as_str)
                            .and_then(|s| s.parse().ok())
                    })
                });
                let code_str = id.and_then(|i| {
                    i.get("code")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or_else(|| i.get("code").and_then(Value::as_i64).map(|n| n.to_string()))
                });
                let name = val.get("name").and_then(Value::as_str).map(str::to_string);
                let crs_type = val.get("type").and_then(Value::as_str).map(str::to_string);

                Ok(Self {
                    authority,
                    code,
                    code_str,
                    name,
                    crs_type,
                    raw: Arc::new(val.clone()),
                })
            }
            Value::Null => Err("null is not a declared CRS"),
            _ => Err("expected PROJJSON object, CRS string, or null"),
        }
    }

    /// Parse a declared GeoParquet `crs` JSON value (a non-empty PROJJSON object or CRS string).
    ///
    /// Returns `None` for JSON `null` (an unknown CRS, [`GeoCrsState::Unknown`]) and for values
    /// that are not a valid CRS declaration.
    pub fn from_json(val: &Value) -> Option<Self> {
        Self::parse_declared(val).ok()
    }

    /// Return `true` when this CRS denotes geographic WGS84 lon/lat (`EPSG:4326` or `OGC:CRS84`).
    pub fn is_wgs84(&self) -> bool {
        if self
            .crs_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("ProjectedCRS"))
        {
            return false;
        }
        if let Some(auth) = self.authority.as_deref() {
            if auth.eq_ignore_ascii_case("EPSG") && self.code == Some(4326) {
                return true;
            }
            if auth.eq_ignore_ascii_case("OGC")
                && self.code_str.as_deref().is_some_and(|c| {
                    c.eq_ignore_ascii_case("CRS84") || c.eq_ignore_ascii_case("CRS84h")
                })
            {
                return true;
            }
            if self.code.is_some() || self.code_str.is_some() {
                return false;
            }
        }
        self.name.as_deref().is_some_and(|name| {
            matches!(
                name.trim().to_ascii_uppercase().as_str(),
                "WGS84" | "WGS 84" | "CRS84" | "CRS 84" | "WGS 84 (CRS84)"
            )
        })
    }

    fn pruning_semantics(&self, depth: u8) -> CrsSemantics {
        if depth >= 4 {
            return CrsSemantics::Unresolved;
        }
        if let Some(crs_type) = self.crs_type.as_deref() {
            if crs_type.eq_ignore_ascii_case("ProjectedCRS")
                || crs_type.eq_ignore_ascii_case("DerivedProjectedCRS")
                || crs_type.eq_ignore_ascii_case("EngineeringCRS")
            {
                return CrsSemantics::Planar;
            }
            if crs_type.eq_ignore_ascii_case("CompoundCRS") {
                return self
                    .raw
                    .get("components")
                    .and_then(Value::as_array)
                    .and_then(|c| c.first())
                    .and_then(GeoCrs::from_json)
                    .map_or(CrsSemantics::Unresolved, |c| c.pruning_semantics(depth + 1));
            }
            if crs_type.eq_ignore_ascii_case("BoundCRS") {
                return self
                    .raw
                    .get("source_crs")
                    .and_then(GeoCrs::from_json)
                    .map_or(CrsSemantics::Unresolved, |c| c.pruning_semantics(depth + 1));
            }
            if crs_type.eq_ignore_ascii_case("GeographicCRS") {
                if let Some(is_deg) = projjson_geographic_degrees(&self.raw) {
                    return if is_deg {
                        CrsSemantics::GeographicDegrees
                    } else {
                        CrsSemantics::Unresolved
                    };
                }
                return if self.is_recognized_geographic_degrees() {
                    CrsSemantics::GeographicDegrees
                } else {
                    CrsSemantics::Unresolved
                };
            }
            if crs_type.eq_ignore_ascii_case("GeodeticCRS") {
                if let Some(subtype) = self
                    .raw
                    .get("coordinate_system")
                    .and_then(|cs| cs.get("subtype"))
                    .and_then(Value::as_str)
                {
                    if subtype.eq_ignore_ascii_case("Cartesian") {
                        return CrsSemantics::Planar;
                    }
                    if subtype.eq_ignore_ascii_case("ellipsoidal") {
                        return if projjson_geographic_degrees(&self.raw) == Some(true) {
                            CrsSemantics::GeographicDegrees
                        } else {
                            CrsSemantics::Unresolved
                        };
                    }
                }
                return CrsSemantics::Unresolved;
            }
        }
        if let Value::String(raw) = &*self.raw {
            let trimmed = raw.trim_start();
            let prefix = trimmed.get(..8).unwrap_or(trimmed);
            if prefix
                .get(..8)
                .is_some_and(|p| p.eq_ignore_ascii_case("PROJCRS["))
                || prefix
                    .get(..7)
                    .is_some_and(|p| p.eq_ignore_ascii_case("PROJCS["))
                || prefix
                    .get(..7)
                    .is_some_and(|p| p.eq_ignore_ascii_case("ENGCRS["))
            {
                return CrsSemantics::Planar;
            }
        }
        if self.is_recognized_geographic_degrees() {
            return CrsSemantics::GeographicDegrees;
        }
        if self.is_recognized_projected() {
            return CrsSemantics::Planar;
        }
        CrsSemantics::Unresolved
    }

    fn is_recognized_geographic_degrees(&self) -> bool {
        if self.is_wgs84() {
            return true;
        }
        let Some(auth) = self.authority.as_deref() else {
            return false;
        };
        if auth.eq_ignore_ascii_case("OGC") {
            return self.code_str.as_deref().is_some_and(|c| {
                c.eq_ignore_ascii_case("CRS84")
                    || c.eq_ignore_ascii_case("CRS84h")
                    || c.eq_ignore_ascii_case("CRS83")
                    || c.eq_ignore_ascii_case("CRS27")
            });
        }
        if auth.eq_ignore_ascii_case("CRS") {
            return matches!(self.code, Some(84 | 83 | 27));
        }
        if auth.eq_ignore_ascii_case("EPSG") {
            return matches!(
                self.code,
                Some(
                    4152 // NAD83(HARN)
                        | 4167 // NZGD2000
                        | 4171 // RGF93
                        | 4230 // ED50
                        | 4258 // ETRS89
                        | 4267 // NAD27
                        | 4269 // NAD83
                        | 4277 // OSGB36
                        | 4283 // GDA94
                        | 4314 // DHDN
                        | 4326 // WGS 84
                        | 4490 // CGCS2000
                        | 4612 // JGD2000
                        | 4674 // SIRGAS 2000
                        | 4937 // ETRS89 3D
                        | 4959 // NAD83 3D
                        | 4979 // WGS 84 3D
                        | 6318 // NAD83(2011)
                        | 6319 // NAD83(2011) 3D
                        | 6668 // JGD2011
                        | 7843 // GDA2020 3D
                        | 7844 // GDA2020
                )
            );
        }
        false
    }

    fn is_recognized_projected(&self) -> bool {
        let Some(auth) = self.authority.as_deref() else {
            return false;
        };
        if auth.eq_ignore_ascii_case("EPSG") {
            return matches!(
                self.code,
                Some(
                    2154 // RGF93 / Lambert-93
                        | 3031 // Antarctic Polar Stereographic
                        | 3035 // ETRS89-extended / LAEA Europe
                        | 3395 // WGS 84 / World Mercator
                        | 3413 // WGS 84 / NSIDC Sea Ice Polar Stereographic North
                        | 3857 // WGS 84 / Pseudo-Mercator
                        | 4087 // WGS 84 / World Equidistant Cylindrical
                        | 5070 // NAD83 / Conus Albers
                        | 25828..=25838 // ETRS89 / UTM zones 28N-38N
                        | 26901..=26923 // NAD83 / UTM zones 1N-23N
                        | 27700 // OSGB36 / British National Grid
                        | 28992 // Amersfoort / RD New
                        | 32601..=32660 // WGS 84 / UTM zones 1N-60N
                        | 32701..=32760 // WGS 84 / UTM zones 1S-60S
                )
            );
        }
        false
    }
}

fn is_degree_unit(unit: &Value) -> bool {
    match unit {
        Value::String(s) => matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "degree" | "degrees" | "deg"
        ),
        Value::Object(map) => {
            if let Some(name) = map.get("name").and_then(Value::as_str)
                && matches!(
                    name.trim().to_ascii_lowercase().as_str(),
                    "degree" | "degrees" | "deg"
                )
            {
                return true;
            }
            if let Some(cf) = map.get("conversion_factor").and_then(Value::as_f64) {
                return (cf - std::f64::consts::PI / 180.0).abs() < 1e-12;
            }
            false
        }
        _ => false,
    }
}

fn projjson_geographic_degrees(raw: &Value) -> Option<bool> {
    let cs = raw.get("coordinate_system")?;
    if let Some(subtype) = cs.get("subtype").and_then(Value::as_str)
        && !subtype.eq_ignore_ascii_case("ellipsoidal")
    {
        return Some(false);
    }
    let axes = cs.get("axis").and_then(Value::as_array)?;
    if axes.len() < 2 {
        return Some(false);
    }
    Some(
        axes[..2]
            .iter()
            .all(|ax| ax.get("unit").is_some_and(is_degree_unit)),
    )
}

/// Geometry edge interpolation (`columns.<col>.edges`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Edges {
    /// Straight lines in the coordinate space (the default when `edges` is omitted).
    #[default]
    Planar,
    /// Shortest paths on the sphere.
    Spherical,
    /// Vincenty geodesic interpolation.
    Vincenty,
    /// Thomas geodesic interpolation.
    Thomas,
    /// Andoyer geodesic interpolation.
    Andoyer,
    /// Karney geodesic interpolation.
    Karney,
    /// Unrecognized native edge algorithm.
    Unknown(i32),
}

impl From<EdgeInterpolationAlgorithm> for Edges {
    fn from(value: EdgeInterpolationAlgorithm) -> Self {
        match value {
            EdgeInterpolationAlgorithm::Spherical => Self::Spherical,
            EdgeInterpolationAlgorithm::Vincenty => Self::Vincenty,
            EdgeInterpolationAlgorithm::Thomas => Self::Thomas,
            EdgeInterpolationAlgorithm::Andoyer => Self::Andoyer,
            EdgeInterpolationAlgorithm::Karney => Self::Karney,
            EdgeInterpolationAlgorithm::Unknown(v) => Self::Unknown(v),
        }
    }
}

/// Parsed per-column entry in GeoParquet `"geo"` `columns.<name>`.
#[derive(Debug, Clone)]
pub struct GeoColumnMeta {
    orientation: Option<String>,
    epoch: Option<f64>,
    z_range: Option<[f64; 2]>,
    encoding: String,
    geometry_types: Vec<String>,
    edges: Edges,
    crs_state: GeoCrsState,
    bbox: Option<[f64; 4]>,
    covering_bbox: Option<BboxCovering>,
}

impl GeoColumnMeta {
    /// Declared polygon ring orientation.
    #[inline]
    pub fn orientation(&self) -> Option<&str> {
        self.orientation.as_deref()
    }

    /// Coordinate epoch in decimal years.
    #[inline]
    pub fn epoch(&self) -> Option<f64> {
        self.epoch
    }

    /// Vertical extent from a six-coordinate metadata bbox.
    #[inline]
    pub fn z_range(&self) -> Option<[f64; 2]> {
        self.z_range
    }

    /// Geometry encoding (e.g. `WKB`).
    #[inline]
    pub fn encoding(&self) -> &str {
        &self.encoding
    }

    /// Declared geometry types (e.g. `Polygon`); empty means any.
    #[inline]
    pub fn geometry_types(&self) -> &[String] {
        &self.geometry_types
    }

    /// Edge interpolation.
    #[inline]
    pub fn edges(&self) -> Edges {
        self.edges
    }

    /// GeoParquet 1.1 CRS state (`DefaultCrs84`, `Unknown`, or `Declared`).
    #[inline]
    pub fn crs_state(&self) -> &GeoCrsState {
        &self.crs_state
    }

    /// Column-level `[xmin, ymin, xmax, ymax]` bounds, if declared.
    #[inline]
    pub fn bbox(&self) -> Option<[f64; 4]> {
        self.bbox
    }

    /// Column-level bounds as a typed [`Bbox2D`], if declared.
    #[inline]
    pub fn bbox2d(&self) -> Option<Bbox2D> {
        self.bbox.map(Bbox2D::from_xy_array)
    }

    /// GeoParquet 1.1 `covering.bbox` column paths, if declared.
    #[inline]
    pub fn covering_bbox(&self) -> Option<&BboxCovering> {
        self.covering_bbox.as_ref()
    }
}

/// Geometry column metadata resolved from legacy JSON and native annotations.
#[derive(Debug, Clone)]
pub struct GeoParquetMeta {
    version: Option<String>,
    primary_column: String,
    columns: HashMap<String, GeoColumnMeta>,
}

impl GeoParquetMeta {
    /// GeoParquet specification version string.
    #[inline]
    pub fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }

    /// Name of the primary geometry column (`"geometry"` when not declared).
    #[inline]
    pub fn primary_column(&self) -> &str {
        &self.primary_column
    }

    /// Per-geometry-column metadata keyed by column name.
    #[inline]
    pub fn columns(&self) -> &HashMap<String, GeoColumnMeta> {
        &self.columns
    }

    /// Metadata for geometry column `name`.
    #[inline]
    pub fn column(&self, name: &str) -> Option<&GeoColumnMeta> {
        self.columns.get(name)
    }

    /// Metadata for [`Self::primary_column`], if present in [`Self::columns`].
    #[inline]
    pub fn primary(&self) -> Option<&GeoColumnMeta> {
        self.columns.get(&self.primary_column)
    }
}

/// Parse a 2D (`[xmin, ymin, xmax, ymax]`) or 3D (`[xmin, ymin, zmin, xmax, ymax, zmax]`) JSON
/// bbox array into finite 2D `[xmin, ymin, xmax, ymax]` coordinates and optional `[zmin, zmax]`.
/// Rejects non-finite coordinates, inverted `ymin > ymax`, and inverted `zmin > zmax`
/// (`xmin > xmax` is permitted for antimeridian-crossing geographic bboxes).
fn parse_bbox_json(v: &Value) -> Option<([f64; 4], Option<[f64; 2]>)> {
    let coords = v.as_array()?;
    match coords.as_slice() {
        [xmin, ymin, xmax, ymax] => {
            let bbox = [
                xmin.as_f64()?,
                ymin.as_f64()?,
                xmax.as_f64()?,
                ymax.as_f64()?,
            ];
            (bbox.iter().all(|c| c.is_finite()) && bbox[1] <= bbox[3]).then_some((bbox, None))
        }
        [xmin, ymin, zmin, xmax, ymax, zmax] => {
            let bbox = [
                xmin.as_f64()?,
                ymin.as_f64()?,
                xmax.as_f64()?,
                ymax.as_f64()?,
            ];
            let z = [zmin.as_f64()?, zmax.as_f64()?];
            (bbox.iter().all(|c| c.is_finite())
                && z.iter().all(|c| c.is_finite())
                && bbox[1] <= bbox[3]
                && z[0] <= z[1])
                .then_some((bbox, Some(z)))
        }
        _ => None,
    }
}

/// Resolve native annotations and legacy GeoParquet metadata. Legacy metadata
/// selects the primary column and covering. Native annotations define edges and
/// CRS, with legacy PROJJSON preferred over a native authority identifier.
pub fn parse_geo_metadata(meta: &FileMetaData) -> Result<Option<GeoParquetMeta>, ParquetError> {
    let mut result = meta
        .key_value_bytes(b"geo")
        .map(|bytes| {
            let s = std::str::from_utf8(bytes).map_err(|e| {
                ParquetError::corrupt(
                    Stage::GeoMetadata,
                    format!("geo metadata is not valid UTF-8: {e}"),
                )
            })?;
            parse_legacy_geo(s)
        })
        .transpose()?;
    let native_only = result.is_none();
    let mut resolved_projjson: HashMap<&str, GeoCrs> = HashMap::new();
    for leaf in &meta.leaves {
        let [name] = leaf.path.as_slice() else {
            continue;
        };
        let (crs, edges) = match &leaf.logical_type {
            Some(LogicalType::Geometry { crs }) => (crs, Edges::Planar),
            Some(LogicalType::Geography { crs, algorithm }) => (
                crs,
                algorithm
                    .unwrap_or(EdgeInterpolationAlgorithm::Spherical)
                    .into(),
            ),
            _ => continue,
        };
        let geo = result.get_or_insert_with(|| GeoParquetMeta {
            version: Some("2.0.0".into()),
            primary_column: name.clone(),
            columns: HashMap::new(),
        });
        if native_only && name == "geometry" {
            geo.primary_column = name.clone();
        }
        let col = geo
            .columns
            .entry(name.clone())
            .or_insert_with(|| GeoColumnMeta {
                orientation: None,
                epoch: None,
                z_range: None,
                encoding: "WKB".into(),
                geometry_types: Vec::new(),
                edges,
                crs_state: GeoCrsState::DefaultCrs84,
                bbox: None,
                covering_bbox: None,
            });
        col.edges = edges;
        if let Some(raw) = crs {
            if raw.is_empty() {
                continue;
            }
            if let Some(key) = raw.strip_prefix("projjson:") {
                if key.is_empty() {
                    return Err(ParquetError::corrupt(
                        Stage::GeoMetadata,
                        format!("empty native PROJJSON metadata key for {name}"),
                    ));
                }
                if let Some(cached) = resolved_projjson.get(key) {
                    col.crs_state = GeoCrsState::Declared(cached.clone());
                    continue;
                }
                let bytes = meta.key_value_bytes(key.as_bytes()).ok_or_else(|| {
                    ParquetError::corrupt(
                        Stage::GeoMetadata,
                        format!("missing native PROJJSON metadata key {key:?} for {name}"),
                    )
                })?;
                let json = std::str::from_utf8(bytes).map_err(|e| {
                    ParquetError::corrupt(
                        Stage::GeoMetadata,
                        format!(
                            "native PROJJSON metadata key {key:?} for {name} is not valid UTF-8: {e}"
                        ),
                    )
                })?;
                let val: Value = serde_json::from_str(json).map_err(|e| {
                    ParquetError::corrupt(
                        Stage::GeoMetadata,
                        format!("invalid native PROJJSON metadata key {key:?} for {name}: {e}"),
                    )
                })?;
                if !val.is_object() {
                    return Err(ParquetError::corrupt(
                        Stage::GeoMetadata,
                        format!(
                            "native PROJJSON metadata key {key:?} for {name} must be a JSON object"
                        ),
                    ));
                }
                let parsed = GeoCrs::parse_declared(&val).map_err(|e| {
                    ParquetError::corrupt(
                        Stage::GeoMetadata,
                        format!("invalid native CRS for {name}: {e}"),
                    )
                })?;
                resolved_projjson.insert(key, parsed.clone());
                col.crs_state = GeoCrsState::Declared(parsed);
                continue;
            }
            let value = if raw.trim_start().starts_with('{') {
                serde_json::from_str(raw).map_err(|e| {
                    ParquetError::corrupt(
                        Stage::GeoMetadata,
                        format!("invalid native CRS for {name}: {e}"),
                    )
                })?
            } else if col
                .crs_state
                .declared()
                .is_some_and(|c| c.raw().is_object())
            {
                continue;
            } else {
                Value::String(raw.clone())
            };
            col.crs_state = GeoCrsState::Declared(GeoCrs::parse_declared(&value).map_err(|e| {
                ParquetError::corrupt(
                    Stage::GeoMetadata,
                    format!("invalid native CRS for {name}: {e}"),
                )
            })?);
        }
    }
    Ok(result)
}

fn parse_legacy_geo(geo_raw: &str) -> Result<GeoParquetMeta, ParquetError> {
    let val: Value = serde_json::from_str(geo_raw).map_err(|e| {
        ParquetError::corrupt(
            Stage::GeoMetadata,
            format!("invalid GeoParquet 'geo' metadata JSON: {e}"),
        )
    })?;
    let version = val
        .get("version")
        .and_then(Value::as_str)
        .map(str::to_string);
    let primary_column = val
        .get("primary_column")
        .and_then(Value::as_str)
        .unwrap_or("geometry")
        .to_string();

    let mut columns = HashMap::new();
    if let Some(cols_obj) = val.get("columns").and_then(Value::as_object) {
        for (col_name, col) in cols_obj {
            let encoding = col
                .get("encoding")
                .and_then(Value::as_str)
                .unwrap_or("WKB")
                .to_string();
            let geometry_types = col
                .get("geometry_types")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let crs_state = match col.get("crs") {
                None => GeoCrsState::DefaultCrs84,
                Some(Value::Null) => GeoCrsState::Unknown,
                Some(crs_val) => {
                    let parsed = GeoCrs::parse_declared(crs_val).map_err(|msg| {
                        ParquetError::corrupt(
                            Stage::GeoMetadata,
                            format!(
                                "invalid GeoParquet 'crs' metadata for column {col_name:?}: {msg}"
                            ),
                        )
                    })?;
                    GeoCrsState::Declared(parsed)
                }
            };
            let (bbox, z_range) = match col.get("bbox").and_then(parse_bbox_json) {
                Some((xy, z)) => (Some(xy), z),
                None => (None, None),
            };
            let edges = match col.get("edges") {
                None => Edges::Planar,
                Some(Value::String(s)) if s == "planar" => Edges::Planar,
                Some(Value::String(s)) if s == "spherical" => Edges::Spherical,
                Some(other) => {
                    return Err(ParquetError::corrupt(
                        Stage::GeoMetadata,
                        format!(
                            "invalid GeoParquet 'edges' metadata for column {col_name:?}: expected \"planar\" or \"spherical\", got {other}"
                        ),
                    ));
                }
            };
            let covering_bbox = col
                .get("covering")
                .and_then(|c| c.get("bbox"))
                .and_then(Value::as_object)
                .and_then(|bb| {
                    let get_path = |k: &str| -> Option<Vec<String>> {
                        let arr = bb.get(k)?.as_array()?;
                        let parts: Vec<String> = arr
                            .iter()
                            .map(|v| v.as_str().map(str::to_string))
                            .collect::<Option<_>>()?;
                        (!parts.is_empty()).then_some(parts)
                    };
                    let (zmin, zmax) = get_path("zmin").zip(get_path("zmax")).unzip();
                    Some(BboxCovering {
                        zmin,
                        zmax,
                        xmin: get_path("xmin")?,
                        ymin: get_path("ymin")?,
                        xmax: get_path("xmax")?,
                        ymax: get_path("ymax")?,
                    })
                });
            columns.insert(
                col_name.clone(),
                GeoColumnMeta {
                    orientation: col
                        .get("orientation")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    epoch: col.get("epoch").and_then(Value::as_f64),
                    z_range,
                    encoding,
                    geometry_types,
                    edges,
                    crs_state,
                    bbox,
                    covering_bbox,
                },
            );
        }
    }

    Ok(GeoParquetMeta {
        version,
        primary_column,
        columns,
    })
}

/// Check that a nonempty geometry map declares its primary column, and that
/// each declared geometry is a non-repeated root leaf (BYTE_ARRAY for WKB).
/// This opt-in check validates flat geometry schemas.
pub fn validate_geo_schema(meta: &FileMetaData, geo: &GeoParquetMeta) -> Result<(), ParquetError> {
    if !geo.columns.is_empty() && geo.primary().is_none() {
        return Err(ParquetError::corrupt(
            Stage::GeoMetadata,
            format!("undeclared primary geometry column {}", geo.primary_column),
        ));
    }
    for (name, col) in &geo.columns {
        let Some(leaf) = meta.leaf_by_path(&[name]).filter(|l| l.max_rep_level == 0) else {
            return Err(ParquetError::corrupt(
                Stage::GeoMetadata,
                format!("expected non-repeated root geometry leaf {name}"),
            ));
        };
        if col.encoding.eq_ignore_ascii_case("WKB") && leaf.physical_type != PhysicalType::ByteArray
        {
            return Err(ParquetError::corrupt(
                Stage::GeoMetadata,
                format!("WKB geometry {name} requires BYTE_ARRAY"),
            ));
        }
    }
    Ok(())
}

fn bbox_leaf_index(leaf: &LeafColumn) -> Option<usize> {
    (leaf.max_rep_level == 0
        && matches!(
            leaf.physical_type,
            PhysicalType::Double | PhysicalType::Float
        ))
    .then_some(leaf.leaf_index)
}

/// Resolve the four non-repeated numeric leaves of the supplied explicit covering.
/// An absent or unresolved covering supplies no pruning evidence.
pub fn find_bbox_cols(meta: &FileMetaData, covering: Option<&BboxCovering>) -> Option<BboxCols> {
    let cov = covering?;
    let find = |path: &[String]| {
        meta.leaves
            .iter()
            .find(|leaf| leaf.path == path)
            .and_then(bbox_leaf_index)
    };
    Some(BboxCols {
        xmin: find(&cov.xmin)?,
        ymin: find(&cov.ymin)?,
        xmax: find(&cov.xmax)?,
        ymax: find(&cov.ymax)?,
    })
}

/// Discover unclaimed conventional bbox leaves by name. Only use this on schemas
/// where the caller knows these columns describe the indexed geometries.
pub fn find_bbox_cols_heuristic(meta: &FileMetaData) -> Option<BboxCols> {
    heuristic_bbox(meta, parse_geo_metadata(meta).ok()?.as_ref())
}

fn heuristic_bbox(meta: &FileMetaData, geo: Option<&GeoParquetMeta>) -> Option<BboxCols> {
    let fallback_leaf = |path: &[&str]| {
        let leaf = meta.leaf_by_path(path)?;
        let claimed = geo
            .iter()
            .flat_map(|g| g.columns.values())
            .filter_map(|c| c.covering_bbox.as_ref())
            .any(|c| {
                [&c.xmin, &c.ymin, &c.xmax, &c.ymax].contains(&&leaf.path)
                    || c.zmin.as_ref() == Some(&leaf.path)
                    || c.zmax.as_ref() == Some(&leaf.path)
            });
        if claimed { None } else { bbox_leaf_index(leaf) }
    };
    for prefix in [Some("bbox"), Some("bounds"), None] {
        let find = |name| match prefix {
            Some(group) => fallback_leaf(&[group, name]),
            None => fallback_leaf(&[name]),
        };
        if let [Some(x0), Some(y0), Some(x1), Some(y1)] = ["xmin", "ymin", "xmax", "ymax"].map(find)
        {
            return Some(BboxCols {
                xmin: x0,
                ymin: y0,
                xmax: x1,
                ymax: y1,
            });
        }
    }
    None
}

// ISO WKB Point and MultiPoint (XY, Z, M, ZM) have no edges that can
// extend beyond the coordinate bounds. An empty type list proves nothing.
fn only_point_types(types: &[i32]) -> bool {
    !types.is_empty()
        && types
            .iter()
            .all(|code| matches!(code, 1 | 4 | 1001 | 1004 | 2001 | 2004 | 3001 | 3004))
}

/// Spatial evidence from the selected geometry chunk's native statistics.
///
/// Requires `cm.num_values() == rg.num_rows()` on non-empty row groups before trusting either
/// native `geospatial_statistics` bounds or an all-null (`Empty`) claim.
pub fn extract_rg_geospatial_evidence(
    rg: &RowGroupMetaData,
    geom_leaf_idx: usize,
) -> SpatialBoundEvidence {
    if rg.num_rows == 0 {
        return SpatialBoundEvidence::Empty;
    }
    let Some(cm) = rg.column(geom_leaf_idx) else {
        return SpatialBoundEvidence::Unknown;
    };
    if cm.num_values() != rg.num_rows() {
        return SpatialBoundEvidence::Unknown;
    }
    if let Some(b) = cm.geospatial_statistics().and_then(|s| s.bbox) {
        let coords = b.to_xy_array();
        if coords.iter().all(|x| x.is_finite()) && b.ymin <= b.ymax {
            return SpatialBoundEvidence::KnownOuterBound(coords);
        }
    } else if cm.statistics().and_then(|s| s.null_count()) == Some(cm.num_values()) {
        return SpatialBoundEvidence::Empty;
    }
    SpatialBoundEvidence::Unknown
}

/// Per-row-group [`SpatialBoundEvidence`] from `bbox` column-chunk statistics.
///
/// Promotes to [`SpatialBoundEvidence::KnownOuterBound`] only when every bbox column is
/// non-repeated, has `num_values == rg.num_rows()`, has exact (non-legacy) bounds under
/// `ColumnOrder::TypeDefinedOrder`, proven zero nulls (or a required column), proven zero NaNs,
/// and non-inverted extrema. Empty row groups are [`SpatialBoundEvidence::Empty`]; anything else
/// is [`SpatialBoundEvidence::Unknown`].
pub fn extract_rg_bbox_evidence(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    meta: &FileMetaData,
) -> SpatialBoundEvidence {
    covering_evidence(rg, bbox_cols, meta, CrsSemantics::Unresolved, None, false).0
}

fn covering_evidence(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    meta: &FileMetaData,
    crs: CrsSemantics,
    file_longitudes: Option<[f64; 4]>,
    connected: bool,
) -> (SpatialBoundEvidence, YBoundEvidence) {
    if rg.num_rows == 0 {
        return (SpatialBoundEvidence::Empty, YBoundEvidence::Empty);
    }
    let Some(bb) = bbox_cols else {
        return (SpatialBoundEvidence::Unknown, YBoundEvidence::Unknown);
    };
    let stat_for = |li: usize| -> Option<(f64, f64)> {
        let cm = rg.column(li)?;
        let leaf = meta.leaves.get(li)?;
        if leaf.is_repeated() || !leaf.has_valid_cardinality(cm.num_values(), rg.num_rows()) {
            return None;
        }
        let st = cm.statistics()?;
        // If any row in this non-empty row group may have a null bbox value, that row
        // could still carry a valid geometry requiring WKB inspection, so we cannot prune
        // the row group from non-null bbox statistics alone.
        let proven_no_nulls = match st.null_count() {
            Some(n) => n == 0,
            None => leaf.max_def_level == 0,
        };
        // Parquet excludes NaN from float min/max. Per PARQUET-2249 an absent nan_count means
        // NaNs may be present, and a row with a NaN bbox component falls back to WKB
        // inspection at query time.
        let proven_no_nans = !matches!(
            leaf.physical_type,
            PhysicalType::Float | PhysicalType::Double
        ) || st.nan_count() == Some(0);
        if !proven_no_nulls || !proven_no_nans {
            return None;
        }
        st.min_max_f64(leaf, meta.column_order(li))
    };
    let (Some((xmin, max_west)), Some((ymin, _)), Some((min_east, xmax)), Some((_, ymax))) = (
        stat_for(bb.xmin),
        stat_for(bb.ymin),
        stat_for(bb.xmax),
        stat_for(bb.ymax),
    ) else {
        return (SpatialBoundEvidence::Unknown, YBoundEvidence::Unknown);
    };
    if ymin > ymax {
        return (SpatialBoundEvidence::Unknown, YBoundEvidence::Unknown);
    }
    let y_evidence = YBoundEvidence::Known([ymin, ymax]);
    if max_west > min_east {
        match crs {
            CrsSemantics::Planar if xmin <= xmax => {}
            CrsSemantics::GeographicDegrees => {
                if !valid_geographic([xmin, ymin, max_west, ymax])
                    || !valid_geographic([min_east, ymin, xmax, ymax])
                {
                    return (SpatialBoundEvidence::Unknown, YBoundEvidence::Unknown);
                }
                // Every west endpoint exceeds every east endpoint. The union
                // stays within the two dateline intervals cut at xmin and xmax.
                if xmin > xmax {
                    return (
                        SpatialBoundEvidence::KnownOuterBound([xmin, ymin, xmax, ymax]),
                        y_evidence,
                    );
                }
                let [west, _, east, _] = file_longitudes.unwrap_or([-180., ymin, 180., ymax]);
                // A connected feature cannot cross the dateline inside a file
                // extent that excludes it. Compare both endpoints numerically
                // so -180 and +180 remain distinct here.
                if !(connected
                    && (west > -180. || east < 180.)
                    && west <= xmin.min(min_east)
                    && max_west.max(xmax) <= east)
                {
                    return (
                        SpatialBoundEvidence::KnownOuterBound([west, ymin, east, ymax]),
                        y_evidence,
                    );
                }
            }
            CrsSemantics::Unresolved => {
                // X intervals may wrap across an antimeridian under an unresolved CRS,
                // so keep the 2D outer bound Unknown while retaining the proven Y interval
                // for conservative Y-only pruning.
                return (SpatialBoundEvidence::Unknown, y_evidence);
            }
            _ => return (SpatialBoundEvidence::Unknown, YBoundEvidence::Unknown),
        }
    }
    (
        SpatialBoundEvidence::KnownOuterBound([xmin, ymin, xmax, ymax]),
        y_evidence,
    )
}

/// Aggregate file-wide or partition-wide planar [`SpatialBoundEvidence`] across child units.
///
/// Empty children are ignored; any nonempty child with [`SpatialBoundEvidence::Unknown`] makes
/// the aggregate [`SpatialBoundEvidence::Unknown`].
pub fn aggregate_spatial_bounds(evidence: &[SpatialBoundEvidence]) -> SpatialBoundEvidence {
    evidence.iter().copied().fold(
        SpatialBoundEvidence::Empty,
        SpatialBoundEvidence::merge_planar,
    )
}

/// Resolved GeoParquet spatial metadata, bbox column layout, per-row-group spatial bounds,
/// and file-level bounds extracted from a Parquet [`FileMetaData`].
#[derive(Debug, Clone)]
pub struct GeoParquetSpatialIndex {
    column_name: String,
    crs_semantics: CrsSemantics,
    geo_meta: Option<GeoParquetMeta>,
    bbox_cols: Option<BboxCols>,
    rg_bounds: Vec<SpatialBoundEvidence>,
    rg_y_bounds: Vec<YBoundEvidence>,
    file_bounds: SpatialBoundEvidence,
    file_y_bounds: YBoundEvidence,
}

impl GeoParquetSpatialIndex {
    /// Parse `geo` metadata and resolve bbox columns, per-row-group bounds, and file bounds
    /// from `meta`.
    pub fn from_meta(meta: &FileMetaData) -> Result<Self, ParquetError> {
        Self::build(meta, None, false)
    }

    /// Index the specified declared geometry using only its own spatial metadata.
    pub fn for_column(meta: &FileMetaData, column_name: &str) -> Result<Self, ParquetError> {
        Self::build(meta, Some(column_name), false)
    }

    /// Index the primary geometry, allowing unclaimed conventional bbox leaves
    /// when its covering cannot be resolved. The caller must establish ownership.
    pub fn from_meta_with_heuristic_bbox(meta: &FileMetaData) -> Result<Self, ParquetError> {
        Self::build(meta, None, true)
    }

    fn build(
        meta: &FileMetaData,
        requested: Option<&str>,
        heuristic: bool,
    ) -> Result<Self, ParquetError> {
        let geo_meta = parse_geo_metadata(meta)?;
        let column_name = requested
            .unwrap_or_else(|| {
                geo_meta
                    .as_ref()
                    .map_or("geometry", GeoParquetMeta::primary_column)
            })
            .to_owned();
        let column = geo_meta.as_ref().and_then(|g| g.column(&column_name));
        if requested.is_some() && column.is_none() {
            return Err(ParquetError::UnknownColumn {
                path: vec![column_name],
            });
        }
        let bbox_cols = find_bbox_cols(meta, column.and_then(GeoColumnMeta::covering_bbox))
            .or_else(|| {
                if heuristic {
                    heuristic_bbox(meta, geo_meta.as_ref())
                } else {
                    None
                }
            });
        let geometry_leaf = column.and_then(|_| meta.leaf_by_path(&[&column_name]));
        let crs_semantics = column
            .map(|c| c.crs_state.pruning_semantics())
            .unwrap_or(CrsSemantics::Unresolved);
        let planar_edges = column.is_none_or(|c| c.edges() == Edges::Planar);
        // Under non-planar edges the file bbox is a coordinate range, not the
        // geodesic envelope (e.g. LINESTRING(-60 50, 60 50) reaches ~67N), so
        // it must not be used as an outer bound for pruning.
        let file_bbox = column
            .and_then(GeoColumnMeta::bbox)
            .filter(|_| planar_edges);
        // A connected geometry spanning the dateline reaches that meridian.
        // A disconnected geometry (e.g. points at +179 and -179) can have
        // a wrapping envelope even when the file excludes the meridian.
        let file_longitudes = file_bbox.filter(|&b| valid_geographic(b) && b[0] <= b[2]);
        let connected = column.is_some_and(|c| {
            !c.geometry_types.is_empty()
                && c.geometry_types.iter().all(|t| {
                    matches!(
                        t.split(' ').next(),
                        Some("Point" | "LineString" | "Polygon")
                    )
                })
        });
        let (rg_bounds, rg_y_bounds): (Vec<SpatialBoundEvidence>, Vec<YBoundEvidence>) = meta
            .row_groups
            .iter()
            .map(|rg| {
                if let Some(leaf) = geometry_leaf {
                    if rg.num_rows > 0 {
                        if leaf.is_repeated() {
                            return (SpatialBoundEvidence::Unknown, YBoundEvidence::Unknown);
                        }
                        let Some(cm) = rg.column(leaf.leaf_index) else {
                            return (SpatialBoundEvidence::Unknown, YBoundEvidence::Unknown);
                        };
                        if !leaf.has_valid_cardinality(cm.num_values(), rg.num_rows) {
                            return (SpatialBoundEvidence::Unknown, YBoundEvidence::Unknown);
                        }
                        if let Some(stats) = cm.geospatial_statistics() {
                            if !planar_edges
                                && stats.bbox.is_some()
                                && !only_point_types(&stats.geospatial_types)
                            {
                                return (SpatialBoundEvidence::Unknown, YBoundEvidence::Unknown);
                            }
                            let evidence = extract_rg_geospatial_evidence(rg, leaf.leaf_index);
                            if evidence != SpatialBoundEvidence::Unknown {
                                return (evidence, YBoundEvidence::from_spatial(evidence));
                            }
                        }
                    } else if rg
                        .column(leaf.leaf_index)
                        .and_then(|cm| cm.geospatial_statistics())
                        .is_some()
                    {
                        let evidence = extract_rg_geospatial_evidence(rg, leaf.leaf_index);
                        if evidence != SpatialBoundEvidence::Unknown {
                            return (evidence, YBoundEvidence::from_spatial(evidence));
                        }
                    }
                }
                if !planar_edges && rg.num_rows > 0 {
                    // Coordinate extrema need not contain a geodesic edge.
                    return (SpatialBoundEvidence::Unknown, YBoundEvidence::Unknown);
                }
                covering_evidence(
                    rg,
                    bbox_cols,
                    meta,
                    crs_semantics,
                    file_longitudes,
                    connected,
                )
            })
            .unzip();
        let file_bounds = match file_bbox {
            Some(b) => SpatialBoundEvidence::KnownOuterBound(b),
            None if crs_semantics == CrsSemantics::GeographicDegrees => {
                rg_bounds.iter().copied().fold(
                    SpatialBoundEvidence::Empty,
                    SpatialBoundEvidence::merge_geographic,
                )
            }
            None => aggregate_spatial_bounds(&rg_bounds),
        };
        let file_y_bounds = match file_bbox {
            Some(b) => YBoundEvidence::from_spatial(SpatialBoundEvidence::KnownOuterBound(b)),
            None => rg_y_bounds
                .iter()
                .copied()
                .fold(YBoundEvidence::Empty, YBoundEvidence::merge),
        };
        Ok(Self {
            column_name,
            crs_semantics,
            geo_meta,
            bbox_cols,
            rg_bounds,
            rg_y_bounds,
            file_bounds,
            file_y_bounds,
        })
    }

    /// Resolved GeoParquet metadata, if present.
    #[inline]
    pub fn geo_meta(&self) -> Option<&GeoParquetMeta> {
        self.geo_meta.as_ref()
    }

    /// Primary geometry column name (`"geometry"` when `geo` metadata is absent).
    #[inline]
    pub fn primary_column(&self) -> &str {
        self.geo_meta
            .as_ref()
            .map_or("geometry", GeoParquetMeta::primary_column)
    }

    /// Metadata for the primary geometry column, if present.
    #[inline]
    pub fn primary_meta(&self) -> Option<&GeoColumnMeta> {
        self.geo_meta.as_ref()?.primary()
    }

    /// Geometry column selected for this index.
    #[inline]
    pub fn column_name(&self) -> &str {
        &self.column_name
    }

    /// CRS state of the selected geometry column, if present.
    #[inline]
    pub fn crs_state(&self) -> Option<&GeoCrsState> {
        self.geo_meta
            .as_ref()?
            .column(&self.column_name)
            .map(GeoColumnMeta::crs_state)
    }

    /// Discovered covering or conventional `bbox` leaf indices, if present.
    #[inline]
    pub fn bbox_cols(&self) -> Option<BboxCols> {
        self.bbox_cols
    }

    /// Per-row-group spatial bound evidence, indexed by row group.
    #[inline]
    pub fn row_group_bounds(&self) -> &[SpatialBoundEvidence] {
        &self.rg_bounds
    }

    /// Test the selected row group in the indexed geometry's CRS.
    /// An out-of-range index supplies no evidence for pruning.
    #[inline]
    pub fn can_prune_row_group(&self, rg_idx: usize, query: impl Into<Bbox2D>) -> bool {
        let query = query.into();
        if self.crs_semantics == CrsSemantics::Unresolved {
            return self
                .rg_y_bounds
                .get(rg_idx)
                .is_some_and(|&y| y.can_prune(query));
        }
        self.rg_bounds
            .get(rg_idx)
            .is_some_and(|&b| self.can_prune(b, query))
    }

    /// Row group indices, in file order, that cannot be ruled out for `query`: every `rg` for
    /// which [`Self::can_prune_row_group`] is `false`.
    ///
    /// Row groups without usable bounds are kept, so the result is a superset of the groups
    /// that actually intersect `query`.
    ///
    /// ```no_run
    /// use parqour::ParquetFile;
    /// use parqour::geoparquet::GeoParquetSpatialIndex;
    ///
    /// let bytes = std::fs::read("example.parquet").unwrap();
    /// let file = ParquetFile::from_slice(&bytes)?;
    /// let index = GeoParquetSpatialIndex::from_meta(file.metadata())?;
    /// for rg in index.intersecting_row_groups([-10.0, 40.0, 10.0, 60.0]) {
    ///     // plan and decode only `rg`
    ///     # let _ = rg;
    /// }
    /// # Ok::<(), parqour::ParquetError>(())
    /// ```
    pub fn intersecting_row_groups(&self, query: impl Into<Bbox2D>) -> Vec<usize> {
        let query = query.into();
        (0..self.rg_bounds.len())
            .filter(|&rg| !self.can_prune_row_group(rg, query))
            .collect()
    }

    /// Test the whole file in the indexed geometry's CRS.
    #[inline]
    pub fn can_prune_file(&self, query: impl Into<Bbox2D>) -> bool {
        let query = query.into();
        if self.crs_semantics == CrsSemantics::Unresolved {
            return self.file_y_bounds.can_prune(query);
        }
        self.can_prune(self.file_bounds, query)
    }

    #[inline]
    fn can_prune(&self, bound: SpatialBoundEvidence, query: Bbox2D) -> bool {
        match self.crs_semantics {
            CrsSemantics::GeographicDegrees => bound.can_prune_geographic(query),
            CrsSemantics::Planar => bound.can_prune_planar(query),
            CrsSemantics::Unresolved => bound.can_prune_y_only(query),
        }
    }

    /// File-level spatial bound evidence (from the `geo` header `bbox`, else aggregated row
    /// groups).
    #[inline]
    pub fn file_bounds(&self) -> SpatialBoundEvidence {
        self.file_bounds
    }
}

#[cfg(test)]
mod tests;
