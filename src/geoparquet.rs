//! Pure-Rust GeoParquet 1.0 & 1.1 `"geo"` metadata parser and spatial bbox helpers.
//!
//! Shared between the serverless STAC-GeoParquet catalog (`#716`) and `zones_url=` GeoParquet
//! zonal statistics streaming (`#784`).

use std::collections::HashMap;

use serde_json::Value;

use crate::ParquetError;
use crate::metadata::{ColumnOrder, FileMetaData, LeafColumn, PhysicalType, RowGroupMetaData};

/// Return `true` when `uri` has a `.parquet`, `.geoparquet`, or `.parq` extension (ignoring
/// query strings and fragments).
pub fn is_geoparquet_path(uri: &str) -> bool {
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    let lower = base.to_ascii_lowercase();
    lower.ends_with(".parquet") || lower.ends_with(".geoparquet") || lower.ends_with(".parq")
}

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

/// Per-RowGroup spatial bounds extracted from `bbox` column chunk statistics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowGroupBboxStat {
    /// Minimum of the `xmin` column.
    pub xmin: f64,
    /// Minimum of the `ymin` column.
    pub ymin: f64,
    /// Maximum of the `xmax` column.
    pub xmax: f64,
    /// Maximum of the `ymax` column.
    pub ymax: f64,
}

/// Explicit spatial pruning evidence for a row group, file, or partition.
///
/// Distinguishes proven-empty units from units with unknown bounds so callers never
/// silently drop a nonempty unit with missing/partial statistics when aggregating bounds
/// or deciding whether a spatial query can prune a file, partition, or row group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpatialBoundEvidence {
    /// Unit is proven to contain zero rows and can always be skipped spatially.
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

    /// Return `true` when this unit can be safely pruned for `query` (`[west, south, east, north]`).
    ///
    /// - [`Self::Empty`] is always pruned.
    /// - [`Self::KnownOuterBound`] is pruned when disjoint from `query`.
    /// - [`Self::Unknown`] is never pruned.
    #[inline]
    pub fn can_prune_for_query(self, query: [f64; 4]) -> bool {
        match self {
            Self::Empty => true,
            Self::KnownOuterBound([west, south, east, north]) => {
                let [qw, qs, qe, qn] = query;
                let intervals = |w, e| {
                    if w > e {
                        [(w, 180.0), (-180.0, e)]
                    } else {
                        [(w, e); 2]
                    }
                };
                north < qs
                    || south > qn
                    || intervals(west, east)
                        .iter()
                        .all(|&(w, e)| intervals(qw, qe).iter().all(|&(a, b)| e < a || b < w))
            }
            Self::Unknown => false,
        }
    }

    /// Combine two spatial bound evidences across sibling row groups or partitions.
    ///
    /// - [`Self::Empty`] is the identity element.
    /// - [`Self::Unknown`] is absorbing (any nonempty unknown child makes the aggregate `Unknown`).
    /// - Two valid [`Self::KnownOuterBound`] values combine to their 2D union.
    #[inline]
    pub fn merge(self, other: Self) -> Self {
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
    pub fn is_default_crs84(&self) -> bool {
        matches!(self, Self::DefaultCrs84)
    }

    /// Return `true` when `"crs": null` explicitly declared an unknown CRS.
    pub fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }

    /// Return the declared [`GeoCrs`], if any.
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
    pub fn is_wgs84(&self) -> bool {
        match self {
            Self::DefaultCrs84 => true,
            Self::Unknown => false,
            Self::Declared(crs) => crs.is_wgs84(),
        }
    }
}

/// Parsed GeoParquet `columns.<col>.crs` value (PROJJSON object or string identifier).
#[derive(Debug, Clone, PartialEq)]
pub struct GeoCrs {
    /// Authority name (e.g. `EPSG`, `OGC`) from PROJJSON `id.authority` or the `AUTH:` prefix of a string CRS.
    pub authority: Option<String>,
    /// Numeric authority code, when the code parses as an integer.
    pub code: Option<i64>,
    /// Authority code as a string (e.g. `4326`, `CRS84`); for a string CRS without `:`, the whole string.
    pub code_str: Option<String>,
    /// PROJJSON `name`, or the trimmed CRS string.
    pub name: Option<String>,
    /// PROJJSON `type` (e.g. `GeographicCRS`, `ProjectedCRS`).
    pub crs_type: Option<String>,
    /// The original JSON value.
    pub raw: Value,
}

impl GeoCrs {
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
                    raw: val.clone(),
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
                    raw: val.clone(),
                })
            }
            Value::Null => Err("null is not a declared CRS"),
            _ => Err("expected PROJJSON object, CRS string, or null"),
        }
    }

    /// Parse a GeoParquet `crs` JSON value.
    ///
    /// Returns `None` for JSON `null` (unknown CRS in GeoParquet 1.1) or invalid CRS JSON values.
    /// Prefer [`GeoColumnMeta::crs_state`] to distinguish omitted `"crs"` ([`GeoCrsState::DefaultCrs84`])
    /// from explicit `"crs": null` ([`GeoCrsState::Unknown`]).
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
        if let Some(s) = self.raw.as_str() {
            let up = s.trim().to_ascii_uppercase();
            if up.contains("PROJCRS") || up.contains("PROJCS") {
                return false;
            }
            return up == "WGS 84"
                || up == "WGS84"
                || up.contains("4326")
                || up.contains("CRS84")
                || up.contains("CRS 84");
        }
        self.name.as_deref().is_some_and(|n| {
            let up = n.trim().to_ascii_uppercase();
            up == "WGS 84"
                || up == "WGS84"
                || up.contains("CRS84")
                || up.contains("CRS 84")
                || up.contains("4326")
        })
    }
}

/// Parsed per-column entry in GeoParquet `"geo"` `columns.<name>`.
#[derive(Debug, Clone)]
pub struct GeoColumnMeta {
    /// Geometry encoding (e.g. `WKB`).
    pub encoding: String,
    /// Declared geometry types (e.g. `Polygon`); empty means any.
    pub geometry_types: Vec<String>,
    /// `true` when `edges` is `"spherical"`.
    pub spherical_edges: bool,
    /// Declared CRS when explicitly present and non-null.
    ///
    /// Prefer [`Self::crs_state`] to distinguish omitted `"crs"` ([`GeoCrsState::DefaultCrs84`])
    /// from explicit `"crs": null` ([`GeoCrsState::Unknown`]).
    pub crs: Option<GeoCrs>,
    /// Full GeoParquet 1.1 CRS state (`DefaultCrs84`, `Unknown`, or `Declared`).
    pub crs_state: GeoCrsState,
    /// Column-level `[xmin, ymin, xmax, ymax]` bounds, if declared.
    pub bbox: Option<[f64; 4]>,
    /// GeoParquet 1.1 `covering.bbox` column paths, if declared.
    pub covering_bbox: Option<BboxCovering>,
}

impl GeoColumnMeta {
    /// Return the GeoParquet 1.1 CRS state for this geometry column.
    pub fn crs_state(&self) -> &GeoCrsState {
        &self.crs_state
    }
}

/// Parsed GeoParquet `"geo"` file-level key-value metadata.
#[derive(Debug, Clone)]
pub struct GeoParquetMeta {
    /// GeoParquet specification version string.
    pub version: Option<String>,
    /// Name of the primary geometry column.
    pub primary_column: String,
    /// Per-geometry-column metadata keyed by column name.
    pub columns: HashMap<String, GeoColumnMeta>,
}

impl GeoParquetMeta {
    /// Metadata for [`Self::primary_column`], if present in [`Self::columns`].
    pub fn primary(&self) -> Option<&GeoColumnMeta> {
        self.columns.get(&self.primary_column)
    }
}

/// Parse a 2D (`[xmin, ymin, xmax, ymax]`) or 3D (`[xmin, ymin, zmin, xmax, ymax, zmax]`) JSON
/// bbox array into finite 2D `[xmin, ymin, xmax, ymax]` coordinates.
pub fn parse_bbox_json(v: &Value) -> Option<[f64; 4]> {
    let coords = v.as_array()?;
    let (xmin, ymin, xmax, ymax) = match coords.as_slice() {
        [xmin, ymin, xmax, ymax] | [xmin, ymin, _, xmax, ymax, _] => (xmin, ymin, xmax, ymax),
        _ => return None,
    };
    let bbox = [
        xmin.as_f64()?,
        ymin.as_f64()?,
        xmax.as_f64()?,
        ymax.as_f64()?,
    ];
    bbox.iter().all(|c| c.is_finite()).then_some(bbox)
}

/// Parse the Parquet `"geo"` key-value metadata JSON, if present.
///
/// Returns `Ok(None)` when no `"geo"` key exists in `FileMetaData.key_value_metadata`.
pub fn parse_geo_metadata(meta: &FileMetaData) -> Result<Option<GeoParquetMeta>, ParquetError> {
    let Some(geo_raw) = meta.key_value_metadata.get("geo") else {
        return Ok(None);
    };
    let val: Value = serde_json::from_str(geo_raw).map_err(|e| {
        ParquetError::Format(format!("invalid GeoParquet 'geo' metadata JSON: {e}"))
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
                        ParquetError::Format(format!(
                            "invalid GeoParquet 'crs' metadata for column {col_name:?}: {msg}"
                        ))
                    })?;
                    GeoCrsState::Declared(parsed)
                }
            };
            let crs = crs_state.declared().cloned();
            let bbox = col.get("bbox").and_then(parse_bbox_json);
            let covering_bbox = col
                .get("covering")
                .and_then(|c| c.get("bbox"))
                .and_then(Value::as_object)
                .and_then(|bb| {
                    let get_path = |k: &str| -> Option<Vec<String>> {
                        let arr = bb.get(k)?.as_array()?;
                        let parts: Vec<String> = arr
                            .iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect();
                        (!parts.is_empty()).then_some(parts)
                    };
                    Some(BboxCovering {
                        xmin: get_path("xmin")?,
                        ymin: get_path("ymin")?,
                        xmax: get_path("xmax")?,
                        ymax: get_path("ymax")?,
                    })
                });
            columns.insert(
                col_name.clone(),
                GeoColumnMeta {
                    encoding,
                    geometry_types,
                    spherical_edges: col.get("edges").and_then(Value::as_str) == Some("spherical"),
                    crs,
                    crs_state,
                    bbox,
                    covering_bbox,
                },
            );
        }
    }

    Ok(Some(GeoParquetMeta {
        version,
        primary_column,
        columns,
    }))
}

/// Locate the 4 scalar leaf indices (`xmin`, `ymin`, `xmax`, `ymax`) from `covering.bbox`,
/// conventional `bbox.*` / `bounds.*` structs, or top-level `xmin/ymin/xmax/ymax` columns.
pub fn find_bbox_cols(meta: &FileMetaData, covering: Option<&BboxCovering>) -> Option<BboxCols> {
    find_bbox_cols_with_geo(meta, covering, None)
}

fn find_bbox_cols_with_geo(
    meta: &FileMetaData,
    covering: Option<&BboxCovering>,
    parsed_geo: Option<Option<&GeoParquetMeta>>,
) -> Option<BboxCols> {
    let is_numeric = |li: usize| {
        meta.leaves
            .get(li)
            .is_some_and(|l| matches!(l.physical_type, PhysicalType::Double | PhysicalType::Float))
    };
    let check = |xmin: usize, ymin: usize, xmax: usize, ymax: usize| -> Option<BboxCols> {
        (is_numeric(xmin) && is_numeric(ymin) && is_numeric(xmax) && is_numeric(ymax)).then_some(
            BboxCols {
                xmin,
                ymin,
                xmax,
                ymax,
            },
        )
    };

    if let Some(cov) = covering {
        let find_path = |p: &[String]| {
            let refs: Vec<&str> = p.iter().map(String::as_str).collect();
            meta.leaf_by_path(&refs).map(|l| l.leaf_index)
        };
        if let (Some(xmin), Some(ymin), Some(xmax), Some(ymax)) = (
            find_path(&cov.xmin),
            find_path(&cov.ymin),
            find_path(&cov.xmax),
            find_path(&cov.ymax),
        ) && let Some(cols) = check(xmin, ymin, xmax, ymax)
        {
            return Some(cols);
        }
    }

    // A conventional name may belong to a different geometry column.
    let owned_geo;
    let geo = match parsed_geo {
        Some(g) => g,
        None => {
            owned_geo = parse_geo_metadata(meta).ok()?;
            owned_geo.as_ref()
        }
    };
    let fallback_leaf = |path: &[&str]| {
        let leaf = meta.leaf_by_path(path)?;
        let claimed = geo
            .iter()
            .flat_map(|g| g.columns.values())
            .filter_map(|c| c.covering_bbox.as_ref())
            .any(|c| [&c.xmin, &c.ymin, &c.xmax, &c.ymax].contains(&&leaf.path));
        (!claimed).then_some(leaf.leaf_index)
    };
    for prefix in [Some("bbox"), Some("bounds"), None] {
        let find = |name| match prefix {
            Some(group) => fallback_leaf(&[group, name]),
            None => fallback_leaf(&[name]),
        };
        if let [Some(x0), Some(y0), Some(x1), Some(y1)] = ["xmin", "ymin", "xmax", "ymax"].map(find)
            && let Some(cols) = check(x0, y0, x1, y1)
        {
            return Some(cols);
        }
    }
    None
}

fn extract_rg_bbox_evidence_inner(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    leaves: &[LeafColumn],
    column_order: impl Fn(usize) -> ColumnOrder,
) -> SpatialBoundEvidence {
    if rg.num_rows <= 0 {
        return SpatialBoundEvidence::Empty;
    }
    let Some(bb) = bbox_cols else {
        return SpatialBoundEvidence::Unknown;
    };
    let stat_for = |li: usize| -> Option<(f64, f64)> {
        let cm = rg.columns.get(li)?.meta_data.as_ref()?;
        let st = cm.statistics.as_ref()?;
        let leaf = leaves.get(li)?;
        // If any row in this non-empty row group may have a null bbox value, that row
        // could still carry a valid geometry requiring WKB inspection, so we cannot prune
        // the row group from non-null bbox statistics alone.
        let proven_no_nulls = match st.null_count {
            Some(0) => true,
            Some(_) => false,
            None => leaf.max_def_level == 0,
        };
        if !proven_no_nulls {
            return None;
        }
        // For floating-point bbox columns, Parquet excludes NaN from min_value/max_value.
        // Per PARQUET-2249, an absent nan_count means NaNs may be present, and a row with a
        // NaN bbox component falls back to WKB inspection at query time; require proven
        // nan_count == Some(0) before promoting to KnownOuterBound.
        if matches!(
            leaf.physical_type,
            PhysicalType::Float | PhysicalType::Double
        ) && st.nan_count != Some(0)
        {
            return None;
        }
        st.min_max_f64(leaf, column_order(li))
    };
    let Some((xmin, max_west)) = stat_for(bb.xmin) else {
        return SpatialBoundEvidence::Unknown;
    };
    let Some((ymin, _)) = stat_for(bb.ymin) else {
        return SpatialBoundEvidence::Unknown;
    };
    let Some((min_east, xmax)) = stat_for(bb.xmax) else {
        return SpatialBoundEvidence::Unknown;
    };
    let Some((_, ymax)) = stat_for(bb.ymax) else {
        return SpatialBoundEvidence::Unknown;
    };
    // Independent extrema enclose every row only if no west endpoint can exceed its east.
    if max_west > min_east || ymin > ymax {
        return SpatialBoundEvidence::Unknown;
    }
    SpatialBoundEvidence::KnownOuterBound([xmin, ymin, xmax, ymax])
}

/// Extract explicit per-RowGroup [`SpatialBoundEvidence`] from `bbox` column chunk statistics.
///
/// Prefer [`extract_rg_bbox_evidence_with_meta`] when a full [`FileMetaData`] is available so
/// explicit `ColumnOrder::Undefined` entries are also treated as [`SpatialBoundEvidence::Unknown`].
pub fn extract_rg_bbox_evidence(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    leaves: &[LeafColumn],
) -> SpatialBoundEvidence {
    extract_rg_bbox_evidence_inner(rg, bbox_cols, leaves, |_| ColumnOrder::TypeDefinedOrder)
}

/// Extract explicit per-RowGroup [`SpatialBoundEvidence`] from `bbox` column chunk statistics,
/// enforcing `FileMetaData::column_order` (`ColumnOrder::TypeDefinedOrder`), requiring proven
/// zero nulls on optional bbox columns, and rejecting legacy `min`/`max` or inverted statistics.
pub fn extract_rg_bbox_evidence_with_meta(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    meta: &FileMetaData,
) -> SpatialBoundEvidence {
    extract_rg_bbox_evidence_inner(rg, bbox_cols, &meta.leaves, |li| meta.column_order(li))
}

/// Extract per-RowGroup `[xmin, ymin, xmax, ymax]` bounds from `bbox` column chunk statistics,
/// returning `None` for empty/null-bearing RowGroups, legacy `min`/`max` statistics, or
/// non-finite/inverted statistics.
///
/// Prefer [`extract_rg_bbox_evidence_with_meta`] (or [`extract_rg_bbox_stat_with_meta`]) when a
/// full [`FileMetaData`] is available so explicit `ColumnOrder::Undefined` entries are rejected.
pub fn extract_rg_bbox_stat(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    leaves: &[LeafColumn],
) -> Option<RowGroupBboxStat> {
    extract_rg_bbox_evidence(rg, bbox_cols, leaves)
        .known_outer_bound()
        .map(|[xmin, ymin, xmax, ymax]| RowGroupBboxStat {
            xmin,
            ymin,
            xmax,
            ymax,
        })
}

/// Extract per-RowGroup `[xmin, ymin, xmax, ymax]` bounds from `bbox` column chunk statistics,
/// enforcing `FileMetaData::column_order` (`ColumnOrder::TypeDefinedOrder`), rejecting legacy
/// `min`/`max` statistics, empty/null-bearing RowGroups, and non-finite/inverted bounds.
pub fn extract_rg_bbox_stat_with_meta(
    rg: &RowGroupMetaData,
    bbox_cols: Option<BboxCols>,
    meta: &FileMetaData,
) -> Option<RowGroupBboxStat> {
    extract_rg_bbox_evidence_with_meta(rg, bbox_cols, meta)
        .known_outer_bound()
        .map(|[xmin, ymin, xmax, ymax]| RowGroupBboxStat {
            xmin,
            ymin,
            xmax,
            ymax,
        })
}

/// Aggregate file-wide or partition-wide [`SpatialBoundEvidence`] across child units.
///
/// Empty children are ignored; any nonempty child with [`SpatialBoundEvidence::Unknown`] makes
/// the aggregate [`SpatialBoundEvidence::Unknown`].
pub fn aggregate_spatial_bounds(evidence: &[SpatialBoundEvidence]) -> SpatialBoundEvidence {
    evidence
        .iter()
        .copied()
        .fold(SpatialBoundEvidence::Empty, SpatialBoundEvidence::merge)
}

/// Aggregate file-wide `[xmin, ymin, xmax, ymax]` bounds from per-RowGroup bbox statistics.
///
/// Returns `None` if `stats` is empty or if any entry is `None` (since `None` cannot distinguish
/// an empty row group from a non-empty row group with unknown bounds). Prefer
/// [`aggregate_spatial_bounds`] with [`SpatialBoundEvidence`].
pub fn aggregate_rg_bounds(stats: &[Option<RowGroupBboxStat>]) -> Option<[f64; 4]> {
    let mut acc = SpatialBoundEvidence::Empty;
    for st in stats {
        let Some(st) = st else {
            return None;
        };
        acc = acc.merge(SpatialBoundEvidence::KnownOuterBound([
            st.xmin, st.ymin, st.xmax, st.ymax,
        ]));
    }
    acc.known_outer_bound()
}

/// Resolved GeoParquet spatial metadata, bbox column layout, per-row-group spatial bounds,
/// and file-level bounds extracted from a Parquet [`FileMetaData`].
#[derive(Debug, Clone)]
pub struct GeoParquetSpatialIndex {
    /// Parsed `geo` key-value metadata, if present.
    pub geo_meta: Option<GeoParquetMeta>,
    /// Primary geometry column name (`"geometry"` when `geo` metadata is absent).
    pub primary_col: String,
    /// Discovered covering/native `bbox` struct leaf indices, if present.
    pub bbox_cols: Option<BboxCols>,
    /// Per-row-group spatial bound evidence derived from bbox column statistics.
    pub rg_bounds: Vec<SpatialBoundEvidence>,
    /// File-level spatial bound evidence (from `geo` header `bbox` or aggregated row groups).
    pub file_bounds: SpatialBoundEvidence,
    /// Primary geometry column CRS state, if declared in `geo` metadata.
    pub crs_state: Option<GeoCrsState>,
}

impl GeoParquetSpatialIndex {
    /// Parse `geo` metadata and resolve bbox columns, per-row-group bounds, and file bounds
    /// from `meta`.
    pub fn from_meta(meta: &FileMetaData) -> Result<Self, ParquetError> {
        let geo_meta = parse_geo_metadata(meta)?;
        let primary_col = geo_meta
            .as_ref()
            .map(|g| g.primary_column.clone())
            .unwrap_or_else(|| "geometry".to_string());
        let primary_meta = geo_meta.as_ref().and_then(|g| g.columns.get(&primary_col));
        let covering = primary_meta.and_then(|pm| pm.covering_bbox.as_ref());
        let bbox_cols = find_bbox_cols_with_geo(meta, covering, Some(geo_meta.as_ref()));
        let rg_bounds: Vec<SpatialBoundEvidence> = meta
            .row_groups
            .iter()
            .map(|rg| extract_rg_bbox_evidence_with_meta(rg, bbox_cols, meta))
            .collect();
        let file_bounds = match primary_meta.and_then(|pm| pm.bbox) {
            Some(b) => SpatialBoundEvidence::KnownOuterBound(b),
            None => aggregate_spatial_bounds(&rg_bounds),
        };
        let crs_state = primary_meta.map(|pm| pm.crs_state().clone());
        Ok(Self {
            geo_meta,
            primary_col,
            bbox_cols,
            rg_bounds,
            file_bounds,
            crs_state,
        })
    }

    /// Borrow the primary geometry column's metadata, if `geo` metadata was present.
    #[inline]
    pub fn primary_meta(&self) -> Option<&GeoColumnMeta> {
        self.geo_meta
            .as_ref()
            .and_then(|g| g.columns.get(&self.primary_col))
    }
}

#[cfg(test)]
mod tests;
