#![allow(unused_imports)]
//! Test-only Apache Parquet and GeoParquet fixture writer.
//!
//! Emits spec-compliant Parquet files (`PAR1` magic, `DataPage` v1 with `PLAIN` values and
//! `RLE` definition levels, any enabled writable compression codec, v2 `min_value`/`max_value`
//! statistics on ordered leaves, nested `bbox` structs, GeoParquet 1.1 JSON, and native
//! geometry/geography annotations with per-row-group spatial statistics).
//!
//! ```
//! use parqour::writer::{Column, WriterOptions, write_parquet};
//! use parqour::{CompressionCodec, DecodeOptions, ParquetFile};
//!
//! let cols = [
//!     Column::int64("id", vec![1, 2]),
//!     Column::opt_utf8("tag", [Some("a"), None]),
//! ];
//! let opts = WriterOptions::default()
//!     .with_compression(CompressionCodec::Uncompressed)
//!     .with_row_group_size(1024);
//! let bytes = write_parquet(&cols, &opts)?;
//! let file = ParquetFile::from_slice(&bytes)?;
//! let id = file.leaf_index(&["id"])?;
//! let mut rg = file.decode_slice(0, &[id], &bytes, &DecodeOptions::default())?;
//! assert_eq!(rg.read::<Vec<Option<i64>>>(id)?, [Some(1), Some(2)]);
//! # Ok::<(), parqour::ParquetError>(())
//! ```

use std::collections::BTreeMap;

use super::thrift::{CompactType, CompactWriter};
use parqour::{
    Bbox2D, CompressionCodec, Encoding, GeospatialStatistics, LogicalType, ParquetError,
    PhysicalType, Repetition,
};

const PARQUET_MAGIC: &[u8; 4] = b"PAR1";

/// Options controlling Parquet file generation.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct WriterOptions {
    /// Page compression codec (Snappy when enabled, uncompressed otherwise). A codec whose Cargo
    /// feature is disabled fails with [`crate::Unsupported::FeatureDisabled`]. `Zstd` always
    /// uses the pure-Rust encoder's fastest level. Hadoop LZO and legacy LZ4 are read-only.
    pub compression: CompressionCodec,
    /// Maximum rows per row group (defaults to 65 536; must be > 0).
    pub row_group_size: usize,
    /// Extra footer key-value metadata entries.
    pub key_value_metadata: BTreeMap<String, String>,
}

impl Default for WriterOptions {
    fn default() -> Self {
        Self {
            compression: if cfg!(feature = "snappy") {
                CompressionCodec::Snappy
            } else {
                CompressionCodec::Uncompressed
            },
            row_group_size: 65_536,
            key_value_metadata: BTreeMap::new(),
        }
    }
}

impl WriterOptions {
    /// Set [`Self::compression`].
    pub fn with_compression(mut self, codec: CompressionCodec) -> Self {
        self.compression = codec;
        self
    }

    /// Set [`Self::row_group_size`]. Must be greater than zero when writing.
    pub fn with_row_group_size(mut self, rows: usize) -> Self {
        self.row_group_size = rows;
        self
    }

    /// Add one footer key-value metadata entry.
    pub fn with_key_value(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.key_value_metadata.insert(key.into(), value.into());
        self
    }
}

/// Column values, either `REQUIRED` (no nulls possible) or `OPTIONAL` (nullable).
#[derive(Debug, Clone, PartialEq)]
pub enum Values<T> {
    /// Emitted as a `REQUIRED` column.
    Required(Vec<T>),
    /// Emitted as an `OPTIONAL` column; `None` is a null.
    Optional(Vec<Option<T>>),
}

impl<T> From<Vec<T>> for Values<T> {
    #[inline]
    fn from(v: Vec<T>) -> Self {
        Self::Required(v)
    }
}

impl<T> From<Vec<Option<T>>> for Values<T> {
    #[inline]
    fn from(v: Vec<Option<T>>) -> Self {
        Self::Optional(v)
    }
}

impl From<Vec<&str>> for Values<String> {
    fn from(v: Vec<&str>) -> Self {
        Self::Required(v.into_iter().map(str::to_owned).collect())
    }
}

impl From<Vec<Option<&str>>> for Values<String> {
    fn from(v: Vec<Option<&str>>) -> Self {
        Self::Optional(v.into_iter().map(|s| s.map(str::to_owned)).collect())
    }
}

impl<T> Values<T> {
    /// Number of rows.
    pub fn len(&self) -> usize {
        match self {
            Self::Required(v) => v.len(),
            Self::Optional(v) => v.len(),
        }
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn is_optional(&self) -> bool {
        matches!(self, Self::Optional(_))
    }

    fn view(
        &self,
        rows: std::ops::Range<usize>,
    ) -> impl ExactSizeIterator<Item = Option<&T>> + Clone {
        rows.map(move |i| match self {
            Self::Required(v) => Some(&v[i]),
            Self::Optional(v) => v[i].as_ref(),
        })
    }
}

/// Typed column payload for [`write_parquet`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum ColumnData {
    /// `BOOLEAN` values.
    Bool(Values<bool>),
    /// `INT32` values.
    Int32(Values<i32>),
    /// `INT64` values.
    Int64(Values<i64>),
    /// `FLOAT` values.
    Float(Values<f32>),
    /// `DOUBLE` values.
    Double(Values<f64>),
    /// `BYTE_ARRAY` values annotated as UTF-8 strings.
    Utf8(Values<String>),
    /// Raw `BYTE_ARRAY` values (e.g. WKB geometries).
    Binary(Values<Vec<u8>>),
    /// GeoParquet v1.1 nested `bbox` struct: a `REQUIRED` group of four `REQUIRED DOUBLE`
    /// leaves `xmin`, `ymin`, `xmax`, `ymax`.
    Bbox(Vec<[f64; 4]>),
}

impl ColumnData {
    /// Number of rows in this column.
    pub fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Int32(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::Float(v) => v.len(),
            Self::Double(v) => v.len(),
            Self::Utf8(v) => v.len(),
            Self::Binary(v) => v.len(),
            Self::Bbox(v) => v.len(),
        }
    }

    /// Returns `true` when the column has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn is_optional(&self) -> bool {
        match self {
            Self::Bool(v) => v.is_optional(),
            Self::Int32(v) => v.is_optional(),
            Self::Int64(v) => v.is_optional(),
            Self::Float(v) => v.is_optional(),
            Self::Double(v) => v.is_optional(),
            Self::Utf8(v) => v.is_optional(),
            Self::Binary(v) => v.is_optional(),
            Self::Bbox(_) => false,
        }
    }
}

/// A named top-level column passed to [`write_parquet`].
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    name: String,
    data: ColumnData,
}

impl Column {
    /// A column named `name`. Its repetition follows the [`Values`] variant.
    pub fn new(name: impl Into<String>, data: ColumnData) -> Self {
        Self {
            name: name.into(),
            data,
        }
    }

    /// Construct a `BOOLEAN` column from `Vec<bool>`, `Vec<Option<bool>>`, or [`Values<bool>`].
    pub fn bool(name: impl Into<String>, values: impl Into<Values<bool>>) -> Self {
        Self::new(name, ColumnData::Bool(values.into()))
    }

    /// Construct a nullable `BOOLEAN` column.
    pub fn opt_bool(
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<bool>>,
    ) -> Self {
        Self::new(
            name,
            ColumnData::Bool(Values::Optional(values.into_iter().collect())),
        )
    }

    /// Construct an `INT32` column from `Vec<i32>`, `Vec<Option<i32>>`, or [`Values<i32>`].
    pub fn int32(name: impl Into<String>, values: impl Into<Values<i32>>) -> Self {
        Self::new(name, ColumnData::Int32(values.into()))
    }

    /// Construct a nullable `INT32` column.
    pub fn opt_int32(
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<i32>>,
    ) -> Self {
        Self::new(
            name,
            ColumnData::Int32(Values::Optional(values.into_iter().collect())),
        )
    }

    /// Construct an `INT64` column from `Vec<i64>`, `Vec<Option<i64>>`, or [`Values<i64>`].
    pub fn int64(name: impl Into<String>, values: impl Into<Values<i64>>) -> Self {
        Self::new(name, ColumnData::Int64(values.into()))
    }

    /// Construct a nullable `INT64` column.
    pub fn opt_int64(
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<i64>>,
    ) -> Self {
        Self::new(
            name,
            ColumnData::Int64(Values::Optional(values.into_iter().collect())),
        )
    }

    /// Construct a `FLOAT` column from `Vec<f32>`, `Vec<Option<f32>>`, or [`Values<f32>`].
    pub fn float(name: impl Into<String>, values: impl Into<Values<f32>>) -> Self {
        Self::new(name, ColumnData::Float(values.into()))
    }

    /// Construct a nullable `FLOAT` column.
    pub fn opt_float(
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<f32>>,
    ) -> Self {
        Self::new(
            name,
            ColumnData::Float(Values::Optional(values.into_iter().collect())),
        )
    }

    /// Construct a `DOUBLE` column from `Vec<f64>`, `Vec<Option<f64>>`, or [`Values<f64>`].
    pub fn double(name: impl Into<String>, values: impl Into<Values<f64>>) -> Self {
        Self::new(name, ColumnData::Double(values.into()))
    }

    /// Construct a nullable `DOUBLE` column.
    pub fn opt_double(
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<f64>>,
    ) -> Self {
        Self::new(
            name,
            ColumnData::Double(Values::Optional(values.into_iter().collect())),
        )
    }

    /// Construct a UTF-8 string column from `Vec<String>`, `Vec<&str>`, `Vec<Option<_>>`, or [`Values<String>`].
    pub fn utf8(name: impl Into<String>, values: impl Into<Values<String>>) -> Self {
        Self::new(name, ColumnData::Utf8(values.into()))
    }

    /// Construct a nullable UTF-8 string column from any iterable of `Option<impl Into<String>>`.
    pub fn opt_utf8<S: Into<String>>(
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<S>>,
    ) -> Self {
        Self::new(
            name,
            ColumnData::Utf8(Values::Optional(
                values.into_iter().map(|v| v.map(Into::into)).collect(),
            )),
        )
    }

    /// Construct a raw binary (`BYTE_ARRAY`) column from `Vec<Vec<u8>>`, `Vec<Option<Vec<u8>>>`, or [`Values<Vec<u8>>`].
    pub fn binary(name: impl Into<String>, values: impl Into<Values<Vec<u8>>>) -> Self {
        Self::new(name, ColumnData::Binary(values.into()))
    }

    /// Construct a nullable binary (`BYTE_ARRAY`) column.
    pub fn opt_binary<B: Into<Vec<u8>>>(
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<B>>,
    ) -> Self {
        Self::new(
            name,
            ColumnData::Binary(Values::Optional(
                values.into_iter().map(|v| v.map(Into::into)).collect(),
            )),
        )
    }

    /// Construct a nested `bbox.{xmin,ymin,xmax,ymax}` struct column from [`Bbox2D`] or `[f64; 4]` values.
    pub fn bbox(
        name: impl Into<String>,
        boxes: impl IntoIterator<Item = impl Into<Bbox2D>>,
    ) -> Self {
        Self::new(
            name,
            ColumnData::Bbox(boxes.into_iter().map(|b| b.into().to_xy_array()).collect()),
        )
    }

    /// Top-level column name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Column values.
    #[inline]
    pub fn data(&self) -> &ColumnData {
        &self.data
    }
}

/// GeoParquet metadata representation.
#[cfg(feature = "geoparquet")]
#[cfg_attr(docsrs, doc(cfg(feature = "geoparquet")))]
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GeoParquetWriteMode {
    /// Emit GeoParquet 1.1 JSON.
    #[default]
    V1_1,
    /// Emit native schema annotations and geospatial statistics only.
    Native2_0,
    /// Emit both native metadata and GeoParquet 1.1 JSON.
    Dual1_1And2_0,
}

/// Geometry column and metadata settings for [`write_geoparquet`].
///
/// Construct via [`GeoParquetSpec::new`] or [`GeoParquetSpec::default`] and chain builder
/// methods (`with_mode`, `with_primary_column`, `with_crs`, etc.).
#[cfg(feature = "geoparquet")]
#[cfg_attr(docsrs, doc(cfg(feature = "geoparquet")))]
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct GeoParquetSpec {
    /// Metadata representation (defaults to GeoParquet 1.1).
    pub mode: GeoParquetWriteMode,
    /// Edge interpolation (defaults to planar).
    pub edges: parqour::geoparquet::Edges,
    /// Name of the primary geometry column (default `"geometry"`).
    pub primary_column: String,
    /// Geometry types written to `geometry_types` (default empty: inferred from WKB).
    pub geometry_types: Vec<String>,
    /// Overall `[xmin, ymin, xmax, ymax]` bounds in the column's CRS, inferred when absent.
    pub bbox: Option<[f64; 4]>,
    /// Name of the covering struct (default `"bbox"`). If missing, the writer generates it
    /// when every row has bounds. Set to `None` to disable the covering.
    pub bbox_column: Option<String>,
    /// CRS: [`GeoCrsState::DefaultCrs84`] omits `"crs"`, [`GeoCrsState::Unknown`] writes
    /// `"crs": null`, and [`GeoCrsState::Declared`] writes the declaration.
    ///
    /// [`GeoCrsState::DefaultCrs84`]: crate::geoparquet::GeoCrsState::DefaultCrs84
    /// [`GeoCrsState::Unknown`]: crate::geoparquet::GeoCrsState::Unknown
    /// [`GeoCrsState::Declared`]: crate::geoparquet::GeoCrsState::Declared
    pub crs: parqour::geoparquet::GeoCrsState,
}

#[cfg(feature = "geoparquet")]
impl Default for GeoParquetSpec {
    fn default() -> Self {
        Self {
            mode: GeoParquetWriteMode::default(),
            edges: Default::default(),
            primary_column: "geometry".to_string(),
            geometry_types: Vec::new(),
            bbox: None,
            bbox_column: Some("bbox".to_string()),
            crs: parqour::geoparquet::GeoCrsState::DefaultCrs84,
        }
    }
}

#[cfg(feature = "geoparquet")]
impl GeoParquetSpec {
    /// Default GeoParquet specification (v1.1, planar edges, `"geometry"` column, WKB-inferred
    /// types and bounds, `"bbox"` covering, default `OGC:CRS84`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::mode`].
    pub fn with_mode(mut self, mode: GeoParquetWriteMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set [`Self::edges`].
    pub fn with_edges(mut self, edges: parqour::geoparquet::Edges) -> Self {
        self.edges = edges;
        self
    }

    /// Set [`Self::primary_column`].
    pub fn with_primary_column(mut self, name: impl Into<String>) -> Self {
        self.primary_column = name.into();
        self
    }

    /// Set [`Self::geometry_types`]. Pass an empty iterator to infer from WKB.
    pub fn with_geometry_types<S: Into<String>>(
        mut self,
        types: impl IntoIterator<Item = S>,
    ) -> Self {
        self.geometry_types = types.into_iter().map(Into::into).collect();
        self
    }

    /// Set [`Self::bbox`] from a typed [`Bbox2D`] or `[xmin, ymin, xmax, ymax]`.
    pub fn with_bbox(mut self, bbox: impl Into<Bbox2D>) -> Self {
        self.bbox = Some(bbox.into().to_xy_array());
        self
    }

    /// Set [`Self::bbox_column`] to `Some(name)`.
    pub fn with_bbox_column(mut self, name: impl Into<String>) -> Self {
        self.bbox_column = Some(name.into());
        self
    }

    /// Disable the covering bbox column (`self.bbox_column = None`).
    pub fn without_bbox_column(mut self) -> Self {
        self.bbox_column = None;
        self
    }

    /// Set [`Self::crs`].
    pub fn with_crs(mut self, crs: parqour::geoparquet::GeoCrsState) -> Self {
        self.crs = crs;
        self
    }

    /// Serialize the GeoParquet `"geo"` footer metadata JSON string, or `None` for
    /// [`GeoParquetWriteMode::Native2_0`] (which emits native Parquet metadata without a
    /// `"geo"` JSON key).
    pub fn to_json_string(&self) -> Option<String> {
        if self.mode == GeoParquetWriteMode::Native2_0 {
            return None;
        }
        use parqour::geoparquet::GeoCrsState;
        use serde_json::{Value, json};

        let mut col = serde_json::Map::new();
        col.insert("encoding".to_string(), Value::String("WKB".to_string()));
        col.insert("geometry_types".to_string(), json!(self.geometry_types));
        if self.edges != parqour::geoparquet::Edges::Planar {
            // Legacy metadata only distinguishes planar and spherical edges.
            col.insert("edges".into(), json!("spherical"));
        }
        if let Some(bb) = self.bbox {
            col.insert("bbox".to_string(), json!(bb));
        }
        match &self.crs {
            GeoCrsState::DefaultCrs84 => {}
            GeoCrsState::Unknown => {
                col.insert("crs".to_string(), Value::Null);
            }
            GeoCrsState::Declared(crs) => {
                col.insert("crs".to_string(), crs.raw().clone());
            }
        }
        if let Some(ref bbox_col) = self.bbox_column {
            col.insert(
                "covering".to_string(),
                json!({
                    "bbox": {
                        "xmin": [bbox_col, "xmin"],
                        "ymin": [bbox_col, "ymin"],
                        "xmax": [bbox_col, "xmax"],
                        "ymax": [bbox_col, "ymax"],
                    }
                }),
            );
        }
        let mut cols = serde_json::Map::new();
        cols.insert(self.primary_column.clone(), Value::Object(col));
        Some(
            json!({
                "version": "1.1.0",
                "primary_column": self.primary_column,
                "columns": Value::Object(cols),
            })
            .to_string(),
        )
    }
}

#[cfg(feature = "geoparquet")]
#[path = "encode.rs"]
pub mod encode;
#[cfg(feature = "geoparquet")]
pub use encode::{
    encode_wkb_bbox_polygon, encode_wkb_bbox_polygon_into, encode_wkb_multipolygon,
    encode_wkb_multipolygon_into, encode_wkb_point, encode_wkb_point_into, encode_wkb_polygon,
    encode_wkb_polygon_into,
};

/// Write GeoParquet with WKB-derived file bounds, types, and optional covering.
/// Native modes additionally record each row group's bounds and ISO type codes.
/// For non-planar curves and surfaces, the writer uses full geographic XY bounds:
/// geodesic edges can extend beyond the extrema of their vertices.
#[cfg(feature = "geoparquet")]
#[cfg_attr(docsrs, doc(cfg(feature = "geoparquet")))]
pub fn write_geoparquet(
    columns: &[Column],
    geo: &GeoParquetSpec,
    options: &WriterOptions,
) -> Result<Vec<u8>, ParquetError> {
    use parqour::wkb::{WkbSummary, wkb_row_summary};
    if options.row_group_size == 0 {
        return Err(ParquetError::InvalidInput(
            "WriterOptions::row_group_size must be > 0".into(),
        ));
    }
    let mut options = options.clone();
    let mut geo = geo.clone();
    let find_column = |name: &str| columns.iter().position(|c| c.name == name);
    let primary = find_column(&geo.primary_column).ok_or_else(|| {
        ParquetError::InvalidInput(format!(
            "missing primary geometry column {:?}",
            geo.primary_column
        ))
    })?;
    let ColumnData::Binary(values) = &columns[primary].data else {
        return Err(ParquetError::InvalidInput(format!(
            "primary geometry column {:?} must be binary",
            geo.primary_column
        )));
    };
    let mut covering = match geo.bbox_column.as_deref().and_then(find_column) {
        Some(i) if !matches!(columns[i].data, ColumnData::Bbox(_)) => {
            return Err(ParquetError::InvalidInput(format!(
                "covering column {:?} must be Bbox",
                columns[i].name
            )));
        }
        Some(_) => None,
        None => geo
            .bbox_column
            .as_ref()
            .map(|_| Vec::with_capacity(values.len())),
    };
    let native = geo.mode != GeoParquetWriteMode::V1_1;
    let mut file = WkbSummary::default();
    let mut groups = Vec::new();
    let size = options.row_group_size;
    for start in (0..values.len()).step_by(size) {
        let end = start.saturating_add(size).min(values.len());
        let mut group = WkbSummary::default();
        for (offset, value) in values.view(start..end).enumerate() {
            let Some(wkb) = value else {
                if covering.take().is_some() {
                    geo.bbox_column = None;
                }
                continue;
            };
            let mut summary = wkb_row_summary(wkb).map_err(|e| {
                ParquetError::InvalidInput(format!(
                    "invalid WKB in {:?}, row {}: {e}",
                    geo.primary_column,
                    start + offset
                ))
            })?;
            if geo.edges != parqour::geoparquet::Edges::Planar
                && !matches!(summary.iso_type_code % 1000, 1 | 4)
                && let Some(b) = &mut summary.bounds
            {
                // Vertex extrema alone can miss a geodesic arc or a pole inside a polygon.
                b.xmin = -180.;
                b.xmax = 180.;
                b.ymin = -90.;
                b.ymax = 90.;
            }
            if let Some(rows) = &mut covering {
                if let Some(b) = summary.bounds {
                    rows.push(b.to_xy_array());
                } else {
                    covering = None;
                    geo.bbox_column = None;
                }
            }
            group.include_row(summary);
        }
        file.merge(&group);
        if native {
            groups.push(GeospatialStatistics {
                bbox: group.bounds,
                geospatial_types: group.geospatial_types,
            });
        }
    }
    if geo.bbox.is_none() {
        geo.bbox = file.bounds.map(parqour::GeoBoundingBox::to_xy_array);
    }
    if geo.geometry_types.is_empty() {
        geo.geometry_types = file
            .geospatial_types
            .iter()
            .map(|&code| geometry_type_name(code))
            .collect();
    }
    match geo.to_json_string() {
        Some(json) => {
            options.key_value_metadata.insert("geo".into(), json);
        }
        None => {
            options.key_value_metadata.remove("geo");
        }
    }
    let extra = geo
        .bbox_column
        .as_ref()
        .zip(covering)
        .map(|(name, rows)| Column::new(name, ColumnData::Bbox(rows)));
    let columns: Vec<_> = columns.iter().chain(extra.iter()).collect();
    let native = native.then(|| NativeColumn {
        column: primary,
        annotation: native_annotation(&geo),
        groups,
    });
    write_columns(&columns, &options, native.as_ref())
}

#[cfg(feature = "geoparquet")]
fn geometry_type_name(code: i32) -> String {
    // wkb_summary only returns ISO simple features in the four known dimensional bands.
    let names = [
        "",
        "Point",
        "LineString",
        "Polygon",
        "MultiPoint",
        "MultiLineString",
        "MultiPolygon",
        "GeometryCollection",
    ];
    format!(
        "{}{}",
        names[(code % 1000) as usize],
        ["", " Z", " M", " ZM"][(code / 1000) as usize]
    )
}

#[cfg(feature = "geoparquet")]
fn native_annotation(geo: &GeoParquetSpec) -> LogicalType {
    use parqour::{EdgeInterpolationAlgorithm as Algorithm, geoparquet::Edges};
    let crs = geo.crs.declared().map(|c| {
        c.raw()
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| c.raw().to_string())
    });
    let algorithm = match geo.edges {
        Edges::Planar => return LogicalType::Geometry { crs },
        Edges::Spherical => Algorithm::Spherical,
        Edges::Vincenty => Algorithm::Vincenty,
        Edges::Thomas => Algorithm::Thomas,
        Edges::Andoyer => Algorithm::Andoyer,
        Edges::Karney => Algorithm::Karney,
        Edges::Unknown(v) => Algorithm::Unknown(v),
        #[allow(unreachable_patterns)]
        _ => unreachable!("unknown edges variant"),
    };
    LogicalType::Geography {
        crs,
        algorithm: Some(algorithm),
    }
}

struct NativeColumn {
    column: usize,
    annotation: LogicalType,
    groups: Vec<GeospatialStatistics>,
}

struct LeafSpec {
    path: Vec<String>,
    physical_type: PhysicalType,
    repetition: Repetition,
    logical_type: Option<LogicalType>,
    converted_type: Option<i32>,
}

impl LeafSpec {
    fn is_native_geo(&self) -> bool {
        matches!(
            self.logical_type,
            Some(LogicalType::Geometry { .. } | LogicalType::Geography { .. })
        )
    }
}

fn write_geospatial_statistics(w: &mut CompactWriter, summary: &GeospatialStatistics) {
    let mut last = 0;
    if let Some(b) = summary.bbox {
        w.write_field_hdr(&mut last, 1, CompactType::Struct);
        let mut bb = 0;
        let axes = [
            Some(b.xmin),
            Some(b.xmax),
            Some(b.ymin),
            Some(b.ymax),
            b.zmin,
            b.zmax,
            b.mmin,
            b.mmax,
        ];
        for (i, axis) in axes.iter().enumerate() {
            if let Some(v) = axis {
                w.write_field_hdr(&mut bb, i as i16 + 1, CompactType::Double);
                w.buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        w.write_stop();
    }
    w.write_field_hdr(&mut last, 2, CompactType::List);
    w.write_list_header(CompactType::I32, summary.geospatial_types.len());
    for &code in &summary.geospatial_types {
        w.write_i32(code);
    }
    w.write_stop();
}

struct WrittenChunk {
    leaf: usize,
    codec: CompressionCodec,
    num_values: i64,
    total_uncompressed_size: i64,
    total_compressed_size: i64,
    data_page_offset: i64,
    stats: PageStats,
}

struct WrittenRowGroup {
    chunks: Vec<WrittenChunk>,
    total_byte_size: i64,
    num_rows: i64,
}

/// Write a spec-compliant Apache Parquet file into memory.
///
/// Fails with [`ParquetError::InvalidInput`] for zero columns or columns of unequal length.
pub fn write_parquet(columns: &[Column], options: &WriterOptions) -> Result<Vec<u8>, ParquetError> {
    write_columns(&columns.iter().collect::<Vec<_>>(), options, None)
}

fn write_columns(
    columns: &[&Column],
    options: &WriterOptions,
    native: Option<&NativeColumn>,
) -> Result<Vec<u8>, ParquetError> {
    if options.row_group_size == 0 {
        return Err(ParquetError::InvalidInput(
            "WriterOptions::row_group_size must be > 0".into(),
        ));
    }
    let Some(first) = columns.first() else {
        return Err(ParquetError::InvalidInput(
            "cannot write Parquet file with zero columns".into(),
        ));
    };
    let num_rows = first.data.len();
    for col in columns.iter().skip(1) {
        if col.data.len() != num_rows {
            return Err(ParquetError::InvalidInput(format!(
                "column {:?} length {} != expected {num_rows}",
                col.name,
                col.data.len()
            )));
        }
    }

    // Flatten logical columns into Parquet leaf descriptors.
    let mut leaves: Vec<LeafSpec> = Vec::new();
    for (idx, col) in columns.iter().enumerate() {
        if matches!(&col.data, ColumnData::Bbox(_)) {
            for field in ["xmin", "ymin", "xmax", "ymax"] {
                leaves.push(LeafSpec {
                    path: vec![col.name.clone(), field.to_string()],
                    physical_type: PhysicalType::Double,
                    repetition: Repetition::Required,
                    logical_type: None,
                    converted_type: None,
                });
            }
        } else {
            let (physical_type, logical_type, converted_type) = match &col.data {
                ColumnData::Bool(_) => (PhysicalType::Boolean, None, None),
                ColumnData::Int32(_) => (PhysicalType::Int32, None, None),
                ColumnData::Int64(_) => (PhysicalType::Int64, None, None),
                ColumnData::Float(_) => (PhysicalType::Float, None, None),
                ColumnData::Double(_) => (PhysicalType::Double, None, None),
                ColumnData::Utf8(_) => {
                    (PhysicalType::ByteArray, Some(LogicalType::String), Some(0))
                }
                ColumnData::Binary(_) | ColumnData::Bbox(_) => {
                    (PhysicalType::ByteArray, None, None)
                }
            };
            leaves.push(LeafSpec {
                path: vec![col.name.clone()],
                physical_type,
                repetition: if col.data.is_optional() {
                    Repetition::Optional
                } else {
                    Repetition::Required
                },
                logical_type: native
                    .filter(|n| n.column == idx)
                    .map(|n| n.annotation.clone())
                    .or(logical_type),
                converted_type,
            });
        }
    }

    let mut file = Vec::from(*PARQUET_MAGIC);
    let rg_size = options.row_group_size;
    let mut row_groups = Vec::new();

    if num_rows > 0 {
        let mut start = 0usize;
        while start < num_rows {
            let end = start.saturating_add(rg_size).min(num_rows);
            let rg_rows = end - start;
            let mut chunks = Vec::with_capacity(leaves.len());
            let mut rg_uncomp_bytes = 0i64;
            let mut leaf_idx = 0usize;

            for col in columns {
                match &col.data {
                    ColumnData::Bbox(boxes) => {
                        for comp in 0..4 {
                            let view = boxes[start..end].iter().map(|b| Some(&b[comp]));
                            let mut sink = ChunkSink {
                                file: &mut file,
                                leaf: leaf_idx,
                                nullable: false,
                                ordered: true,
                                options,
                            };
                            let chunk = write_float_chunk(&mut sink, view)?;
                            rg_uncomp_bytes += chunk.total_uncompressed_size;
                            chunks.push(chunk);
                            leaf_idx += 1;
                        }
                    }
                    other => {
                        let chunk = write_scalar_chunk(
                            &mut file,
                            leaf_idx,
                            other,
                            start..end,
                            options,
                            !leaves[leaf_idx].is_native_geo(),
                        )?;
                        rg_uncomp_bytes += chunk.total_uncompressed_size;
                        chunks.push(chunk);
                        leaf_idx += 1;
                    }
                }
            }

            row_groups.push(WrittenRowGroup {
                chunks,
                total_byte_size: rg_uncomp_bytes,
                num_rows: rg_rows as i64,
            });
            start = end;
        }
    }

    let footer = encode_file_metadata(
        columns,
        &leaves,
        &row_groups,
        num_rows as i64,
        options,
        native,
    );
    file.extend_from_slice(&footer);
    file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    file.extend_from_slice(PARQUET_MAGIC);
    Ok(file)
}

/// Encode a Parquet DataPage v1 header, enforcing the reader's page limits.
fn data_page_v1_header(
    uncompressed_len: usize,
    compressed_len: usize,
    num_values: usize,
    encoding: Encoding,
) -> Result<Vec<u8>, ParquetError> {
    use parqour::limits::{MAX_PAGE_VALUES, MAX_UNCOMPRESSED_PAGE_BYTES};
    if num_values > MAX_PAGE_VALUES {
        return Err(ParquetError::LimitExceeded(format!(
            "page holds {num_values} values, above the {MAX_PAGE_VALUES} cap; \
             lower WriterOptions::row_group_size"
        )));
    }
    if uncompressed_len > MAX_UNCOMPRESSED_PAGE_BYTES {
        return Err(ParquetError::LimitExceeded(format!(
            "page uncompressed size {uncompressed_len} exceeds the \
             {MAX_UNCOMPRESSED_PAGE_BYTES} byte cap; lower WriterOptions::row_group_size"
        )));
    }
    let to_i32 = |what: &str, n: usize| {
        i32::try_from(n)
            .map_err(|_| ParquetError::InvalidInput(format!("page {what} {n} exceeds i32")))
    };
    let uncompressed_i32 = to_i32("uncompressed size", uncompressed_len)?;
    let compressed_i32 = to_i32("compressed size", compressed_len)?;
    let num_values_i32 = to_i32("value count", num_values)?;
    let mut hdr = CompactWriter::new();
    let mut last = 0i16;
    hdr.write_i32_field(&mut last, 1, 0); // PageType::DATA_PAGE
    hdr.write_i32_field(&mut last, 2, uncompressed_i32);
    hdr.write_i32_field(&mut last, 3, compressed_i32);
    hdr.write_field_hdr(&mut last, 5, CompactType::Struct); // data_page_header
    let mut dh = 0i16;
    hdr.write_i32_field(&mut dh, 1, num_values_i32);
    hdr.write_i32_field(&mut dh, 2, i32::from(encoding));
    hdr.write_i32_field(&mut dh, 3, i32::from(Encoding::Rle));
    hdr.write_i32_field(&mut dh, 4, i32::from(Encoding::Rle));
    hdr.write_stop();
    hdr.write_stop();

    Ok(hdr.buf)
}

/// Write RLE/bit-packed hybrid definition levels (`bit_width = 1`) prefixed by `u32_le` byte length.
fn encode_def_levels_bitwidth1(present: impl Iterator<Item = bool>, out: &mut Vec<u8>) {
    let prefix = out.len();
    out.extend_from_slice(&[0; 4]);
    let mut present = present.peekable();
    while let Some(val) = present.next() {
        let mut run = 1u64;
        while present.next_if_eq(&val).is_some() {
            run += 1;
        }
        super::pages::encode_uleb128(run << 1, out);
        out.push(u8::from(val));
    }
    let len = (out.len() - prefix - 4) as u32;
    out[prefix..prefix + 4].copy_from_slice(&len.to_le_bytes());
}

enum PageBounds<T> {
    Empty,
    Bounds(T, T),
    Suppressed,
}

impl<T: Copy> PageBounds<T> {
    fn observe(&mut self, v: T, min: impl FnOnce(T, T) -> T, max: impl FnOnce(T, T) -> T) {
        *self = match *self {
            Self::Empty => Self::Bounds(v, v),
            Self::Bounds(lo, hi) => Self::Bounds(min(lo, v), max(hi, v)),
            Self::Suppressed => return,
        };
    }

    fn observe_ord(&mut self, v: T)
    where
        T: Ord,
    {
        self.observe(v, Ord::min, Ord::max);
    }

    /// Serialize `(min, max)`; the closure's flag is `true` for the maximum.
    fn encode(self, bytes: impl Fn(T, bool) -> Vec<u8>) -> Option<(Vec<u8>, Vec<u8>)> {
        match self {
            Self::Bounds(lo, hi) => Some((bytes(lo, false), bytes(hi, true))),
            _ => None,
        }
    }
}

struct PageStats {
    null_count: i64,
    nan_count: Option<i64>,
    bounds: Option<(Vec<u8>, Vec<u8>)>,
}

fn emit_data_page(
    file: &mut Vec<u8>,
    leaf: usize,
    num_values: usize,
    raw_page: &[u8],
    options: &WriterOptions,
    stats: PageStats,
) -> Result<WrittenChunk, ParquetError> {
    let data_page_offset = file.len() as i64;
    let codec = options.compression;
    let compressed;
    let payload = if codec == CompressionCodec::Uncompressed {
        raw_page
    } else {
        compressed = super::codecs::compress(raw_page, codec);
        &compressed
    };
    let header = data_page_v1_header(raw_page.len(), payload.len(), num_values, Encoding::Plain)?;
    let hdr_len = header.len();
    let total_comp = hdr_len + payload.len();
    file.reserve(total_comp);
    file.extend_from_slice(&header);
    file.extend_from_slice(payload);

    Ok(WrittenChunk {
        leaf,
        codec,
        num_values: num_values as i64,
        total_uncompressed_size: (hdr_len + raw_page.len()) as i64,
        total_compressed_size: total_comp as i64,
        data_page_offset,
        stats,
    })
}

struct ChunkSink<'a> {
    file: &'a mut Vec<u8>,
    leaf: usize,
    nullable: bool,
    options: &'a WriterOptions,
    ordered: bool,
}

impl ChunkSink<'_> {
    fn write_values<'a, T: 'a, B: Copy, S>(
        &mut self,
        values: impl ExactSizeIterator<Item = Option<&'a T>> + Clone,
        mut state: S,
        mut on_value: impl FnMut(&'a T, &mut S, &mut Vec<u8>, &mut PageBounds<B>),
        finish: impl FnOnce(S, &mut Vec<u8>) -> Option<i64>,
        encode_bound: impl Fn(B, bool) -> Vec<u8>,
    ) -> Result<WrittenChunk, ParquetError> {
        let mut raw = Vec::new();
        let mut null_count = 0i64;
        let mut bounds = if self.ordered {
            PageBounds::Empty
        } else {
            PageBounds::Suppressed
        };
        if self.nullable {
            encode_def_levels_bitwidth1(values.clone().map(|v| v.is_some()), &mut raw);
        }
        let num_values = values.len();
        for opt in values {
            match opt {
                Some(v) => on_value(v, &mut state, &mut raw, &mut bounds),
                None => null_count += 1,
            }
        }
        let nan_count = finish(state, &mut raw);
        emit_data_page(
            self.file,
            self.leaf,
            num_values,
            &raw,
            self.options,
            PageStats {
                null_count,
                nan_count,
                bounds: bounds.encode(encode_bound),
            },
        )
    }
}

trait FloatChunk: Copy {
    fn push_le(self, out: &mut Vec<u8>);
    /// Little-endian bytes of a statistics bound, canonicalizing zero per `parquet.thrift`:
    /// a zero minimum is written as `-0.0` and a zero maximum as `+0.0`.
    fn bound_le_vec(self, is_max: bool) -> Vec<u8>;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
}

impl FloatChunk for f32 {
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn bound_le_vec(self, is_max: bool) -> Vec<u8> {
        let v = if self == 0.0 {
            if is_max { 0.0 } else { -0.0 }
        } else {
            self
        };
        v.to_le_bytes().to_vec()
    }
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
    fn min(self, other: Self) -> Self {
        f32::min(self, other)
    }
    fn max(self, other: Self) -> Self {
        f32::max(self, other)
    }
}

impl FloatChunk for f64 {
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn bound_le_vec(self, is_max: bool) -> Vec<u8> {
        let v = if self == 0.0 {
            if is_max { 0.0 } else { -0.0 }
        } else {
            self
        };
        v.to_le_bytes().to_vec()
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
    fn min(self, other: Self) -> Self {
        f64::min(self, other)
    }
    fn max(self, other: Self) -> Self {
        f64::max(self, other)
    }
}

fn write_int_chunk<'a, T: Copy + Ord + 'a, const N: usize>(
    sink: &mut ChunkSink<'_>,
    values: impl ExactSizeIterator<Item = Option<&'a T>> + Clone,
    to_le: fn(T) -> [u8; N],
) -> Result<WrittenChunk, ParquetError> {
    sink.write_values(
        values,
        (),
        |&v, (), raw, bounds| {
            raw.extend_from_slice(&to_le(v));
            bounds.observe_ord(v);
        },
        |(), _| None,
        |v, _| to_le(v).to_vec(),
    )
}

fn write_float_chunk<'a, T: FloatChunk + 'a>(
    sink: &mut ChunkSink<'_>,
    values: impl ExactSizeIterator<Item = Option<&'a T>> + Clone,
) -> Result<WrittenChunk, ParquetError> {
    sink.write_values(
        values,
        0i64,
        |&v, nan_count, raw, bounds| {
            v.push_le(raw);
            if v.is_finite() {
                bounds.observe(v, T::min, T::max);
            } else {
                if v.is_nan() {
                    *nan_count += 1;
                }
                *bounds = PageBounds::Suppressed;
            }
        },
        |nan_count, _| Some(nan_count),
        T::bound_le_vec,
    )
}

fn write_bytes_chunk<'a, T: AsRef<[u8]> + 'a>(
    sink: &mut ChunkSink<'_>,
    values: impl ExactSizeIterator<Item = Option<&'a T>> + Clone,
) -> Result<WrittenChunk, ParquetError> {
    sink.write_values(
        values,
        (),
        |v, (), raw, bounds| {
            let b = v.as_ref();
            raw.extend_from_slice(&(b.len() as u32).to_le_bytes());
            raw.extend_from_slice(b);
            bounds.observe_ord(b);
        },
        |(), _| None,
        |b: &[u8], _| b.to_vec(),
    )
}

fn write_scalar_chunk(
    file: &mut Vec<u8>,
    leaf: usize,
    data: &ColumnData,
    range: std::ops::Range<usize>,
    options: &WriterOptions,
    ordered: bool,
) -> Result<WrittenChunk, ParquetError> {
    let mut sink = ChunkSink {
        ordered,
        file,
        leaf,
        nullable: data.is_optional(),
        options,
    };
    match data {
        ColumnData::Bool(vals) => sink.write_values(
            vals.view(range),
            (0usize, 0u8),
            |&b, (bit_idx, cur_byte), raw, bounds| {
                if b {
                    *cur_byte |= 1u8 << (*bit_idx & 7);
                }
                *bit_idx += 1;
                if (*bit_idx & 7) == 0 {
                    raw.push(*cur_byte);
                    *cur_byte = 0;
                }
                bounds.observe_ord(b);
            },
            |(bit_idx, cur_byte), raw| {
                if (bit_idx & 7) != 0 {
                    raw.push(cur_byte);
                }
                None
            },
            |b, _| vec![u8::from(b)],
        ),
        ColumnData::Int32(vals) => write_int_chunk(&mut sink, vals.view(range), i32::to_le_bytes),
        ColumnData::Int64(vals) => write_int_chunk(&mut sink, vals.view(range), i64::to_le_bytes),
        ColumnData::Float(vals) => write_float_chunk(&mut sink, vals.view(range)),
        ColumnData::Double(vals) => write_float_chunk(&mut sink, vals.view(range)),
        ColumnData::Utf8(vals) => write_bytes_chunk(&mut sink, vals.view(range)),
        ColumnData::Binary(vals) => write_bytes_chunk(&mut sink, vals.view(range)),
        ColumnData::Bbox(_) => Err(ParquetError::InvalidInput(
            "bbox struct columns are written leaf by leaf".into(),
        )),
    }
}

fn encode_file_metadata(
    columns: &[&Column],
    leaves: &[LeafSpec],
    row_groups: &[WrittenRowGroup],
    num_rows: i64,
    options: &WriterOptions,
    native: Option<&NativeColumn>,
) -> Vec<u8> {
    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2); // version = 2

    // Count total SchemaElements: 1 root + each scalar column (1) + each BboxStruct (1 group + 4 leaves).
    let schema_count = 1 + columns
        .iter()
        .map(|c| match c.data {
            ColumnData::Bbox(_) => 5,
            _ => 1,
        })
        .sum::<usize>();

    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, schema_count);

    // Root schema element
    let mut sl = 0i16;
    fmd.write_str_field(&mut sl, 4, "schema");
    fmd.write_i32_field(&mut sl, 5, columns.len() as i32);
    fmd.write_stop();

    // Emit schema elements matching `leaves` order.
    let mut leaf_cursor = 0usize;
    for col in columns {
        match &col.data {
            ColumnData::Bbox(_) => {
                // Group element
                let mut sl = 0i16;
                fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
                fmd.write_str_field(&mut sl, 4, &col.name);
                fmd.write_i32_field(&mut sl, 5, 4);
                fmd.write_stop();
                for _ in 0..4 {
                    write_leaf_schema_element(&mut fmd, &leaves[leaf_cursor]);
                    leaf_cursor += 1;
                }
            }
            _ => {
                write_leaf_schema_element(&mut fmd, &leaves[leaf_cursor]);
                leaf_cursor += 1;
            }
        }
    }

    // Field 3: num_rows
    fmd.write_i64_field(&mut fl, 3, num_rows);

    // Field 4: row_groups
    fmd.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd.write_list_header(CompactType::Struct, row_groups.len());
    for (index, rg) in row_groups.iter().enumerate() {
        let mut rl = 0i16;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rg.chunks.len());
        for ch in &rg.chunks {
            let leaf = &leaves[ch.leaf];
            let mut cc = 0i16;
            // `file_offset` is only meaningful for external `file_path` chunks; metadata is inline.
            fmd.write_i64_field(&mut cc, 2, 0);
            fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
            let mut cm = 0i16;
            fmd.write_i32_field(&mut cm, 1, i32::from(leaf.physical_type));
            // encodings: [PLAIN, RLE]
            fmd.write_field_hdr(&mut cm, 2, CompactType::List);
            fmd.write_list_header(CompactType::I32, 2);
            fmd.write_i32(i32::from(Encoding::Plain));
            fmd.write_i32(i32::from(Encoding::Rle));
            // path_in_schema
            fmd.write_field_hdr(&mut cm, 3, CompactType::List);
            fmd.write_list_header(CompactType::Binary, leaf.path.len());
            for seg in &leaf.path {
                fmd.write_binary(seg.as_bytes());
            }
            fmd.write_i32_field(&mut cm, 4, i32::from(ch.codec));
            fmd.write_i64_field(&mut cm, 5, ch.num_values);
            fmd.write_i64_field(&mut cm, 6, ch.total_uncompressed_size);
            fmd.write_i64_field(&mut cm, 7, ch.total_compressed_size);
            fmd.write_i64_field(&mut cm, 9, ch.data_page_offset);
            // Field 12: statistics
            fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
            let mut st = 0i16;
            fmd.write_i64_field(&mut st, 3, ch.stats.null_count);
            if let Some((min_b, max_b)) = &ch.stats.bounds {
                fmd.write_binary_field(&mut st, 5, max_b);
                fmd.write_binary_field(&mut st, 6, min_b);
                fmd.write_bool_field(&mut st, 7, true);
                fmd.write_bool_field(&mut st, 8, true);
            }
            if let Some(nc) = ch.stats.nan_count {
                fmd.write_i64_field(&mut st, 9, nc);
            }
            fmd.write_stop(); // Statistics
            if leaf.is_native_geo()
                && let Some(n) = native
            {
                fmd.write_field_hdr(&mut cm, 17, CompactType::Struct);
                write_geospatial_statistics(&mut fmd, &n.groups[index]);
            }
            fmd.write_stop(); // ColumnMetaData
            fmd.write_stop(); // ColumnChunk
        }
        fmd.write_i64_field(&mut rl, 2, rg.total_byte_size);
        fmd.write_i64_field(&mut rl, 3, rg.num_rows);
        fmd.write_stop(); // RowGroup
    }

    // Field 5: key_value_metadata
    if !options.key_value_metadata.is_empty() {
        fmd.write_field_hdr(&mut fl, 5, CompactType::List);
        fmd.write_list_header(CompactType::Struct, options.key_value_metadata.len());
        for (k, v) in &options.key_value_metadata {
            let mut kl = 0i16;
            fmd.write_str_field(&mut kl, 1, k);
            fmd.write_str_field(&mut kl, 2, v);
            fmd.write_stop();
        }
    }

    // Field 6: created_by
    fmd.write_str_field(&mut fl, 6, "parqour");

    // Field 7: native geometry leaves have undefined order.
    fmd.write_field_hdr(&mut fl, 7, CompactType::List);
    fmd.write_list_header(CompactType::Struct, leaves.len());
    for leaf in leaves {
        if !leaf.is_native_geo() {
            let mut co = 0i16;
            fmd.write_field_hdr(&mut co, 1, CompactType::Struct); // TYPE_ORDER
            fmd.write_stop();
        }
        fmd.write_stop();
    }

    fmd.write_stop();
    fmd.buf
}

fn write_leaf_schema_element(fmd: &mut CompactWriter, leaf: &LeafSpec) {
    let mut sl = 0i16;
    fmd.write_i32_field(&mut sl, 1, i32::from(leaf.physical_type));
    fmd.write_i32_field(&mut sl, 3, leaf.repetition as i32);
    let leaf_name = leaf.path.last().map(String::as_str).unwrap_or("");
    fmd.write_str_field(&mut sl, 4, leaf_name);
    if let Some(ct) = leaf.converted_type {
        fmd.write_i32_field(&mut sl, 6, ct);
    }
    if let Some(annotation) = &leaf.logical_type {
        let (id, crs, algorithm) = match annotation {
            LogicalType::String => (1, None, None),
            LogicalType::Geometry { crs } => (17, crs.as_deref(), None),
            LogicalType::Geography { crs, algorithm } => (18, crs.as_deref(), *algorithm),
            _ => unreachable!("unsupported writer logical type"),
        };
        fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
        let mut lt = 0i16;
        fmd.write_field_hdr(&mut lt, id, CompactType::Struct);
        let mut nested = 0;
        if let Some(crs) = crs {
            fmd.write_str_field(&mut nested, 1, crs);
        }
        if let Some(a) = algorithm {
            fmd.write_i32_field(&mut nested, 2, a.into());
        }
        fmd.write_stop();
        fmd.write_stop();
    }
    fmd.write_stop();
}
