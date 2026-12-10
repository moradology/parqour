//! Pure-Rust, zero-Arrow Apache Parquet & GeoParquet v1.1 writer.
//!
//! Emits spec-compliant Parquet files (`PAR1` magic, `DataPage` v1 with `PLAIN` values and
//! `RLE` definition levels, any enabled compression codec, v2 `min_value`/`max_value`
//! statistics with `ColumnOrder::TypeDefinedOrder`, nested `bbox` structs, and GeoParquet v1.1
//! `"geo"` JSON metadata).

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use crate::ParquetError;
use crate::compact::{CompactType, CompactWriter};
use crate::metadata::{
    CompressionCodec, Encoding, LogicalType, PARQUET_MAGIC, PhysicalType, Repetition,
};

/// Options controlling Parquet file generation.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct WriterOptions {
    /// Page compression codec (defaults to [`CompressionCodec::Snappy`]). A codec whose Cargo
    /// feature is disabled fails with [`crate::Unsupported::FeatureDisabled`]. `Zstd` always
    /// uses the pure-Rust encoder's fastest level.
    pub compression: CompressionCodec,
    /// Maximum rows per row group (defaults to 65 536).
    pub row_group_size: NonZeroUsize,
    /// Extra footer key-value metadata entries.
    pub key_value_metadata: BTreeMap<String, String>,
}

impl Default for WriterOptions {
    fn default() -> Self {
        Self {
            compression: CompressionCodec::Snappy,
            row_group_size: NonZeroUsize::new(65_536).unwrap_or(NonZeroUsize::MIN),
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

    /// Set [`Self::row_group_size`].
    pub fn with_row_group_size(mut self, rows: NonZeroUsize) -> Self {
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

    fn view(&self, rows: std::ops::Range<usize>) -> Vec<Option<&T>> {
        match self {
            Self::Required(v) => v[rows].iter().map(Some).collect(),
            Self::Optional(v) => v[rows].iter().map(Option::as_ref).collect(),
        }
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

    /// Top-level column name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Column values.
    pub fn data(&self) -> &ColumnData {
        &self.data
    }
}

/// GeoParquet v1.1 `"geo"` metadata attached to the footer `key_value_metadata["geo"]`.
#[cfg(feature = "geoparquet")]
#[cfg_attr(docsrs, doc(cfg(feature = "geoparquet")))]
#[derive(Debug, Clone)]
pub struct GeoParquetV11Spec {
    /// Name of the primary geometry column (default `"geometry"`).
    pub primary_column: String,
    /// Geometry types written to `geometry_types` (default `["Polygon"]`).
    pub geometry_types: Vec<String>,
    /// Overall `[xmin, ymin, xmax, ymax]` bounds, in the column's CRS.
    pub bbox: Option<[f64; 4]>,
    /// Name of the nested `bbox` struct column (default `"bbox"`), if present.
    pub bbox_column: Option<String>,
    /// CRS: [`GeoCrsState::DefaultCrs84`] omits `"crs"`, [`GeoCrsState::Unknown`] writes
    /// `"crs": null`, and [`GeoCrsState::Declared`] writes the declaration.
    ///
    /// [`GeoCrsState::DefaultCrs84`]: crate::geoparquet::GeoCrsState::DefaultCrs84
    /// [`GeoCrsState::Unknown`]: crate::geoparquet::GeoCrsState::Unknown
    /// [`GeoCrsState::Declared`]: crate::geoparquet::GeoCrsState::Declared
    pub crs: crate::geoparquet::GeoCrsState,
}

#[cfg(feature = "geoparquet")]
impl Default for GeoParquetV11Spec {
    fn default() -> Self {
        Self {
            primary_column: "geometry".to_string(),
            geometry_types: vec!["Polygon".to_string()],
            bbox: None,
            bbox_column: Some("bbox".to_string()),
            crs: crate::geoparquet::GeoCrsState::DefaultCrs84,
        }
    }
}

#[cfg(feature = "geoparquet")]
impl GeoParquetV11Spec {
    /// Serialize the GeoParquet v1.1 `"geo"` metadata JSON string.
    pub fn to_json_string(&self) -> String {
        use crate::geoparquet::GeoCrsState;
        use serde_json::{Value, json};

        let mut col = serde_json::Map::new();
        col.insert("encoding".to_string(), Value::String("WKB".to_string()));
        col.insert("geometry_types".to_string(), json!(self.geometry_types));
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
        json!({
            "version": "1.1.0",
            "primary_column": self.primary_column,
            "columns": Value::Object(cols),
        })
        .to_string()
    }
}

pub use crate::wkb::{
    encode_wkb_bbox_polygon, encode_wkb_multipolygon, encode_wkb_point, encode_wkb_polygon,
};

/// Write a GeoParquet v1.1 file with `"geo"` metadata populated from `geo`.
#[cfg(feature = "geoparquet")]
#[cfg_attr(docsrs, doc(cfg(feature = "geoparquet")))]
pub fn write_geoparquet(
    columns: &[Column],
    geo: &GeoParquetV11Spec,
    options: WriterOptions,
) -> Result<Vec<u8>, ParquetError> {
    write_parquet(
        columns,
        &options.with_key_value("geo", geo.to_json_string()),
    )
}

struct LeafSpec {
    path: Vec<String>,
    physical_type: PhysicalType,
    repetition: Repetition,
    logical_type: Option<LogicalType>,
    converted_type: Option<i32>,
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
    let Some(first) = columns.first() else {
        return Err(ParquetError::invalid(
            "cannot write Parquet file with zero columns".into(),
        ));
    };
    let num_rows = first.data.len();
    for col in columns.iter().skip(1) {
        if col.data.len() != num_rows {
            return Err(ParquetError::invalid(format!(
                "column {:?} length {} != expected {num_rows}",
                col.name,
                col.data.len()
            )));
        }
    }

    // Flatten logical columns into Parquet leaf descriptors.
    let mut leaves: Vec<LeafSpec> = Vec::new();
    for col in columns {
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
                logical_type,
                converted_type,
            });
        }
    }

    let mut file = Vec::from(*PARQUET_MAGIC);
    let rg_size = options.row_group_size.get();
    let mut row_groups = Vec::new();

    if num_rows > 0 {
        let mut start = 0usize;
        while start < num_rows {
            let end = (start + rg_size).min(num_rows);
            let rg_rows = end - start;
            let mut chunks = Vec::with_capacity(leaves.len());
            let mut rg_uncomp_bytes = 0i64;
            let mut leaf_idx = 0usize;

            for col in columns {
                match &col.data {
                    ColumnData::Bbox(boxes) => {
                        for comp in 0..4 {
                            let slice: Vec<f64> =
                                boxes[start..end].iter().map(|b| b[comp]).collect();
                            let view: Vec<Option<&f64>> = slice.iter().map(Some).collect();
                            let mut sink = ChunkSink {
                                file: &mut file,
                                leaf: leaf_idx,
                                nullable: false,
                                options,
                            };
                            let chunk = write_float_chunk(&mut sink, &view)?;
                            rg_uncomp_bytes += chunk.total_uncompressed_size;
                            chunks.push(chunk);
                            leaf_idx += 1;
                        }
                    }
                    other => {
                        let chunk =
                            write_scalar_chunk(&mut file, leaf_idx, other, start..end, options)?;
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

    let footer = encode_file_metadata(columns, &leaves, &row_groups, num_rows as i64, options);
    file.extend_from_slice(&footer);
    file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    file.extend_from_slice(PARQUET_MAGIC);
    Ok(file)
}

/// Encode a Parquet `DataPage` v1 header + already-compressed payload.
///
/// Returns `(page_bytes, uncompressed_payload_len, total_page_len)`.
pub(crate) fn wrap_data_page_v1(
    uncompressed_len: usize,
    compressed_payload: &[u8],
    num_values: usize,
    encoding: Encoding,
) -> (Vec<u8>, usize, usize) {
    let mut hdr = CompactWriter::new();
    let mut last = 0i16;
    hdr.write_i32_field(&mut last, 1, 0); // PageType::DATA_PAGE
    hdr.write_i32_field(&mut last, 2, uncompressed_len as i32);
    hdr.write_i32_field(&mut last, 3, compressed_payload.len() as i32);
    hdr.write_field_hdr(&mut last, 5, CompactType::Struct); // data_page_header
    let mut dh = 0i16;
    hdr.write_i32_field(&mut dh, 1, num_values as i32);
    hdr.write_i32_field(&mut dh, 2, encoding as i32);
    hdr.write_i32_field(&mut dh, 3, Encoding::Rle as i32);
    hdr.write_i32_field(&mut dh, 4, Encoding::Rle as i32);
    hdr.write_stop();
    hdr.write_stop();

    let mut out = hdr.buf;
    out.extend_from_slice(compressed_payload);
    let total_len = out.len();
    (out, uncompressed_len, total_len)
}

/// Write RLE/bit-packed hybrid definition levels (`bit_width = 1`) prefixed by `u32_le` byte length.
fn encode_def_levels_bitwidth1(present: &[bool], out: &mut Vec<u8>) {
    let mut rle = Vec::new();
    let mut i = 0usize;
    while i < present.len() {
        let val = present[i];
        let mut run = 1usize;
        while i + run < present.len() && present[i + run] == val {
            run += 1;
        }
        // RLE run header: (run << 1) | 0, encoded as unsigned LEB128 varint, followed by 1-byte value.
        crate::varint::encode_varint_u64((run as u64) << 1, &mut rle);
        rle.push(u8::from(val));
        i += run;
    }
    out.extend_from_slice(&(rle.len() as u32).to_le_bytes());
    out.extend_from_slice(&rle);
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

    fn encode(self, bytes: impl Fn(T) -> Vec<u8>) -> Option<(Vec<u8>, Vec<u8>)> {
        match self {
            Self::Bounds(lo, hi) => Some((bytes(lo), bytes(hi))),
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
    let comp = crate::codec::compress(raw_page, codec)?;
    let (page, _, total_comp) =
        wrap_data_page_v1(raw_page.len(), &comp, num_values, Encoding::Plain);
    let hdr_len = total_comp - comp.len();
    file.extend_from_slice(&page);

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

fn encode_nullable_def_levels<T>(values: &[Option<&T>], nullable: bool, raw: &mut Vec<u8>) {
    if nullable {
        let present: Vec<bool> = values.iter().map(Option::is_some).collect();
        encode_def_levels_bitwidth1(&present, raw);
    }
}

struct ChunkSink<'a> {
    file: &'a mut Vec<u8>,
    leaf: usize,
    nullable: bool,
    options: &'a WriterOptions,
}

impl ChunkSink<'_> {
    fn write_values<'a, T, B: Copy, S>(
        &mut self,
        values: &[Option<&'a T>],
        mut state: S,
        mut on_value: impl FnMut(&'a T, &mut S, &mut Vec<u8>, &mut PageBounds<B>),
        finish: impl FnOnce(S, &mut Vec<u8>) -> Option<i64>,
        encode_bound: impl Fn(B) -> Vec<u8>,
    ) -> Result<WrittenChunk, ParquetError> {
        let mut raw = Vec::new();
        let mut null_count = 0i64;
        let mut bounds = PageBounds::Empty;
        encode_nullable_def_levels(values, self.nullable, &mut raw);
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
            values.len(),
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
    fn to_le_vec(self) -> Vec<u8>;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
}

impl FloatChunk for f32 {
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn to_le_vec(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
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
    fn to_le_vec(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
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

fn write_int_chunk<T: Copy + Ord, const N: usize>(
    sink: &mut ChunkSink<'_>,
    values: &[Option<&T>],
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
        |v| to_le(v).to_vec(),
    )
}

fn write_float_chunk<T: FloatChunk>(
    sink: &mut ChunkSink<'_>,
    values: &[Option<&T>],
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
        T::to_le_vec,
    )
}

fn write_bytes_chunk<T: AsRef<[u8]>>(
    sink: &mut ChunkSink<'_>,
    values: &[Option<&T>],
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
        |b: &[u8]| b.to_vec(),
    )
}

fn write_scalar_chunk(
    file: &mut Vec<u8>,
    leaf: usize,
    data: &ColumnData,
    range: std::ops::Range<usize>,
    options: &WriterOptions,
) -> Result<WrittenChunk, ParquetError> {
    let mut sink = ChunkSink {
        file,
        leaf,
        nullable: data.is_optional(),
        options,
    };
    match data {
        ColumnData::Bool(vals) => sink.write_values(
            &vals.view(range),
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
            |b| vec![u8::from(b)],
        ),
        ColumnData::Int32(vals) => write_int_chunk(&mut sink, &vals.view(range), i32::to_le_bytes),
        ColumnData::Int64(vals) => write_int_chunk(&mut sink, &vals.view(range), i64::to_le_bytes),
        ColumnData::Float(vals) => write_float_chunk(&mut sink, &vals.view(range)),
        ColumnData::Double(vals) => write_float_chunk(&mut sink, &vals.view(range)),
        ColumnData::Utf8(vals) => write_bytes_chunk(&mut sink, &vals.view(range)),
        ColumnData::Binary(vals) => write_bytes_chunk(&mut sink, &vals.view(range)),
        ColumnData::Bbox(_) => Err(ParquetError::invalid(
            "bbox struct columns are written leaf by leaf".into(),
        )),
    }
}

fn encode_file_metadata(
    columns: &[Column],
    leaves: &[LeafSpec],
    row_groups: &[WrittenRowGroup],
    num_rows: i64,
    options: &WriterOptions,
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
    for rg in row_groups {
        let mut rl = 0i16;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rg.chunks.len());
        for ch in &rg.chunks {
            let leaf = &leaves[ch.leaf];
            let mut cc = 0i16;
            fmd.write_i64_field(&mut cc, 2, ch.data_page_offset);
            fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
            let mut cm = 0i16;
            fmd.write_i32_field(&mut cm, 1, leaf.physical_type as i32);
            // encodings: [PLAIN, RLE]
            fmd.write_field_hdr(&mut cm, 2, CompactType::List);
            fmd.write_list_header(CompactType::I32, 2);
            fmd.write_i32(Encoding::Plain as i32);
            fmd.write_i32(Encoding::Rle as i32);
            // path_in_schema
            fmd.write_field_hdr(&mut cm, 3, CompactType::List);
            fmd.write_list_header(CompactType::Binary, leaf.path.len());
            for seg in &leaf.path {
                fmd.write_binary(seg.as_bytes());
            }
            fmd.write_i32_field(&mut cm, 4, ch.codec as i32);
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
            }
            if let Some(nc) = ch.stats.nan_count {
                fmd.write_i64_field(&mut st, 9, nc);
            }
            fmd.write_stop(); // Statistics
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
    fmd.write_str_field(&mut fl, 6, "mini-parquet");

    // Field 7: column_orders (TypeDefinedOrder for every leaf so readers trust v2 min/max stats)
    fmd.write_field_hdr(&mut fl, 7, CompactType::List);
    fmd.write_list_header(CompactType::Struct, leaves.len());
    for _ in leaves {
        let mut co = 0i16;
        fmd.write_field_hdr(&mut co, 1, CompactType::Struct); // TYPE_ORDER
        fmd.write_stop();
        fmd.write_stop();
    }

    fmd.write_stop();
    fmd.buf
}

fn write_leaf_schema_element(fmd: &mut CompactWriter, leaf: &LeafSpec) {
    let mut sl = 0i16;
    fmd.write_i32_field(&mut sl, 1, leaf.physical_type as i32);
    fmd.write_i32_field(&mut sl, 3, leaf.repetition as i32);
    let leaf_name = leaf.path.last().map(String::as_str).unwrap_or("");
    fmd.write_str_field(&mut sl, 4, leaf_name);
    if let Some(ct) = leaf.converted_type {
        fmd.write_i32_field(&mut sl, 6, ct);
    }
    if let Some(LogicalType::String) = leaf.logical_type {
        fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
        let mut lt = 0i16;
        fmd.write_field_hdr(&mut lt, 1, CompactType::Struct); // STRING
        fmd.write_stop();
        fmd.write_stop();
    }
    fmd.write_stop();
}

#[cfg(test)]
mod tests;
