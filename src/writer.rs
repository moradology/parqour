//! Pure-Rust, zero-Arrow, `#![forbid(unsafe_code)]` Apache Parquet & GeoParquet v1.1 writer.
//!
//! Emits spec-compliant Parquet files (`PAR1` magic, `DataPage` v1 with `PLAIN` values and
//! `RLE` definition levels, Snappy / Zstd / Uncompressed compression, v2 `min_value`/`max_value`
//! statistics with `ColumnOrder::TypeDefinedOrder`, nested `bbox` struct, and GeoParquet v1.1
//! `"geo"` JSON metadata) using `mini-parquet`'s existing [`CompactWriter`].

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::ParquetError;
use crate::compact::{CompactType, CompactWriter};
use crate::metadata::{
    CompressionCodec, Encoding, LogicalType, PARQUET_MAGIC, PhysicalType, Repetition,
};

/// Options controlling Parquet file generation.
#[derive(Debug, Clone)]
pub struct ParquetWriterOptions {
    /// Page compression codec (defaults to [`CompressionCodec::Snappy`]).
    ///
    /// Codecs that require the optional `brotli` feature return
    /// [`ParquetError::Unsupported`] when those features are not enabled.
    pub compression: CompressionCodec,
    /// Zstandard compression level used when `compression == CompressionCodec::Zstd`.
    pub zstd_level: i32,
    /// Maximum rows per row group (defaults to 65 536).
    pub row_group_size: usize,
    /// Extra footer key-value metadata entries.
    pub key_value_metadata: BTreeMap<String, String>,
}

impl Default for ParquetWriterOptions {
    fn default() -> Self {
        Self {
            compression: CompressionCodec::Snappy,
            zstd_level: 3,
            row_group_size: 65_536,
            key_value_metadata: BTreeMap::new(),
        }
    }
}

/// Typed column payload for [`write_parquet`].
#[derive(Debug, Clone)]
pub enum WriteColumnData {
    /// `BOOLEAN` values.
    Bool(Vec<Option<bool>>),
    /// `INT32` values.
    Int32(Vec<Option<i32>>),
    /// `INT64` values.
    Int64(Vec<Option<i64>>),
    /// `FLOAT` values.
    Float32(Vec<Option<f32>>),
    /// `DOUBLE` values.
    Float64(Vec<Option<f64>>),
    /// `BYTE_ARRAY` values annotated as UTF-8 strings.
    Utf8(Vec<Option<String>>),
    /// Raw `BYTE_ARRAY` values (e.g. WKB geometries).
    Binary(Vec<Option<Vec<u8>>>),
    /// GeoParquet v1.1 nested `bbox` struct (`xmin`, `ymin`, `xmax`, `ymax` as `REQUIRED DOUBLE`).
    BboxStruct(Vec<[f64; 4]>),
}

impl WriteColumnData {
    /// Number of rows in this column.
    pub fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Int32(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::Float32(v) => v.len(),
            Self::Float64(v) => v.len(),
            Self::Utf8(v) => v.len(),
            Self::Binary(v) => v.len(),
            Self::BboxStruct(v) => v.len(),
        }
    }

    /// Returns `true` when the column has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Named column passed to [`write_parquet`].
#[derive(Debug, Clone)]
pub struct WriteColumn {
    /// Top-level column name.
    pub name: String,
    /// Column values.
    pub data: WriteColumnData,
    /// When `false`, the column is emitted as `REQUIRED` (fails if any element is `None`).
    /// Ignored for `BboxStruct`, which is always emitted as a `REQUIRED` struct of 4 `REQUIRED` doubles.
    pub nullable: bool,
}

impl WriteColumn {
    /// Create a `REQUIRED` (non-nullable) column.
    pub fn required(name: impl Into<String>, data: WriteColumnData) -> Self {
        Self {
            name: name.into(),
            data,
            nullable: false,
        }
    }

    /// Create an `OPTIONAL` (nullable) column.
    pub fn optional(name: impl Into<String>, data: WriteColumnData) -> Self {
        Self {
            name: name.into(),
            data,
            nullable: true,
        }
    }
}

/// GeoParquet v1.1 `"geo"` metadata specification attached to `key_value_metadata["geo"]`.
#[derive(Debug, Clone)]
pub struct GeoParquetV11Spec {
    /// Name of the primary geometry column (default `"geometry"`).
    pub primary_column: String,
    /// Geometry types written to `geometry_types` (default `["Polygon"]`).
    pub geometry_types: Vec<String>,
    /// Overall `[xmin, ymin, xmax, ymax]` bounds in CRS84/WGS84 (or `crs` if specified).
    pub bbox: Option<[f64; 4]>,
    /// Name of the nested `bbox` struct column (default `"bbox"`), if present.
    pub bbox_column: Option<String>,
    /// GeoParquet 1.1 `crs` value:
    /// - `None`: omit `"crs"` (default `OGC:CRS84` / WGS84 lon/lat)
    /// - `Some(Value::Null)`: write explicit `"crs": null` (unknown CRS)
    /// - `Some(Value::Object(_))` / `Some(Value::String(_))`: declared PROJJSON or CRS identifier
    pub crs: Option<Value>,
}

impl Default for GeoParquetV11Spec {
    fn default() -> Self {
        Self {
            primary_column: "geometry".to_string(),
            geometry_types: vec!["Polygon".to_string()],
            bbox: None,
            bbox_column: Some("bbox".to_string()),
            crs: None,
        }
    }
}

impl GeoParquetV11Spec {
    /// Serialize the GeoParquet v1.1 `"geo"` metadata JSON string.
    pub fn to_json_string(&self) -> String {
        let mut col = serde_json::Map::new();
        col.insert("encoding".to_string(), Value::String("WKB".to_string()));
        col.insert(
            "geometry_types".to_string(),
            Value::Array(
                self.geometry_types
                    .iter()
                    .map(|s| Value::String(s.clone()))
                    .collect(),
            ),
        );
        if let Some(bb) = self.bbox {
            col.insert("bbox".to_string(), json!([bb[0], bb[1], bb[2], bb[3]]));
        }
        if let Some(ref crs) = self.crs {
            col.insert("crs".to_string(), crs.clone());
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
        let root = json!({
            "version": "1.1.0",
            "primary_column": self.primary_column,
            "columns": Value::Object(cols),
        });
        root.to_string()
    }
}

pub use crate::wkb::{
    encode_wkb_bbox_polygon, encode_wkb_multipolygon, encode_wkb_point, encode_wkb_polygon,
};

/// Convenience helper: write a GeoParquet v1.1 file with `"geo"` metadata automatically populated.
pub fn write_geoparquet(
    columns: &[WriteColumn],
    geo: &GeoParquetV11Spec,
    mut options: ParquetWriterOptions,
) -> Result<Vec<u8>, ParquetError> {
    options
        .key_value_metadata
        .insert("geo".to_string(), geo.to_json_string());
    write_parquet(columns, &options)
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
pub fn write_parquet(
    columns: &[WriteColumn],
    options: &ParquetWriterOptions,
) -> Result<Vec<u8>, ParquetError> {
    if columns.is_empty() {
        return Err(ParquetError::Format(
            "cannot write Parquet file with zero columns".into(),
        ));
    }
    let num_rows = columns[0].data.len();
    for col in columns.iter().skip(1) {
        if col.data.len() != num_rows {
            return Err(ParquetError::Format(format!(
                "column {:?} length {} != expected {num_rows}",
                col.name,
                col.data.len()
            )));
        }
    }

    // Flatten logical columns into Parquet leaf descriptors.
    let mut leaves: Vec<LeafSpec> = Vec::new();
    for col in columns {
        if matches!(&col.data, WriteColumnData::BboxStruct(_)) {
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
                WriteColumnData::Bool(_) => (PhysicalType::Boolean, None, None),
                WriteColumnData::Int32(_) => (PhysicalType::Int32, None, None),
                WriteColumnData::Int64(_) => (PhysicalType::Int64, None, None),
                WriteColumnData::Float32(_) => (PhysicalType::Float, None, None),
                WriteColumnData::Float64(_) => (PhysicalType::Double, None, None),
                WriteColumnData::Utf8(_) => {
                    (PhysicalType::ByteArray, Some(LogicalType::String), Some(0))
                }
                WriteColumnData::Binary(_) => (PhysicalType::ByteArray, None, None),
                WriteColumnData::BboxStruct(_) => unreachable!(),
            };
            leaves.push(LeafSpec {
                path: vec![col.name.clone()],
                physical_type,
                repetition: rep_of(col.nullable),
                logical_type,
                converted_type,
            });
        }
    }

    let mut file = Vec::from(*PARQUET_MAGIC);
    let rg_size = options.row_group_size.max(1);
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
                    WriteColumnData::BboxStruct(boxes) => {
                        for comp in 0..4 {
                            let slice: Vec<Option<f64>> =
                                boxes[start..end].iter().map(|b| Some(b[comp])).collect();
                            let chunk =
                                write_f64_chunk(&mut file, leaf_idx, &slice, false, options)?;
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
                            col.nullable,
                            options,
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

    let footer = encode_file_metadata(columns, &leaves, &row_groups, num_rows as i64, options);
    file.extend_from_slice(&footer);
    file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    file.extend_from_slice(PARQUET_MAGIC);
    Ok(file)
}

#[inline]
fn rep_of(nullable: bool) -> Repetition {
    if nullable {
        Repetition::Optional
    } else {
        Repetition::Required
    }
}

/// Compress a raw Parquet page payload with `codec`.
///
/// Returns [`ParquetError::Unsupported`] if the requested codec is not available in this build.
pub fn compress_page(
    raw: &[u8],
    codec: CompressionCodec,
    zstd_level: i32,
) -> Result<Vec<u8>, ParquetError> {
    match codec {
        CompressionCodec::Uncompressed => Ok(raw.to_vec()),
        CompressionCodec::Snappy => snap::raw::Encoder::new()
            .compress_vec(raw)
            .map_err(|e| ParquetError::Codec(format!("snappy compress error: {e}"))),
        CompressionCodec::Gzip => crate::codec::gzip_compress(raw),
        CompressionCodec::Zstd => crate::codec::zstd_compress(raw, zstd_level),
        CompressionCodec::Brotli => crate::codec::brotli_compress(raw),
    }
}

/// Encode a Parquet `DataPage` v1 header + compressed payload from already-compressed bytes.
///
/// Returns `(page_bytes, uncompressed_payload_len, total_page_len)`.
pub fn wrap_data_page_v1(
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

/// Compress `raw_values` with `codec` and wrap into a Parquet `DataPage` v1.
///
/// Returns `(page_bytes, uncompressed_payload_len, total_page_len)`.
pub fn encode_data_page_v1(
    raw_values: &[u8],
    num_values: usize,
    encoding: Encoding,
    codec: CompressionCodec,
) -> Result<(Vec<u8>, usize, usize), ParquetError> {
    let comp = compress_page(raw_values, codec, 3)?;
    Ok(wrap_data_page_v1(
        raw_values.len(),
        &comp,
        num_values,
        encoding,
    ))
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
    options: &ParquetWriterOptions,
    stats: PageStats,
) -> Result<WrittenChunk, ParquetError> {
    let data_page_offset = file.len() as i64;
    let codec = options.compression;
    let comp = compress_page(raw_page, codec, options.zstd_level)?;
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

fn encode_nullable_def_levels<T>(values: &[Option<T>], nullable: bool, raw: &mut Vec<u8>) {
    if nullable {
        let present: Vec<bool> = values.iter().map(Option::is_some).collect();
        encode_def_levels_bitwidth1(&present, raw);
    }
}

fn required_null_err(type_name: &str) -> ParquetError {
    ParquetError::Format(format!("null value in REQUIRED {type_name} column"))
}

struct ChunkSink<'a> {
    file: &'a mut Vec<u8>,
    leaf: usize,
    nullable: bool,
    options: &'a ParquetWriterOptions,
}

impl ChunkSink<'_> {
    fn write_values<'a, T, B: Copy, S>(
        &mut self,
        values: &'a [Option<T>],
        type_name: &str,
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
                None => {
                    if !self.nullable {
                        return Err(required_null_err(type_name));
                    }
                    null_count += 1;
                }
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
    const TYPE_NAME: &'static str;
    fn push_le(self, out: &mut Vec<u8>);
    fn to_le_vec(self) -> Vec<u8>;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
}

impl FloatChunk for f32 {
    const TYPE_NAME: &'static str = "f32";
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
    const TYPE_NAME: &'static str = "f64";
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
    values: &[Option<T>],
    type_name: &str,
    to_le: fn(T) -> [u8; N],
) -> Result<WrittenChunk, ParquetError> {
    sink.write_values(
        values,
        type_name,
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
    values: &[Option<T>],
) -> Result<WrittenChunk, ParquetError> {
    sink.write_values(
        values,
        T::TYPE_NAME,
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
    values: &[Option<T>],
    type_name: &str,
) -> Result<WrittenChunk, ParquetError> {
    sink.write_values(
        values,
        type_name,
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

fn write_f64_chunk(
    file: &mut Vec<u8>,
    leaf: usize,
    values: &[Option<f64>],
    nullable: bool,
    options: &ParquetWriterOptions,
) -> Result<WrittenChunk, ParquetError> {
    write_float_chunk(
        &mut ChunkSink {
            file,
            leaf,
            nullable,
            options,
        },
        values,
    )
}

fn write_scalar_chunk(
    file: &mut Vec<u8>,
    leaf: usize,
    data: &WriteColumnData,
    range: std::ops::Range<usize>,
    nullable: bool,
    options: &ParquetWriterOptions,
) -> Result<WrittenChunk, ParquetError> {
    let mut sink = ChunkSink {
        file,
        leaf,
        nullable,
        options,
    };
    match data {
        WriteColumnData::Bool(vals) => sink.write_values(
            &vals[range],
            "bool",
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
        WriteColumnData::Int32(vals) => {
            write_int_chunk(&mut sink, &vals[range], "i32", i32::to_le_bytes)
        }
        WriteColumnData::Int64(vals) => {
            write_int_chunk(&mut sink, &vals[range], "i64", i64::to_le_bytes)
        }
        WriteColumnData::Float32(vals) => write_float_chunk(&mut sink, &vals[range]),
        WriteColumnData::Float64(vals) => write_float_chunk(&mut sink, &vals[range]),
        WriteColumnData::Utf8(vals) => write_bytes_chunk(&mut sink, &vals[range], "utf8"),
        WriteColumnData::Binary(vals) => write_bytes_chunk(&mut sink, &vals[range], "binary"),
        WriteColumnData::BboxStruct(_) => unreachable!("handled by caller"),
    }
}

fn encode_file_metadata(
    columns: &[WriteColumn],
    leaves: &[LeafSpec],
    row_groups: &[WrittenRowGroup],
    num_rows: i64,
    options: &ParquetWriterOptions,
) -> Vec<u8> {
    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2); // version = 2

    // Count total SchemaElements: 1 root + each scalar column (1) + each BboxStruct (1 group + 4 leaves).
    let schema_count = 1 + columns
        .iter()
        .map(|c| match c.data {
            WriteColumnData::BboxStruct(_) => 5,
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
            WriteColumnData::BboxStruct(_) => {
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
