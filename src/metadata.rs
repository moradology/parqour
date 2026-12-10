//! Apache Parquet metadata structures parsed via `TCompactProtocol`.

use std::collections::HashMap;

use crate::ParquetError;
use crate::compact::{CompactReader, CompactType};

/// Magic bytes that open and close every Parquet file.
pub const PARQUET_MAGIC: &[u8; 4] = b"PAR1";
/// Maximum accepted Thrift footer (`FileMetaData`) length in bytes, applied by every metadata entry point.
pub const MAX_FOOTER_METADATA_BYTES: usize = 64 * 1024 * 1024;
/// Maximum Parquet schema nesting depth below the root message element.
pub const MAX_SCHEMA_DEPTH: usize = 128;
/// Maximum aggregate bytes of materialized leaf schema paths (`LeafColumn::path`) per footer.
///
/// Every leaf owns a copy of its full ancestor path, so a long shared ancestor name
/// multiplies by the leaf count. The serialized footer cap does not bound that product;
/// this budget does. Each leaf is charged its path component bytes plus one `String`
/// header per component.
pub const MAX_SCHEMA_PATH_BYTES: usize = 32 * 1024 * 1024;
/// Maximum number of row groups accepted in one footer.
///
/// An empty row group serializes to a single byte, so the footer byte cap alone still
/// permits tens of millions of entries (hundreds of MB of decoded metadata).
pub const MAX_ROW_GROUPS: usize = 1 << 20;
/// Suggested suffix length for a speculative 1-RTT footer read.
pub const SPECULATIVE_FOOTER_BYTES: u64 = 65536;

/// Parquet physical (storage) type of a leaf column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalType {
    /// Single-bit boolean.
    Boolean = 0,
    /// 32-bit signed integer.
    Int32 = 1,
    /// 64-bit signed integer.
    Int64 = 2,
    /// Deprecated 96-bit integer (legacy timestamps).
    Int96 = 3,
    /// IEEE-754 32-bit float.
    Float = 4,
    /// IEEE-754 64-bit float.
    Double = 5,
    /// Variable-length byte array.
    ByteArray = 6,
    /// Fixed-length byte array (`type_length` bytes per value).
    FixedLenByteArray = 7,
}

impl PhysicalType {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Boolean),
            1 => Ok(Self::Int32),
            2 => Ok(Self::Int64),
            3 => Ok(Self::Int96),
            4 => Ok(Self::Float),
            5 => Ok(Self::Double),
            6 => Ok(Self::ByteArray),
            7 => Ok(Self::FixedLenByteArray),
            other => Err(ParquetError::Unsupported(format!(
                "Parquet physical type {other}"
            ))),
        }
    }
}

/// Page compression codec supported by this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionCodec {
    /// No compression.
    Uncompressed = 0,
    /// Snappy (raw block format).
    Snappy = 1,
    /// Gzip (DEFLATE with gzip framing).
    Gzip = 2,
    /// Brotli.
    Brotli = 4,
    /// Zstandard.
    Zstd = 6,
}

impl CompressionCodec {
    /// Lowercase codec name (`"uncompressed"`, `"snappy"`, ...).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uncompressed => "uncompressed",
            Self::Snappy => "snappy",
            Self::Gzip => "gzip",
            Self::Brotli => "brotli",
            Self::Zstd => "zstd",
        }
    }

    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Uncompressed),
            1 => Ok(Self::Snappy),
            2 => Ok(Self::Gzip),
            4 => Ok(Self::Brotli),
            6 => Ok(Self::Zstd),
            other => Err(ParquetError::Unsupported(format!(
                "Parquet compression codec {other}"
            ))),
        }
    }
}

impl std::fmt::Display for CompressionCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for CompressionCodec {
    type Err = ParquetError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "uncompressed" | "none" => Ok(Self::Uncompressed),
            "snappy" => Ok(Self::Snappy),
            "gzip" => Ok(Self::Gzip),
            "brotli" => Ok(Self::Brotli),
            "zstd" => Ok(Self::Zstd),
            _ => Err(ParquetError::Unsupported(format!(
                "unknown Parquet compression codec '{s}' (expected one of: uncompressed, snappy, gzip, brotli, zstd)"
            ))),
        }
    }
}

/// Parquet value or level encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    /// `PLAIN`: values stored back-to-back.
    Plain = 0,
    /// Deprecated `PLAIN_DICTIONARY` (dictionary page + RLE/bit-packed indices).
    PlainDictionary = 2,
    /// `RLE`: hybrid run-length / bit-packed encoding.
    Rle = 3,
    /// Deprecated `BIT_PACKED` level encoding.
    BitPacked = 4,
    /// `DELTA_BINARY_PACKED` integer encoding.
    DeltaBinaryPacked = 5,
    /// `DELTA_LENGTH_BYTE_ARRAY`: delta-encoded lengths followed by concatenated bytes.
    DeltaLengthByteArray = 6,
    /// `DELTA_BYTE_ARRAY`: incremental (prefix/suffix) byte-array encoding.
    DeltaByteArray = 7,
    /// `RLE_DICTIONARY`: dictionary page + RLE/bit-packed indices.
    RleDictionary = 8,
}

impl Encoding {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Plain),
            2 => Ok(Self::PlainDictionary),
            3 => Ok(Self::Rle),
            4 => Ok(Self::BitPacked),
            5 => Ok(Self::DeltaBinaryPacked),
            6 => Ok(Self::DeltaLengthByteArray),
            7 => Ok(Self::DeltaByteArray),
            8 => Ok(Self::RleDictionary),
            other => Err(ParquetError::Unsupported(format!(
                "Parquet encoding {other}"
            ))),
        }
    }
}

/// Schema field repetition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Repetition {
    /// Exactly one value per parent.
    Required = 0,
    /// Zero or one value per parent (nullable).
    Optional = 1,
    /// Zero or more values per parent (list).
    Repeated = 2,
}

impl Repetition {
    fn from_i32(v: i32) -> Result<Self, ParquetError> {
        match v {
            0 => Ok(Self::Required),
            1 => Ok(Self::Optional),
            2 => Ok(Self::Repeated),
            other => Err(ParquetError::Thrift(format!(
                "invalid Parquet repetition type {other}"
            ))),
        }
    }
}

/// Time resolution of `TIME` / `TIMESTAMP` logical types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeUnit {
    /// Milliseconds.
    Millis,
    /// Microseconds.
    Micros,
    /// Nanoseconds.
    Nanos,
}

/// Parquet `LogicalType` annotation on a schema element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicalType {
    /// UTF-8 string.
    String,
    /// Map group.
    Map,
    /// List group.
    List,
    /// Enum stored as UTF-8 string.
    Enum,
    /// Fixed-point decimal.
    Decimal {
        /// Digits after the decimal point.
        scale: i32,
        /// Total significant digits.
        precision: i32,
    },
    /// Days since the Unix epoch (`INT32`).
    Date,
    /// Time of day.
    Time {
        /// Whether the value is normalized to UTC.
        is_adjusted_to_utc: bool,
        /// Value resolution.
        unit: TimeUnit,
    },
    /// Instant or local date-time since the Unix epoch.
    Timestamp {
        /// Whether the value is normalized to UTC.
        is_adjusted_to_utc: bool,
        /// Value resolution.
        unit: TimeUnit,
    },
    /// Integer with explicit width and signedness.
    Integer {
        /// Width in bits (8, 16, 32 or 64).
        bit_width: i8,
        /// Whether the integer is signed.
        is_signed: bool,
    },
    /// `UNKNOWN` (always-null) column.
    Unknown,
    /// JSON stored as UTF-8 string.
    Json,
    /// BSON document.
    Bson,
    /// 16-byte UUID.
    Uuid,
    /// IEEE-754 half-precision float.
    Float16,
    /// Logical type this crate does not recognize, or no recognized annotation.
    Other,
}

/// Sort order that column statistics were computed with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnOrder {
    /// Statistics follow the type-defined order; min/max are usable.
    TypeDefinedOrder,
    /// Order unknown; min/max must not be trusted for pruning.
    Undefined,
}

/// One element of the flattened, depth-first `FileMetaData.schema` list.
#[derive(Debug, Clone)]
pub struct SchemaElement {
    /// Field name (the first element is the root message).
    pub name: String,
    /// Physical type; `None` for group elements.
    pub physical_type: Option<PhysicalType>,
    /// Byte width for `FIXED_LEN_BYTE_ARRAY`.
    pub type_length: Option<i32>,
    /// Repetition; `None` for the root (treated as required).
    pub repetition: Option<Repetition>,
    /// Number of child elements for groups.
    pub num_children: Option<i32>,
    /// Raw legacy `ConvertedType` value, if any.
    pub converted_type: Option<i32>,
    /// Logical type annotation, if any.
    pub logical_type: Option<LogicalType>,
}

/// Flattened leaf descriptor built from `FileMetaData.schema`, tracking exact repetition and
/// definition depths so nested STRUCT / MAP / LIST columns decode cleanly row-by-row.
#[derive(Debug, Clone)]
pub struct LeafColumn {
    /// Zero-based index among leaf columns; matches the column chunk index in each row group.
    pub leaf_index: usize,
    /// Full schema path from below the root to this leaf.
    pub path: Vec<String>,
    /// Physical storage type.
    pub physical_type: PhysicalType,
    /// Byte width for `FIXED_LEN_BYTE_ARRAY`.
    pub type_length: Option<i32>,
    /// Maximum definition level (number of optional/repeated ancestors, inclusive).
    pub max_def_level: u16,
    /// Maximum repetition level (number of repeated ancestors, inclusive).
    pub max_rep_level: u16,
    /// Raw legacy `ConvertedType` value, if any.
    pub converted_type: Option<i32>,
    /// Logical type annotation, if any.
    pub logical_type: Option<LogicalType>,
}

impl LeafColumn {
    /// Returns `(TimeUnit, is_adjusted_to_utc)` when this column is a Parquet `TIMESTAMP`.
    pub fn timestamp_unit(&self) -> Option<(TimeUnit, bool)> {
        if let Some(LogicalType::Timestamp {
            is_adjusted_to_utc,
            unit,
        }) = self.logical_type
        {
            return Some((unit, is_adjusted_to_utc));
        }
        match self.converted_type {
            Some(9) => Some((TimeUnit::Millis, true)),
            Some(10) => Some((TimeUnit::Micros, true)),
            _ => None,
        }
    }

    /// Returns `true` when this column is a Parquet `DATE` (`INT32` days since 1970-01-01).
    pub fn is_date(&self) -> bool {
        self.logical_type == Some(LogicalType::Date) || self.converted_type == Some(6)
    }

    /// Returns `true` when this column represents UTF-8 text (`STRING` / `UTF8` / `ENUM` / `JSON`).
    pub fn is_string(&self) -> bool {
        matches!(
            self.logical_type,
            Some(LogicalType::String | LogicalType::Enum | LogicalType::Json)
        ) || matches!(self.converted_type, Some(0 | 4 | 19))
    }

    /// Returns `true` when this column has an explicit unsigned integer logical/converted type.
    pub fn is_unsigned_int(&self) -> bool {
        matches!(
            self.logical_type,
            Some(LogicalType::Integer {
                is_signed: false,
                ..
            })
        ) || matches!(self.converted_type, Some(11..=14))
    }

    /// Returns `true` when this column is a Parquet `DECIMAL` logical/converted type.
    pub fn is_decimal(&self) -> bool {
        matches!(self.logical_type, Some(LogicalType::Decimal { .. }))
            || self.converted_type == Some(5)
    }
}

/// Column-chunk statistics from Thrift `Statistics`.
#[derive(Debug, Clone, Default)]
pub struct ColumnStats {
    /// Plain-encoded minimum value.
    pub min_value: Option<Vec<u8>>,
    /// Plain-encoded maximum value.
    pub max_value: Option<Vec<u8>>,
    /// Number of null values, when recorded.
    pub null_count: Option<i64>,
    /// Count of NaN values in the column chunk (Parquet Thrift `Statistics.nan_count`, field 9).
    /// Only present for floating-point columns; per PARQUET-2249, `None` means NaNs may be present.
    pub nan_count: Option<i64>,
    /// True when `min_value` or `max_value` fell back to deprecated v1 `Statistics.min`/`max`
    /// (Thrift fields 2/1) rather than v2 `min_value`/`max_value` (fields 6/5).
    pub is_legacy_min_max: bool,
}

impl ColumnStats {
    /// Decode signed `i64` bounds (`INT32`, `INT64`, `DATE`, `TIMESTAMP`) when `min_value`/`max_value`
    /// and `ColumnOrder::TypeDefinedOrder` guarantee valid ordering.
    pub fn min_max_i64(&self, leaf: &LeafColumn, order: ColumnOrder) -> Option<(i64, i64)> {
        if self.is_legacy_min_max || order != ColumnOrder::TypeDefinedOrder || leaf.is_decimal() {
            return None;
        }
        let min_b = self.min_value.as_deref()?;
        let max_b = self.max_value.as_deref()?;
        let decode = |raw: &[u8]| -> Option<i64> {
            match leaf.physical_type {
                PhysicalType::Int32 if raw.len() == 4 => {
                    let b: [u8; 4] = raw.try_into().ok()?;
                    if leaf.is_unsigned_int() {
                        Some(u32::from_le_bytes(b) as i64)
                    } else {
                        Some(i32::from_le_bytes(b) as i64)
                    }
                }
                PhysicalType::Int64 if raw.len() == 8 => {
                    let b: [u8; 8] = raw.try_into().ok()?;
                    if leaf.is_unsigned_int() {
                        i64::try_from(u64::from_le_bytes(b)).ok()
                    } else {
                        Some(i64::from_le_bytes(b))
                    }
                }
                _ => None,
            }
        };
        let lo = decode(min_b)?;
        let hi = decode(max_b)?;
        (lo <= hi).then_some((lo, hi))
    }

    /// Decode finite IEEE-754 `f64` bounds (`FLOAT`, `DOUBLE`) when `min_value`/`max_value` and
    /// `ColumnOrder::TypeDefinedOrder` guarantee valid ordering and neither bound is `NaN`/infinite.
    pub fn min_max_f64(&self, leaf: &LeafColumn, order: ColumnOrder) -> Option<(f64, f64)> {
        if self.is_legacy_min_max || order != ColumnOrder::TypeDefinedOrder {
            return None;
        }
        let min_b = self.min_value.as_deref()?;
        let max_b = self.max_value.as_deref()?;
        let decode = |raw: &[u8]| -> Option<f64> {
            match leaf.physical_type {
                PhysicalType::Float if raw.len() == 4 => {
                    Some(f32::from_le_bytes(raw.try_into().ok()?) as f64)
                }
                PhysicalType::Double if raw.len() == 8 => {
                    Some(f64::from_le_bytes(raw.try_into().ok()?))
                }
                _ => None,
            }
        };
        let lo = decode(min_b)?;
        let hi = decode(max_b)?;
        (lo.is_finite() && hi.is_finite() && lo <= hi).then_some((lo, hi))
    }

    /// Decode UTF-8 string bounds (`BYTE_ARRAY`) only when `min_value`/`max_value` and explicit
    /// `ColumnOrder::TypeDefinedOrder` guarantee valid UTF-8 lexicographic ordering.
    pub fn min_max_str(&self, leaf: &LeafColumn, order: ColumnOrder) -> Option<(&str, &str)> {
        if self.is_legacy_min_max
            || order != ColumnOrder::TypeDefinedOrder
            || leaf.physical_type != PhysicalType::ByteArray
        {
            return None;
        }
        let lo = std::str::from_utf8(self.min_value.as_deref()?).ok()?;
        let hi = std::str::from_utf8(self.max_value.as_deref()?).ok()?;
        (lo <= hi).then_some((lo, hi))
    }

    /// Decode `BOOLEAN` bounds when `min_value`/`max_value` and `ColumnOrder::TypeDefinedOrder`
    /// guarantee valid ordering.
    pub fn min_max_bool(&self, leaf: &LeafColumn, order: ColumnOrder) -> Option<(bool, bool)> {
        if self.is_legacy_min_max
            || order != ColumnOrder::TypeDefinedOrder
            || leaf.physical_type != PhysicalType::Boolean
        {
            return None;
        }
        let min_b = self.min_value.as_deref()?;
        let max_b = self.max_value.as_deref()?;
        if min_b.len() != 1 || max_b.len() != 1 {
            return None;
        }
        let lo = min_b[0] != 0;
        let hi = max_b[0] != 0;
        (lo <= hi).then_some((lo, hi))
    }
}

/// Per-chunk column metadata (Thrift `ColumnMetaData`).
#[derive(Debug, Clone)]
pub struct ColumnMetaData {
    /// Physical type of the column.
    pub physical_type: PhysicalType,
    /// Encodings used across this chunk's pages.
    pub encodings: Vec<Encoding>,
    /// Schema path of the column.
    pub path_in_schema: Vec<String>,
    /// Page compression codec.
    pub codec: CompressionCodec,
    /// Number of level entries (values including nulls) in the chunk.
    pub num_values: i64,
    /// Total uncompressed bytes of all pages, including headers.
    pub total_uncompressed_size: i64,
    /// Total compressed bytes of all pages, including headers.
    pub total_compressed_size: i64,
    /// File offset of the first data page.
    pub data_page_offset: i64,
    /// File offset of the index page, if any.
    pub index_page_offset: Option<i64>,
    /// File offset of the dictionary page, if any.
    pub dictionary_page_offset: Option<i64>,
    /// Chunk statistics, if any.
    pub statistics: Option<ColumnStats>,
}

impl ColumnMetaData {
    /// Validate and return the half-open [`crate::ByteRange`] needed to read all pages
    /// (dictionary + data) of this column chunk within `file_size`.
    ///
    /// Rejects negative page offsets, negative compressed sizes, arithmetic overflow,
    /// and byte ranges extending past `file_size`.
    pub fn checked_byte_range(&self, file_size: u64) -> Result<crate::ByteRange, ParquetError> {
        let col_label = || {
            if self.path_in_schema.is_empty() {
                String::new()
            } else {
                format!(" for '{}'", self.path_in_schema.join("."))
            }
        };
        if self.data_page_offset < 0 || self.total_compressed_size < 0 {
            return Err(ParquetError::Format(format!(
                "negative Parquet column offset or compressed size{}",
                col_label()
            )));
        }
        let data_off = self.data_page_offset as u64;
        let len = self.total_compressed_size as u64;
        let mut start = data_off;
        if let Some(dict_off) = self.dictionary_page_offset {
            if dict_off < 0 {
                return Err(ParquetError::Format(format!(
                    "negative Parquet dictionary page offset{}",
                    col_label()
                )));
            }
            let dict_u64 = dict_off as u64;
            if len > 0 && dict_u64 >= data_off {
                return Err(ParquetError::Format(format!(
                    "Parquet dictionary page offset {dict_u64} does not precede data page offset {data_off}{}",
                    col_label()
                )));
            }
            if dict_off > 0 && dict_u64 < start {
                start = dict_u64;
            }
        }
        let range = crate::ByteRange::from_offset_len(start, len).ok_or_else(|| {
            ParquetError::Format(format!("Parquet column byte range overflow{}", col_label()))
        })?;
        if range.end > file_size {
            return Err(ParquetError::Format(format!(
                "Parquet column{} byte range {}..{} exceeds file length {file_size}",
                col_label(),
                range.start,
                range.end
            )));
        }
        if len > 0 && (data_off < range.start || data_off >= range.end) {
            return Err(ParquetError::Format(format!(
                "Parquet data page offset {data_off} outside column byte range {}..{}{}",
                range.start,
                range.end,
                col_label()
            )));
        }
        Ok(range)
    }

    /// Half-open byte span `(start, end)` (`[start, end)`) needed to read all pages
    /// (dictionary + data) of this column chunk.
    ///
    /// Delegates to [`Self::checked_byte_range`] so negative offsets, overflow, and out-of-bounds
    /// ranges past `file_size` are rejected consistently. Prefer [`Self::checked_byte_range`] for
    /// a typed [`crate::ByteRange`].
    pub fn byte_range(&self, file_size: u64) -> Result<(u64, u64), ParquetError> {
        let range = self.checked_byte_range(file_size)?;
        Ok((range.start, range.end))
    }
}

/// One column chunk within a row group (Thrift `ColumnChunk`).
#[derive(Debug, Clone)]
pub struct ColumnChunkMetaData {
    /// External file holding the chunk; `None` means this file.
    pub file_path: Option<String>,
    /// Deprecated offset of the chunk's `ColumnMetaData`.
    pub file_offset: i64,
    /// Inline column metadata, when present.
    pub meta_data: Option<ColumnMetaData>,
}

/// Row-group metadata (Thrift `RowGroup`).
#[derive(Debug, Clone)]
pub struct RowGroupMetaData {
    /// Column chunks, one per leaf column in schema order.
    pub columns: Vec<ColumnChunkMetaData>,
    /// Total uncompressed byte size of all column data.
    pub total_byte_size: i64,
    /// Number of rows in this row group.
    pub num_rows: i64,
}

/// Parsed Parquet footer (Thrift `FileMetaData`) plus derived leaf descriptors.
#[derive(Debug, Clone)]
pub struct FileMetaData {
    /// Format version written by the producer.
    pub version: i32,
    /// Flattened depth-first schema, root first.
    pub schema: Vec<SchemaElement>,
    /// Leaf columns derived from `schema`, in column-chunk order.
    pub leaves: Vec<LeafColumn>,
    /// Total number of rows in the file.
    pub num_rows: i64,
    /// Row groups in file order.
    pub row_groups: Vec<RowGroupMetaData>,
    /// Footer key/value metadata (entries with no value are dropped).
    pub key_value_metadata: HashMap<String, String>,
    /// Per-leaf statistics sort orders; empty when the writer omitted them.
    pub column_orders: Vec<ColumnOrder>,
}

impl FileMetaData {
    /// Find the leaf column whose full schema path equals `path`.
    pub fn leaf_by_path(&self, path: &[&str]) -> Option<&LeafColumn> {
        self.leaves.iter().find(|leaf| {
            leaf.path.len() == path.len() && leaf.path.iter().zip(path).all(|(a, b)| a == b)
        })
    }

    fn leaf_by_name(&self, name: &str) -> Option<&LeafColumn> {
        if let Some(leaf) = self.leaf_by_path(&[name]) {
            return Some(leaf);
        }
        if name.contains('.') {
            let parts: Vec<&str> = name.split('.').collect();
            return self.leaf_by_path(&parts);
        }
        None
    }

    /// Look up the [`ColumnMetaData`] for column `name` in row group `rg_idx`.
    ///
    /// Matches flat column names (e.g. `"id"`) directly and falls back to dot-separated nested
    /// paths (e.g. `"bbox.xmin"`). Returns `None` if `rg_idx` is out of range, no leaf matches
    /// `name`, or the column chunk has no inline `ColumnMetaData`.
    pub fn column_meta_by_name(&self, rg_idx: usize, name: &str) -> Option<&ColumnMetaData> {
        let leaf = self.leaf_by_name(name)?;
        self.row_groups
            .get(rg_idx)?
            .columns
            .get(leaf.leaf_index)?
            .meta_data
            .as_ref()
    }

    /// Return the `[start, end)` byte range needed to read all pages (dictionary + data) of
    /// column `name` in row group `rg_idx`.
    ///
    /// Matches flat column names (e.g. `"id"`) directly and falls back to dot-separated nested
    /// paths (e.g. `"bbox.xmin"`). Returns `None` if the row group or column is missing or its
    /// offset/length metadata is invalid.
    pub fn column_byte_range(&self, rg_idx: usize, name: &str) -> Option<(u64, u64)> {
        self.column_meta_by_name(rg_idx, name)?
            .byte_range(u64::MAX)
            .ok()
    }

    /// Resolve effective [`ColumnOrder`] for `leaf_index`, honoring `FileMetaData.column_orders`
    /// when present and conservatively treating `BYTE_ARRAY`/`INT96`/`FIXED_LEN_BYTE_ARRAY` as
    /// `Undefined` when `column_orders` was omitted by the writer.
    pub fn column_order(&self, leaf_index: usize) -> ColumnOrder {
        if !self.column_orders.is_empty() {
            return self
                .column_orders
                .get(leaf_index)
                .copied()
                .unwrap_or(ColumnOrder::Undefined);
        }
        match self.leaves.get(leaf_index).map(|l| l.physical_type) {
            Some(
                PhysicalType::Boolean
                | PhysicalType::Int32
                | PhysicalType::Int64
                | PhysicalType::Float
                | PhysicalType::Double,
            ) => ColumnOrder::TypeDefinedOrder,
            _ => ColumnOrder::Undefined,
        }
    }
}

/// Outcome of inspecting a suffix tail of a Parquet file.
#[derive(Debug)]
pub enum FooterParse {
    /// The tail contained the whole footer, which parsed successfully.
    Complete(FileMetaData),
    /// The footer starts before the tail; fetch exactly `length` bytes at `offset` and pass
    /// them to [`parse_file_metadata`].
    NeedBytes {
        /// Absolute file offset where the Thrift footer begins.
        offset: u64,
        /// Thrift footer length in bytes.
        length: u64,
    },
}

/// Shared footer-size limit applied by every metadata entry point.
fn check_footer_len(meta_len: usize) -> Result<(), ParquetError> {
    if meta_len == 0 || meta_len > MAX_FOOTER_METADATA_BYTES {
        return Err(ParquetError::Format(format!(
            "invalid Parquet footer length {meta_len} bytes"
        )));
    }
    Ok(())
}

/// Validate that a fetched footer buffer is exactly the `expected` length requested.
pub(crate) fn check_fetched_footer_len(actual: usize, expected: u64) -> Result<(), ParquetError> {
    if actual as u64 != expected {
        return Err(ParquetError::Format(format!(
            "fetched Parquet footer is {actual} bytes, expected exactly {expected}"
        )));
    }
    Ok(())
}

/// Parse a Parquet `FileMetaData` from a suffix slice `tail` ending at `file_size`.
pub fn parse_footer_from_tail(tail: &[u8], file_size: u64) -> Result<FooterParse, ParquetError> {
    if file_size < 12 {
        return Err(ParquetError::Format(format!(
            "Parquet file too small ({file_size} bytes)"
        )));
    }
    if tail.len() < 8 {
        return Err(ParquetError::Format("Parquet tail buffer < 8 bytes".into()));
    }
    if &tail[tail.len() - 4..] != PARQUET_MAGIC {
        return Err(ParquetError::Format(
            "missing trailing PAR1 magic bytes".into(),
        ));
    }
    let len_bytes: [u8; 4] = tail[tail.len() - 8..tail.len() - 4]
        .try_into()
        .map_err(|_| ParquetError::Format("Parquet tail buffer < 8 bytes".into()))?;
    let meta_len = u32::from_le_bytes(len_bytes) as usize;
    check_footer_len(meta_len)?;
    let needed_tail = meta_len
        .checked_add(8)
        .ok_or_else(|| ParquetError::Format("footer length overflow".into()))?;
    if (needed_tail as u64) > file_size {
        return Err(ParquetError::Format(format!(
            "Parquet footer length {needed_tail} exceeds file size {file_size}"
        )));
    }
    if tail.len() < needed_tail {
        return Ok(FooterParse::NeedBytes {
            offset: file_size - needed_tail as u64,
            length: meta_len as u64,
        });
    }
    let meta_slice = &tail[tail.len() - needed_tail..tail.len() - 8];
    let meta = parse_file_metadata(meta_slice)?;
    Ok(FooterParse::Complete(meta))
}

/// Parse a Thrift-encoded Parquet `FileMetaData` (the footer body without length or magic).
///
/// Rejects inputs larger than [`MAX_FOOTER_METADATA_BYTES`], the same limit
/// [`parse_footer_from_tail`] enforces on the declared footer length.
pub fn parse_file_metadata(bytes: &[u8]) -> Result<FileMetaData, ParquetError> {
    check_footer_len(bytes.len())?;
    let mut r = CompactReader::new(bytes);
    let mut version = 0i32;
    let mut schema = Vec::new();
    let mut num_rows = 0i64;
    let mut row_groups = Vec::new();
    let mut kv = HashMap::new();
    let mut column_orders = Vec::new();

    let mut last = 0i16;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => version = r.read_i32()?,
            (2, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::Thrift(
                        "schema list must contain structs".into(),
                    ));
                }
                schema.reserve(count.min(4096));
                for _ in 0..count {
                    schema.push(read_schema_element(&mut r)?);
                }
            }
            (3, CompactType::I64) => num_rows = r.read_i64()?,
            (4, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::Thrift(
                        "row_groups must contain structs".into(),
                    ));
                }
                if count > MAX_ROW_GROUPS {
                    return Err(ParquetError::Thrift(format!(
                        "row group count {count} exceeds limit {MAX_ROW_GROUPS}"
                    )));
                }
                row_groups.reserve(count.min(4096));
                for _ in 0..count {
                    row_groups.push(read_row_group(&mut r)?);
                }
            }
            (5, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::Thrift(
                        "key_value_metadata must contain structs".into(),
                    ));
                }
                for _ in 0..count {
                    let (k, v) = read_key_value(&mut r)?;
                    if let Some(val) = v {
                        kv.insert(k, val);
                    }
                }
            }
            (7, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::Thrift(
                        "column_orders must contain structs".into(),
                    ));
                }
                column_orders.reserve(count.min(4096));
                for _ in 0..count {
                    column_orders.push(read_column_order(&mut r)?);
                }
            }
            (_, w) => r.skip_value(w)?,
        }
    }

    let leaves = build_leaves(&schema)?;
    Ok(FileMetaData {
        version,
        schema,
        leaves,
        num_rows,
        row_groups,
        key_value_metadata: kv,
        column_orders,
    })
}

fn read_column_order(r: &mut CompactReader<'_>) -> Result<ColumnOrder, ParquetError> {
    let mut last = 0i16;
    let mut order = ColumnOrder::Undefined;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Struct) => {
                r.skip_value(wire)?;
                order = ColumnOrder::TypeDefinedOrder;
            }
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok(order)
}

fn read_schema_element(r: &mut CompactReader<'_>) -> Result<SchemaElement, ParquetError> {
    let mut last = 0i16;
    let mut name = String::new();
    let mut physical_type = None;
    let mut type_length = None;
    let mut repetition = None;
    let mut num_children = None;
    let mut converted_type = None;
    let mut logical_type = None;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => physical_type = Some(PhysicalType::from_i32(r.read_i32()?)?),
            (2, CompactType::I32) => type_length = Some(r.read_i32()?),
            (3, CompactType::I32) => repetition = Some(Repetition::from_i32(r.read_i32()?)?),
            (4, CompactType::Binary) => name = r.read_string()?,
            (5, CompactType::I32) => num_children = Some(r.read_i32()?),
            (6, CompactType::I32) => converted_type = Some(r.read_i32()?),
            (10, CompactType::Struct) => logical_type = Some(read_logical_type(r)?),
            (_, w) => r.skip_value(w)?,
        }
    }

    Ok(SchemaElement {
        name,
        physical_type,
        type_length,
        repetition,
        num_children,
        converted_type,
        logical_type,
    })
}

fn read_logical_type(r: &mut CompactReader<'_>) -> Result<LogicalType, ParquetError> {
    let mut last = 0i16;
    let mut out = LogicalType::Other;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Struct) => {
                r.skip_value(wire)?;
                out = LogicalType::String;
            }
            (2, CompactType::Struct) => {
                r.skip_value(wire)?;
                out = LogicalType::Map;
            }
            (3, CompactType::Struct) => {
                r.skip_value(wire)?;
                out = LogicalType::List;
            }
            (4, CompactType::Struct) => {
                r.skip_value(wire)?;
                out = LogicalType::Enum;
            }
            (5, CompactType::Struct) => {
                let mut dl = 0i16;
                let mut scale = 0i32;
                let mut precision = 0i32;
                while let Some((dfid, dwire)) = r.read_field_header(&mut dl)? {
                    match (dfid, dwire) {
                        (1, CompactType::I32) => scale = r.read_i32()?,
                        (2, CompactType::I32) => precision = r.read_i32()?,
                        (_, w) => r.skip_value(w)?,
                    }
                }
                out = LogicalType::Decimal { scale, precision };
            }
            (6, CompactType::Struct) => {
                r.skip_value(wire)?;
                out = LogicalType::Date;
            }
            (7, CompactType::Struct) => {
                let (is_adjusted_to_utc, unit) = read_time_or_timestamp_type(r)?;
                out = LogicalType::Time {
                    is_adjusted_to_utc,
                    unit,
                };
            }
            (8, CompactType::Struct) => {
                let (is_adjusted_to_utc, unit) = read_time_or_timestamp_type(r)?;
                out = LogicalType::Timestamp {
                    is_adjusted_to_utc,
                    unit,
                };
            }
            (10, CompactType::Struct) => {
                let mut il = 0i16;
                let mut bit_width = 0i8;
                let mut is_signed = true;
                while let Some((ifid, iwire)) = r.read_field_header(&mut il)? {
                    match (ifid, iwire) {
                        (1, CompactType::Byte) => bit_width = r.read_u8()? as i8,
                        (2, CompactType::BoolTrue) => is_signed = true,
                        (2, CompactType::BoolFalse) => is_signed = false,
                        (_, w) => r.skip_value(w)?,
                    }
                }
                out = LogicalType::Integer {
                    bit_width,
                    is_signed,
                };
            }
            (11, CompactType::Struct) => {
                r.skip_value(wire)?;
                out = LogicalType::Unknown;
            }
            (12, CompactType::Struct) => {
                r.skip_value(wire)?;
                out = LogicalType::Json;
            }
            (13, CompactType::Struct) => {
                r.skip_value(wire)?;
                out = LogicalType::Bson;
            }
            (14, CompactType::Struct) => {
                r.skip_value(wire)?;
                out = LogicalType::Uuid;
            }
            (15, CompactType::Struct) => {
                r.skip_value(wire)?;
                out = LogicalType::Float16;
            }
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok(out)
}

fn read_time_or_timestamp_type(
    r: &mut CompactReader<'_>,
) -> Result<(bool, TimeUnit), ParquetError> {
    let mut last = 0i16;
    let mut is_adjusted_to_utc = false;
    let mut unit = TimeUnit::Millis;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::BoolTrue) => is_adjusted_to_utc = true,
            (1, CompactType::BoolFalse) => is_adjusted_to_utc = false,
            (2, CompactType::Struct) => {
                let mut ul = 0i16;
                while let Some((ufid, uwire)) = r.read_field_header(&mut ul)? {
                    match (ufid, uwire) {
                        (1, CompactType::Struct) => {
                            r.skip_value(uwire)?;
                            unit = TimeUnit::Millis;
                        }
                        (2, CompactType::Struct) => {
                            r.skip_value(uwire)?;
                            unit = TimeUnit::Micros;
                        }
                        (3, CompactType::Struct) => {
                            r.skip_value(uwire)?;
                            unit = TimeUnit::Nanos;
                        }
                        (_, w) => r.skip_value(w)?,
                    }
                }
            }
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok((is_adjusted_to_utc, unit))
}

fn read_key_value(r: &mut CompactReader<'_>) -> Result<(String, Option<String>), ParquetError> {
    let mut last = 0i16;
    let mut key = String::new();
    let mut val = None;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Binary) => key = r.read_string()?,
            (2, CompactType::Binary) => val = Some(r.read_string()?),
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok((key, val))
}

fn read_row_group(r: &mut CompactReader<'_>) -> Result<RowGroupMetaData, ParquetError> {
    let mut last = 0i16;
    let mut columns = Vec::new();
    let mut total_byte_size = 0i64;
    let mut num_rows = 0i64;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::Thrift("columns must contain structs".into()));
                }
                columns.reserve(count.min(4096));
                for _ in 0..count {
                    columns.push(read_column_chunk(r)?);
                }
            }
            (2, CompactType::I64) => total_byte_size = r.read_i64()?,
            (3, CompactType::I64) => num_rows = r.read_i64()?,
            (_, w) => r.skip_value(w)?,
        }
    }

    Ok(RowGroupMetaData {
        columns,
        total_byte_size,
        num_rows,
    })
}

fn read_column_chunk(r: &mut CompactReader<'_>) -> Result<ColumnChunkMetaData, ParquetError> {
    let mut last = 0i16;
    let mut file_path = None;
    let mut file_offset = 0i64;
    let mut meta_data = None;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Binary) => file_path = Some(r.read_string()?),
            (2, CompactType::I64) => file_offset = r.read_i64()?,
            (3, CompactType::Struct) => meta_data = Some(read_column_metadata(r)?),
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok(ColumnChunkMetaData {
        file_path,
        file_offset,
        meta_data,
    })
}

fn read_column_metadata(r: &mut CompactReader<'_>) -> Result<ColumnMetaData, ParquetError> {
    let mut last = 0i16;
    let mut physical_type = PhysicalType::ByteArray;
    let mut encodings = Vec::new();
    let mut path_in_schema = Vec::new();
    let mut codec = CompressionCodec::Uncompressed;
    let mut num_values = 0i64;
    let mut total_uncompressed_size = 0i64;
    let mut total_compressed_size = 0i64;
    let mut data_page_offset = 0i64;
    let mut index_page_offset = None;
    let mut dictionary_page_offset = None;
    let mut statistics = None;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => physical_type = PhysicalType::from_i32(r.read_i32()?)?,
            (2, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::I32 {
                    return Err(ParquetError::Thrift("encodings list must be I32".into()));
                }
                for _ in 0..count {
                    encodings.push(Encoding::from_i32(r.read_i32()?)?);
                }
            }
            (3, CompactType::List) => {
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Binary {
                    return Err(ParquetError::Thrift("path_in_schema must be Binary".into()));
                }
                for _ in 0..count {
                    path_in_schema.push(r.read_string()?);
                }
            }
            (4, CompactType::I32) => codec = CompressionCodec::from_i32(r.read_i32()?)?,
            (5, CompactType::I64) => num_values = r.read_i64()?,
            (6, CompactType::I64) => total_uncompressed_size = r.read_i64()?,
            (7, CompactType::I64) => total_compressed_size = r.read_i64()?,
            (9, CompactType::I64) => data_page_offset = r.read_i64()?,
            (10, CompactType::I64) => index_page_offset = Some(r.read_i64()?),
            (11, CompactType::I64) => dictionary_page_offset = Some(r.read_i64()?),
            (12, CompactType::Struct) => statistics = Some(read_statistics(r)?),
            (_, w) => r.skip_value(w)?,
        }
    }

    Ok(ColumnMetaData {
        physical_type,
        encodings,
        path_in_schema,
        codec,
        num_values,
        total_uncompressed_size,
        total_compressed_size,
        data_page_offset,
        index_page_offset,
        dictionary_page_offset,
        statistics,
    })
}

fn read_statistics(r: &mut CompactReader<'_>) -> Result<ColumnStats, ParquetError> {
    let mut last = 0i16;
    let mut old_max = None;
    let mut old_min = None;
    let mut max_value = None;
    let mut min_value = None;
    let mut null_count = None;
    let mut nan_count = None;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Binary) => old_max = Some(r.read_binary()?.to_vec()),
            (2, CompactType::Binary) => old_min = Some(r.read_binary()?.to_vec()),
            (3, CompactType::I64) => null_count = Some(r.read_i64()?),
            (5, CompactType::Binary) => max_value = Some(r.read_binary()?.to_vec()),
            (6, CompactType::Binary) => min_value = Some(r.read_binary()?.to_vec()),
            (9, CompactType::I64) => nan_count = Some(r.read_i64()?),
            (_, w) => r.skip_value(w)?,
        }
    }

    // Bounds come from exactly one source: the v2 `min_value`/`max_value` pair when either is
    // present, otherwise the deprecated `min`/`max` pair. Never mix the two, and only flag the
    // result legacy when legacy bounds were actually used.
    let (min_value, max_value, is_legacy_min_max) = if min_value.is_some() || max_value.is_some() {
        (min_value, max_value, false)
    } else {
        let legacy = old_min.is_some() || old_max.is_some();
        (old_min, old_max, legacy)
    };
    Ok(ColumnStats {
        min_value,
        max_value,
        null_count,
        nan_count,
        is_legacy_min_max,
    })
}

/// Iterative DFS traversal of `FileMetaData.schema` computing exact `(max_def_level, max_rep_level)` per leaf.
fn build_leaves(schema: &[SchemaElement]) -> Result<Vec<LeafColumn>, ParquetError> {
    if schema.is_empty() {
        return Ok(Vec::new());
    }

    // Validate declared child counts before descending so truncated or overflowing trees fail upfront.
    let mut total_children = 0usize;
    for elem in schema {
        if let Some(n_kids) = elem.num_children {
            let n = usize::try_from(n_kids).map_err(|_| {
                ParquetError::Format(format!("negative Parquet schema num_children: {n_kids}"))
            })?;
            total_children = total_children.checked_add(n).ok_or_else(|| {
                ParquetError::Format("Parquet schema num_children total overflow".into())
            })?;
        }
    }
    if total_children > schema.len() - 1 {
        return Err(ParquetError::Format(format!(
            "Parquet schema declares {total_children} children across {} elements",
            schema.len()
        )));
    }

    let root_children = schema[0].num_children.unwrap_or(0) as usize;
    if root_children == 0 {
        return Ok(Vec::new());
    }

    struct SchemaFrame {
        remaining_children: usize,
        def_depth: u16,
        rep_depth: u16,
        pushed_name: bool,
    }

    let mut stack = Vec::with_capacity(16);
    stack.push(SchemaFrame {
        remaining_children: root_children,
        def_depth: 0,
        rep_depth: 0,
        pushed_name: false,
    });
    let mut idx = 1usize;
    let mut path: Vec<String> = Vec::new();
    // Bytes of the current ancestor path (names + one `String` header per component).
    let mut path_bytes = 0usize;
    // Aggregate bytes charged across every materialized leaf path.
    let mut total_path_bytes = 0usize;
    let mut leaves = Vec::new();

    while let Some(top) = stack.last_mut() {
        if top.remaining_children == 0 {
            let pushed_name = top.pushed_name;
            stack.pop();
            if pushed_name && let Some(name) = path.pop() {
                path_bytes -= name.len() + size_of::<String>();
            }
            continue;
        }
        top.remaining_children -= 1;
        let parent_def = top.def_depth;
        let parent_rep = top.rep_depth;

        let depth = stack.len();

        let elem = schema
            .get(idx)
            .ok_or_else(|| ParquetError::Format("truncated Parquet schema tree".into()))?;
        idx += 1;

        let (d, r) = match elem.repetition.unwrap_or(Repetition::Required) {
            Repetition::Required => (parent_def, parent_rep),
            Repetition::Optional => (
                parent_def.checked_add(1).ok_or_else(|| {
                    ParquetError::Format("Parquet schema definition level overflow".into())
                })?,
                parent_rep,
            ),
            Repetition::Repeated => (
                parent_def.checked_add(1).ok_or_else(|| {
                    ParquetError::Format("Parquet schema definition level overflow".into())
                })?,
                parent_rep.checked_add(1).ok_or_else(|| {
                    ParquetError::Format("Parquet schema repetition level overflow".into())
                })?,
            ),
        };

        if let Some(n_kids) = elem.num_children
            && n_kids > 0
        {
            if depth >= MAX_SCHEMA_DEPTH {
                return Err(ParquetError::Format(format!(
                    "Parquet schema nesting depth exceeds limit {MAX_SCHEMA_DEPTH}"
                )));
            }
            path_bytes += elem.name.len() + size_of::<String>();
            path.push(elem.name.clone());
            stack.push(SchemaFrame {
                remaining_children: n_kids as usize,
                def_depth: d,
                rep_depth: r,
                pushed_name: true,
            });
        } else if let Some(ptype) = elem.physical_type {
            let leaf_path_bytes = path_bytes + elem.name.len() + size_of::<String>();
            total_path_bytes = total_path_bytes
                .checked_add(leaf_path_bytes)
                .filter(|&t| t <= MAX_SCHEMA_PATH_BYTES)
                .ok_or_else(|| {
                    ParquetError::Format(format!(
                        "Parquet schema leaf paths exceed aggregate limit {MAX_SCHEMA_PATH_BYTES} bytes"
                    ))
                })?;
            path.push(elem.name.clone());
            let leaf_index = leaves.len();
            leaves.push(LeafColumn {
                leaf_index,
                path: path.clone(),
                physical_type: ptype,
                type_length: elem.type_length,
                max_def_level: d,
                max_rep_level: r,
                converted_type: elem.converted_type,
                logical_type: elem.logical_type,
            });
            path.pop();
        }
    }

    Ok(leaves)
}

/// Parquet page type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageType {
    /// Data page (v1).
    DataPage = 0,
    /// Index page (skipped).
    IndexPage = 1,
    /// Dictionary page.
    DictionaryPage = 2,
    /// Data page (v2).
    DataPageV2 = 3,
}

/// Type-specific page header fields.
#[derive(Debug, Clone)]
pub enum PageHeaderKind {
    /// `DataPageHeader` (v1).
    Data {
        /// Definition-level encoding.
        def_encoding: Encoding,
        /// Repetition-level encoding.
        rep_encoding: Encoding,
        /// Number of level entries (values including nulls).
        num_values: usize,
        /// Value encoding.
        encoding: Encoding,
    },
    /// `DictionaryPageHeader`.
    Dictionary {
        /// Number of dictionary entries.
        num_values: usize,
        /// Dictionary value encoding.
        encoding: Encoding,
    },
    /// `DataPageHeaderV2`.
    DataV2 {
        /// Number of level entries (values including nulls).
        num_values: usize,
        /// Value encoding.
        encoding: Encoding,
        /// Byte length of the uncompressed definition levels.
        def_levels_byte_len: usize,
        /// Byte length of the uncompressed repetition levels.
        rep_levels_byte_len: usize,
        /// Whether the values section is compressed.
        is_compressed: bool,
    },
    /// Index page or other page without a decoded body header.
    Other,
}

/// Parsed Thrift `PageHeader`.
#[derive(Debug, Clone)]
pub struct PageHeader {
    /// Page type.
    pub page_type: PageType,
    /// Uncompressed page body size in bytes.
    pub uncompressed_page_size: usize,
    /// Compressed page body size in bytes.
    pub compressed_page_size: usize,
    /// Type-specific header fields.
    pub kind: PageHeaderKind,
}

/// Parse a Thrift `PageHeader` from the start of `bytes`, returning it and the number of header bytes consumed.
pub fn read_page_header(bytes: &[u8]) -> Result<(PageHeader, usize), ParquetError> {
    let mut r = CompactReader::new(bytes);
    let mut page_type = None;
    let mut uncompressed_page_size = 0i32;
    let mut compressed_page_size = 0i32;
    let mut body = None;

    let mut last = 0i16;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => {
                page_type = Some(match r.read_i32()? {
                    0 => PageType::DataPage,
                    1 => PageType::IndexPage,
                    2 => PageType::DictionaryPage,
                    3 => PageType::DataPageV2,
                    other => {
                        return Err(ParquetError::Unsupported(format!(
                            "Parquet page type {other}"
                        )));
                    }
                });
            }
            (2, CompactType::I32) => uncompressed_page_size = r.read_i32()?,
            (3, CompactType::I32) => compressed_page_size = r.read_i32()?,
            (5..=8, CompactType::Struct) => {
                if body.is_some() {
                    return Err(ParquetError::Format(
                        "multiple Parquet page header bodies".into(),
                    ));
                }
                body = Some(match fid {
                    5 | 7 => read_v1_or_dict_page_header(&mut r, fid == 7)?,
                    6 => {
                        r.skip_value(wire)?;
                        PageHeaderKind::Other
                    }
                    _ => read_data_page_header_v2(&mut r)?,
                });
            }
            (_, w) => r.skip_value(w)?,
        }
    }

    if uncompressed_page_size < 0 || compressed_page_size < 0 {
        return Err(ParquetError::Format("negative Parquet page size".into()));
    }
    let (page_type, kind) = match (page_type, body) {
        (Some(tag @ PageType::DataPage), Some(kind @ PageHeaderKind::Data { .. }))
        | (Some(tag @ PageType::DictionaryPage), Some(kind @ PageHeaderKind::Dictionary { .. }))
        | (Some(tag @ PageType::DataPageV2), Some(kind @ PageHeaderKind::DataV2 { .. })) => {
            (tag, kind)
        }
        (Some(PageType::IndexPage), None | Some(PageHeaderKind::Other)) => {
            (PageType::IndexPage, PageHeaderKind::Other)
        }
        (None, _) => return Err(ParquetError::Format("missing Parquet page type".into())),
        (Some(tag), _) => {
            return Err(ParquetError::Format(format!(
                "missing or mismatched header for {tag:?}"
            )));
        }
    };

    Ok((
        PageHeader {
            page_type,
            uncompressed_page_size: uncompressed_page_size as usize,
            compressed_page_size: compressed_page_size as usize,
            kind,
        },
        r.pos(),
    ))
}

/// Both `DataPageHeader` and `DictionaryPageHeader` carry `(1: num_values, 2: encoding)` as their
/// first two i32 fields. V1 data headers additionally encode definition and repetition levels.
fn read_v1_or_dict_page_header(
    r: &mut CompactReader<'_>,
    dictionary: bool,
) -> Result<PageHeaderKind, ParquetError> {
    let mut last = 0i16;
    let mut num_values = 0i32;
    let mut encoding = Encoding::Plain;
    let mut def_encoding = Encoding::Rle;
    let mut rep_encoding = Encoding::Rle;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => num_values = r.read_i32()?,
            (2, CompactType::I32) => encoding = Encoding::from_i32(r.read_i32()?)?,
            (3, CompactType::I32) if !dictionary => {
                def_encoding = Encoding::from_i32(r.read_i32()?)?
            }
            (4, CompactType::I32) if !dictionary => {
                rep_encoding = Encoding::from_i32(r.read_i32()?)?
            }
            (_, w) => r.skip_value(w)?,
        }
    }
    let num_values = usize::try_from(num_values).map_err(|_| {
        ParquetError::Format(format!("negative Parquet page num_values: {num_values}"))
    })?;
    Ok(if dictionary {
        PageHeaderKind::Dictionary {
            num_values,
            encoding,
        }
    } else {
        PageHeaderKind::Data {
            num_values,
            encoding,
            def_encoding,
            rep_encoding,
        }
    })
}

fn read_data_page_header_v2(r: &mut CompactReader<'_>) -> Result<PageHeaderKind, ParquetError> {
    let mut last = 0i16;
    let mut num_values = 0i32;
    let mut encoding = Encoding::Plain;
    let mut def_len = 0i32;
    let mut rep_len = 0i32;
    let mut is_compressed = true;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => num_values = r.read_i32()?,
            (4, CompactType::I32) => encoding = Encoding::from_i32(r.read_i32()?)?,
            (5, CompactType::I32) => def_len = r.read_i32()?,
            (6, CompactType::I32) => rep_len = r.read_i32()?,
            (7, CompactType::BoolTrue) => is_compressed = true,
            (7, CompactType::BoolFalse) => is_compressed = false,
            (_, w) => r.skip_value(w)?,
        }
    }
    let num_values = usize::try_from(num_values).map_err(|_| {
        ParquetError::Format(format!(
            "negative Parquet DataPageV2 num_values: {num_values}"
        ))
    })?;
    let def_levels_byte_len = usize::try_from(def_len).map_err(|_| {
        ParquetError::Format(format!(
            "negative Parquet DataPageV2 def_levels_byte_len: {def_len}"
        ))
    })?;
    let rep_levels_byte_len = usize::try_from(rep_len).map_err(|_| {
        ParquetError::Format(format!(
            "negative Parquet DataPageV2 rep_levels_byte_len: {rep_len}"
        ))
    })?;
    Ok(PageHeaderKind::DataV2 {
        num_values,
        encoding,
        def_levels_byte_len,
        rep_levels_byte_len,
        is_compressed,
    })
}

#[cfg(test)]
mod compression_codec_tests;

#[cfg(test)]
mod schema_depth_tests;
#[cfg(test)]
mod schema_path_tests;

#[cfg(test)]
mod statistics_tests;
