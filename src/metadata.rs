//! Apache Parquet metadata structures parsed via `TCompactProtocol`.

use std::collections::HashMap;

use crate::compact::{CompactReader, CompactType};
use crate::{ByteRange, ParquetError, Unsupported};

/// Magic bytes that open and close every Parquet file.
pub(crate) const PARQUET_MAGIC: &[u8; 4] = b"PAR1";
/// Maximum accepted Thrift footer (`FileMetaData`) length in bytes, applied by every metadata entry point.
pub const MAX_FOOTER_METADATA_BYTES: usize = 64 * 1024 * 1024;
/// Maximum Parquet schema nesting depth below the root message element.
pub const MAX_SCHEMA_DEPTH: usize = 128;
/// Maximum aggregate bytes of materialized leaf schema paths ([`LeafColumn::path`]) per footer.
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

// Keep the footer parser and writer on the same wire IDs, including future values.
macro_rules! wire_enum {
    ($(#[$attr:meta])* pub enum $name:ident { $($(#[$doc:meta])* $variant:ident = $id:literal,)* }) => {
        $(#[$attr])*
        #[non_exhaustive]
        pub enum $name {
            $($(#[$doc])* $variant,)*
            /// Unrecognized or unsupported Parquet wire ID.
            Unknown(i32),
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                match self {
                    Self::Unknown(id) => write!(f, "{} (id {id})", self.as_str()),
                    _ => f.write_str(self.as_str()),
                }
            }
        }

        impl From<i32> for $name {
            fn from(id: i32) -> Self {
                match id {
                    $($id => Self::$variant,)*
                    other => Self::Unknown(other),
                }
            }
        }

        impl From<$name> for i32 {
            fn from(value: $name) -> Self {
                match value {
                    $($name::$variant => $id,)*
                    $name::Unknown(id) => id,
                }
            }
        }
    };
}

wire_enum! {
    /// Parquet physical (storage) type of a leaf column.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
}

impl PhysicalType {
    /// Parquet name, or `"unknown"` for an unrecognized ID.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Boolean => "BOOLEAN",
            Self::Int32 => "INT32",
            Self::Int64 => "INT64",
            Self::Int96 => "INT96",
            Self::Float => "FLOAT",
            Self::Double => "DOUBLE",
            Self::ByteArray => "BYTE_ARRAY",
            Self::FixedLenByteArray => "FIXED_LEN_BYTE_ARRAY",
            Self::Unknown(_) => "unknown",
        }
    }
}

wire_enum! {
    /// Page compression codec supported by this crate.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum CompressionCodec {
        /// No compression.
        Uncompressed = 0,
        /// Snappy (raw block format); needs the `snappy` feature.
        Snappy = 1,
        /// Gzip (DEFLATE with gzip framing); needs the `gzip` feature.
        Gzip = 2,
        /// Read-only Hadoop-framed LZO1X; needs the opt-in `lzo` feature.
        Lzo = 3,
        /// Brotli; needs the `brotli` feature.
        Brotli = 4,
        /// Legacy Hadoop-framed LZ4 (wire ID 5; read-only); needs the `lz4` feature.
        ///
        /// Distinct from [`CompressionCodec::Lz4Raw`]. Some old `parquet-cpp` files store bare LZ4
        /// blocks under this ID; those are accepted as a fallback when Hadoop framing does not parse.
        Lz4 = 5,
        /// Zstandard; needs the `zstd` feature.
        Zstd = 6,
        /// LZ4 raw block format (wire ID 7); needs the `lz4` feature.
        Lz4Raw = 7,
    }
}

impl CompressionCodec {
    /// Parquet codec name (`"UNCOMPRESSED"`, `"SNAPPY"`, ...), or `"unknown"` for an unrecognized ID.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uncompressed => "UNCOMPRESSED",
            Self::Snappy => "SNAPPY",
            Self::Gzip => "GZIP",
            Self::Brotli => "BROTLI",
            Self::Lz4 => "LZ4",
            Self::Zstd => "ZSTD",
            Self::Lz4Raw => "LZ4_RAW",
            Self::Lzo => "LZO",
            Self::Unknown(_) => "unknown",
        }
    }
}

impl std::str::FromStr for CompressionCodec {
    type Err = ParquetError;

    /// Parse a case-insensitive codec name (`none` is accepted for `uncompressed`).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "uncompressed" | "none" => Ok(Self::Uncompressed),
            "snappy" => Ok(Self::Snappy),
            "gzip" => Ok(Self::Gzip),
            "brotli" => Ok(Self::Brotli),
            "zstd" => Ok(Self::Zstd),
            "lzo" => Ok(Self::Lzo),
            "lz4" => Ok(Self::Lz4),
            "lz4_raw" => Ok(Self::Lz4Raw),
            _ => Err(Unsupported::Codec(format!(
                "'{s}' (expected one of: uncompressed, snappy, gzip, lzo, brotli, zstd, lz4, lz4_raw)"
            ))
            .into()),
        }
    }
}

wire_enum! {
    /// Parquet value or level encoding.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
        /// Fixed-width values split into one byte stream per byte position.
        ByteStreamSplit = 9,
    }
}

impl Encoding {
    /// Parquet name, or `"unknown"` for an unrecognized ID.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "PLAIN",
            Self::PlainDictionary => "PLAIN_DICTIONARY",
            Self::Rle => "RLE",
            Self::BitPacked => "BIT_PACKED",
            Self::DeltaBinaryPacked => "DELTA_BINARY_PACKED",
            Self::DeltaLengthByteArray => "DELTA_LENGTH_BYTE_ARRAY",
            Self::DeltaByteArray => "DELTA_BYTE_ARRAY",
            Self::RleDictionary => "RLE_DICTIONARY",
            Self::ByteStreamSplit => "BYTE_STREAM_SPLIT",
            Self::Unknown(_) => "unknown",
        }
    }

    fn read_page_encoding(r: &mut CompactReader<'_>) -> Result<Self, ParquetError> {
        match Self::from(r.read_i32()?) {
            unknown @ Self::Unknown(_) => Err(Unsupported::Encoding(unknown.to_string()).into()),
            encoding => Ok(encoding),
        }
    }
}

/// Schema field repetition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
            other => Err(ParquetError::footer(format!(
                "invalid Parquet repetition type {other}"
            ))),
        }
    }
}

/// Time resolution of `TIME` / `TIMESTAMP` logical types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimeUnit {
    /// Milliseconds.
    Millis,
    /// Microseconds.
    Micros,
    /// Nanoseconds.
    Nanos,
}

/// Precision and scale of a Parquet `DECIMAL` column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DecimalParams {
    /// Total significant digits.
    pub precision: i32,
    /// Digits after the decimal point.
    pub scale: i32,
}

/// Unit and UTC-normalization flag of a Parquet `TIME` or `TIMESTAMP` column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TemporalUnit {
    /// Value resolution.
    pub unit: TimeUnit,
    /// Whether the value is normalized to UTC.
    pub is_adjusted_to_utc: bool,
}

/// Axis-aligned 2D bounding box with named fields (`xmin`, `ymin`, `xmax`, `ymax`).
///
/// Disambiguates Thrift [`GeoBoundingBox`] field order `(xmin, xmax, ymin, ymax)` from
/// GeoParquet / GeoJSON array order `[xmin, ymin, xmax, ymax]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bbox2D {
    /// Minimum X (west) ordinate.
    pub xmin: f64,
    /// Minimum Y (south) ordinate.
    pub ymin: f64,
    /// Maximum X (east) ordinate.
    pub xmax: f64,
    /// Maximum Y (north) ordinate.
    pub ymax: f64,
}

impl Bbox2D {
    /// Construct from `(xmin, ymin, xmax, ymax)`.
    #[inline]
    pub const fn new(xmin: f64, ymin: f64, xmax: f64, ymax: f64) -> Self {
        Self {
            xmin,
            ymin,
            xmax,
            ymax,
        }
    }

    /// Construct from `[xmin, ymin, xmax, ymax]`.
    #[inline]
    pub const fn from_xy_array([xmin, ymin, xmax, ymax]: [f64; 4]) -> Self {
        Self {
            xmin,
            ymin,
            xmax,
            ymax,
        }
    }

    /// Return `[xmin, ymin, xmax, ymax]`.
    #[inline]
    pub const fn to_xy_array(self) -> [f64; 4] {
        [self.xmin, self.ymin, self.xmax, self.ymax]
    }
}

impl From<[f64; 4]> for Bbox2D {
    #[inline]
    fn from(xy: [f64; 4]) -> Self {
        Self::from_xy_array(xy)
    }
}

impl From<Bbox2D> for [f64; 4] {
    #[inline]
    fn from(b: Bbox2D) -> Self {
        b.to_xy_array()
    }
}

impl From<GeoBoundingBox> for Bbox2D {
    #[inline]
    fn from(b: GeoBoundingBox) -> Self {
        b.to_bbox2d()
    }
}

/// Edge interpolation for a Parquet GEOGRAPHY column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EdgeInterpolationAlgorithm {
    /// Spherical interpolation.
    Spherical,
    /// Vincenty interpolation.
    Vincenty,
    /// Thomas interpolation.
    Thomas,
    /// Andoyer interpolation.
    Andoyer,
    /// Karney interpolation.
    Karney,
    /// Unrecognized wire value retained for round trips.
    Unknown(i32),
}

impl From<i32> for EdgeInterpolationAlgorithm {
    fn from(value: i32) -> Self {
        match value {
            0 => Self::Spherical,
            1 => Self::Vincenty,
            2 => Self::Thomas,
            3 => Self::Andoyer,
            4 => Self::Karney,
            other => Self::Unknown(other),
        }
    }
}

impl From<EdgeInterpolationAlgorithm> for i32 {
    fn from(value: EdgeInterpolationAlgorithm) -> Self {
        match value {
            EdgeInterpolationAlgorithm::Spherical => 0,
            EdgeInterpolationAlgorithm::Vincenty => 1,
            EdgeInterpolationAlgorithm::Thomas => 2,
            EdgeInterpolationAlgorithm::Andoyer => 3,
            EdgeInterpolationAlgorithm::Karney => 4,
            EdgeInterpolationAlgorithm::Unknown(v) => v,
        }
    }
}

/// Parquet `LogicalType` annotation on a schema element.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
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
    /// WKB with planar edges.
    Geometry {
        /// CRS declaration, defaulting to OGC:CRS84 when absent.
        crs: Option<String>,
    },
    /// WKB with geodesic edges.
    Geography {
        /// CRS declaration, defaulting to OGC:CRS84 when absent.
        crs: Option<String>,
        /// Edge algorithm, defaulting to spherical when absent.
        algorithm: Option<EdgeInterpolationAlgorithm>,
    },
    /// Logical type this crate does not recognize.
    Other,
}

/// Sort order that column statistics were computed with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColumnOrder {
    /// Statistics follow the type-defined order; min/max are usable.
    TypeDefinedOrder,
    /// Order unknown; min/max must not be trusted for pruning.
    Undefined,
}

/// One element of the flattened, depth-first schema list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaElement {
    pub(crate) name: String,
    pub(crate) physical_type: Option<PhysicalType>,
    pub(crate) type_length: Option<i32>,
    pub(crate) repetition: Option<Repetition>,
    pub(crate) num_children: Option<i32>,
    pub(crate) converted_type: Option<i32>,
    scale: Option<i32>,
    precision: Option<i32>,
    pub(crate) logical_type: Option<LogicalType>,
}

impl SchemaElement {
    /// Field name (the first element is the root message).
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Physical type; `None` for group elements.
    #[inline]
    pub fn physical_type(&self) -> Option<PhysicalType> {
        self.physical_type
    }

    /// Byte width for `FIXED_LEN_BYTE_ARRAY`.
    #[inline]
    pub fn type_length(&self) -> Option<i32> {
        self.type_length
    }

    /// Repetition; `None` for the root (treated as required).
    #[inline]
    pub fn repetition(&self) -> Option<Repetition> {
        self.repetition
    }

    /// Number of child elements for groups.
    #[inline]
    pub fn num_children(&self) -> Option<i32> {
        self.num_children
    }

    /// Raw legacy `ConvertedType` value, if any.
    #[inline]
    pub fn converted_type(&self) -> Option<i32> {
        self.converted_type
    }

    /// Decimal precision and scale, preferring the modern annotation when present.
    #[inline]
    pub fn decimal_params(&self) -> Option<DecimalParams> {
        match self.logical_type {
            Some(LogicalType::Decimal { precision, scale }) => {
                Some(DecimalParams { precision, scale })
            }
            None if self.converted_type == Some(5) => {
                let precision = self.precision?;
                let scale = self.scale.unwrap_or(0);
                (precision > 0 && scale >= 0 && scale <= precision)
                    .then_some(DecimalParams { precision, scale })
            }
            _ => None,
        }
    }

    /// Logical type annotation, if any.
    #[inline]
    pub fn logical_type(&self) -> Option<&LogicalType> {
        self.logical_type.as_ref()
    }
}

/// Flattened leaf descriptor built from the schema, tracking exact repetition and definition
/// depths so nested STRUCT / MAP / LIST columns decode cleanly row-by-row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafColumn {
    pub(crate) leaf_index: usize,
    pub(crate) path: Vec<String>,
    pub(crate) physical_type: PhysicalType,
    pub(crate) type_length: Option<i32>,
    pub(crate) max_def_level: u16,
    pub(crate) max_rep_level: u16,
    /// Definition-level threshold for each repeated ancestor, indexed by `rep_level - 1`.
    pub(crate) repeated_def_levels: Vec<u16>,
    pub(crate) converted_type: Option<i32>,
    pub(crate) decimal_params: Option<DecimalParams>,
    pub(crate) logical_type: Option<LogicalType>,
}

impl LeafColumn {
    /// Zero-based index among leaf columns; matches the column chunk index in each row group.
    #[inline]
    pub fn leaf_index(&self) -> usize {
        self.leaf_index
    }

    /// Full schema path from below the root to this leaf.
    #[inline]
    pub fn path(&self) -> &[String] {
        &self.path
    }

    /// Physical storage type.
    #[inline]
    pub fn physical_type(&self) -> PhysicalType {
        self.physical_type
    }

    /// Byte width for `FIXED_LEN_BYTE_ARRAY`.
    #[inline]
    pub fn type_length(&self) -> Option<i32> {
        self.type_length
    }

    /// Maximum definition level (number of optional/repeated ancestors, inclusive).
    #[inline]
    pub fn max_def_level(&self) -> u16 {
        self.max_def_level
    }

    /// Maximum repetition level (number of repeated ancestors, inclusive).
    #[inline]
    pub fn max_rep_level(&self) -> u16 {
        self.max_rep_level
    }

    /// Definition level at which the innermost repeated entry exists.
    #[inline]
    pub fn repeated_def_level(&self) -> Option<u16> {
        self.repeated_def_levels.last().copied()
    }

    /// Returns `true` when this leaf has a repeated ancestor or is itself repeated.
    #[inline]
    pub fn is_repeated(&self) -> bool {
        self.max_rep_level > 0
    }

    /// Whether a column chunk's declared `num_values` is consistent with its row group's
    /// `num_rows`. Scalar leaves require `num_values == num_rows`; repeated leaves require
    /// `num_values >= num_rows`.
    #[inline]
    pub(crate) fn has_valid_cardinality(&self, num_values: u64, num_rows: u64) -> bool {
        if self.is_repeated() {
            num_values >= num_rows
        } else {
            num_values == num_rows
        }
    }

    /// Raw legacy `ConvertedType` value, if any.
    #[inline]
    pub fn converted_type(&self) -> Option<i32> {
        self.converted_type
    }

    /// Logical type annotation, if any.
    #[inline]
    pub fn logical_type(&self) -> Option<&LogicalType> {
        self.logical_type.as_ref()
    }

    pub(crate) fn path_matches(&self, path: &[&str]) -> bool {
        self.path.len() == path.len() && self.path.iter().zip(path).all(|(a, b)| a == b)
    }

    /// Decimal precision and scale from the modern or converted annotation.
    #[inline]
    pub fn decimal_params(&self) -> Option<DecimalParams> {
        self.decimal_params
    }

    /// Resolution and UTC flag for a modern or converted Parquet `TIME`.
    #[inline]
    pub fn time_unit(&self) -> Option<TemporalUnit> {
        match (&self.logical_type, self.converted_type) {
            (
                Some(LogicalType::Time {
                    unit,
                    is_adjusted_to_utc,
                }),
                _,
            ) => Some(TemporalUnit {
                unit: *unit,
                is_adjusted_to_utc: *is_adjusted_to_utc,
            }),
            (None, Some(7)) => Some(TemporalUnit {
                unit: TimeUnit::Millis,
                is_adjusted_to_utc: true,
            }),
            (None, Some(8)) => Some(TemporalUnit {
                unit: TimeUnit::Micros,
                is_adjusted_to_utc: true,
            }),
            _ => None,
        }
    }

    /// Resolution and UTC flag for a modern or converted Parquet `TIMESTAMP`.
    #[inline]
    pub fn timestamp_unit(&self) -> Option<TemporalUnit> {
        match (&self.logical_type, self.converted_type) {
            (
                Some(LogicalType::Timestamp {
                    unit,
                    is_adjusted_to_utc,
                }),
                _,
            ) => Some(TemporalUnit {
                unit: *unit,
                is_adjusted_to_utc: *is_adjusted_to_utc,
            }),
            (None, Some(9)) => Some(TemporalUnit {
                unit: TimeUnit::Millis,
                is_adjusted_to_utc: true,
            }),
            (None, Some(10)) => Some(TemporalUnit {
                unit: TimeUnit::Micros,
                is_adjusted_to_utc: true,
            }),
            _ => None,
        }
    }

    /// Returns `true` for a modern or converted DATE (days since 1970-01-01).
    #[inline]
    pub fn is_date(&self) -> bool {
        matches!(
            (&self.logical_type, self.converted_type),
            (Some(LogicalType::Date), _) | (None, Some(6))
        )
    }

    /// Returns `true` when this column represents UTF-8 text (`STRING` / `UTF8` / `ENUM` / `JSON`).
    #[inline]
    pub fn is_string(&self) -> bool {
        matches!(
            (&self.logical_type, self.converted_type),
            (
                Some(LogicalType::String | LogicalType::Enum | LogicalType::Json),
                _
            ) | (None, Some(0 | 4 | 19))
        )
    }

    /// Returns `true` when this column has an explicit unsigned integer logical/converted type.
    #[inline]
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
    #[inline]
    pub fn is_decimal(&self) -> bool {
        matches!(self.logical_type, Some(LogicalType::Decimal { .. }))
            || self.converted_type == Some(5)
    }
}

/// Plain-encoded column-chunk bounds, labelled by which Thrift fields they came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bounds<'a> {
    /// No complete min/max pair was recorded.
    Missing,
    /// Deprecated `Statistics.min`/`max` (fields 2/1), whose sort order is writer-defined.
    /// Never use these for pruning.
    Legacy {
        /// Plain-encoded minimum.
        min: &'a [u8],
        /// Plain-encoded maximum.
        max: &'a [u8],
    },
    /// Modern bounds with at least one missing or false exactness flag.
    Enclosing {
        /// Plain-encoded lower bound.
        min: &'a [u8],
        /// Plain-encoded upper bound.
        max: &'a [u8],
    },
    /// Modern min/max pair with both endpoints explicitly marked exact.
    Exact {
        /// Plain-encoded minimum.
        min: &'a [u8],
        /// Plain-encoded maximum.
        max: &'a [u8],
    },
}

#[derive(Debug, Clone, Default)]
pub(crate) enum StoredBounds {
    #[default]
    Missing,
    Legacy(Vec<u8>, Vec<u8>),
    Modern(Vec<u8>, Vec<u8>),
}

/// Column-chunk statistics from Thrift `Statistics`.
#[derive(Debug, Clone, Default)]
pub struct ColumnStats {
    pub(crate) bounds: StoredBounds,
    pub(crate) is_min_value_exact: Option<bool>,
    pub(crate) is_max_value_exact: Option<bool>,
    pub(crate) null_count: Option<u64>,
    pub(crate) nan_count: Option<u64>,
}

impl ColumnStats {
    /// Min/max bounds and the Thrift fields they came from.
    #[inline]
    pub fn bounds(&self) -> Bounds<'_> {
        match &self.bounds {
            StoredBounds::Missing => Bounds::Missing,
            StoredBounds::Legacy(min, max) => Bounds::Legacy { min, max },
            StoredBounds::Modern(min, max)
                if self.is_min_value_exact != Some(true)
                    || self.is_max_value_exact != Some(true) =>
            {
                Bounds::Enclosing { min, max }
            }
            StoredBounds::Modern(min, max) => Bounds::Exact { min, max },
        }
    }

    /// Writer-reported exactness of the modern lower bound, when specified.
    #[inline]
    pub fn is_min_value_exact(&self) -> Option<bool> {
        self.is_min_value_exact
    }

    /// Writer-reported exactness of the modern upper bound, when specified.
    #[inline]
    pub fn is_max_value_exact(&self) -> Option<bool> {
        self.is_max_value_exact
    }

    /// Number of null values, when recorded (negative counts are treated as unrecorded).
    #[inline]
    pub fn null_count(&self) -> Option<u64> {
        self.null_count
    }

    /// Count of NaN values (Thrift `Statistics.nan_count`). Per PARQUET-2249, `None` means NaNs
    /// may be present.
    #[inline]
    pub fn nan_count(&self) -> Option<u64> {
        self.nan_count
    }

    fn modern_bounds(&self, order: ColumnOrder) -> Option<(&[u8], &[u8])> {
        match (self.bounds(), order) {
            (
                Bounds::Exact { min, max } | Bounds::Enclosing { min, max },
                ColumnOrder::TypeDefinedOrder,
            ) => Some((min, max)),
            _ => None,
        }
    }

    /// Decode signed `i64` enclosing bounds (`INT32`, `INT64`, `DATE`, `TIMESTAMP`) when modern
    /// bounds and `ColumnOrder::TypeDefinedOrder` guarantee valid ordering.
    pub(crate) fn min_max_i64(&self, leaf: &LeafColumn, order: ColumnOrder) -> Option<(i64, i64)> {
        // Only interpret integer bits for annotations with a defined integer order.
        let compatible = match leaf.physical_type {
            PhysicalType::Int32 => {
                matches!(
                    leaf.logical_type,
                    None | Some(
                        LogicalType::Integer {
                            bit_width: 8 | 16 | 32,
                            ..
                        } | LogicalType::Date
                            | LogicalType::Time {
                                unit: TimeUnit::Millis,
                                ..
                            }
                    )
                ) && matches!(leaf.converted_type, None | Some(6 | 7 | 11..=13 | 15..=17))
            }
            PhysicalType::Int64 => {
                matches!(
                    leaf.logical_type,
                    None | Some(
                        LogicalType::Integer { bit_width: 64, .. }
                            | LogicalType::Timestamp { .. }
                            | LogicalType::Time {
                                unit: TimeUnit::Micros | TimeUnit::Nanos,
                                ..
                            }
                    )
                ) && matches!(leaf.converted_type, None | Some(8..=10 | 14 | 18))
            }
            _ => false,
        };
        if !compatible {
            return None;
        }
        let (min_b, max_b) = self.modern_bounds(order)?;
        let decode = |raw: &[u8]| -> Option<i64> {
            match leaf.physical_type {
                PhysicalType::Int32 => {
                    let b: [u8; 4] = raw.try_into().ok()?;
                    if leaf.is_unsigned_int() {
                        Some(u32::from_le_bytes(b) as i64)
                    } else {
                        Some(i32::from_le_bytes(b) as i64)
                    }
                }
                PhysicalType::Int64 => {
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

    /// Decode finite IEEE-754 `f64` bounds (`FLOAT`, `DOUBLE`) when modern bounds and
    /// `ColumnOrder::TypeDefinedOrder` guarantee valid ordering and neither bound is `NaN`/infinite.
    pub(crate) fn min_max_f64(&self, leaf: &LeafColumn, order: ColumnOrder) -> Option<(f64, f64)> {
        if leaf.logical_type.is_some() || leaf.converted_type.is_some() {
            return None;
        }
        let (min_b, max_b) = self.modern_bounds(order)?;
        let decode = |raw: &[u8]| -> Option<f64> {
            match leaf.physical_type {
                PhysicalType::Float => Some(f32::from_le_bytes(raw.try_into().ok()?) as f64),
                PhysicalType::Double => Some(f64::from_le_bytes(raw.try_into().ok()?)),
                _ => None,
            }
        };
        let lo = decode(min_b)?;
        let hi = decode(max_b)?;
        (lo.is_finite() && hi.is_finite() && lo <= hi).then_some((lo, hi))
    }

    pub(crate) fn min_max_bytes(
        &self,
        leaf: &LeafColumn,
        order: ColumnOrder,
    ) -> Option<(Vec<u8>, Vec<u8>)> {
        // Annotated binary types (e.g. DECIMAL and FLOAT16) may use a different order.
        if leaf.logical_type.is_some() || leaf.converted_type.is_some() {
            return None;
        }
        let (lo, hi) = self.modern_bounds(order)?;
        match leaf.physical_type {
            PhysicalType::ByteArray => {}
            PhysicalType::FixedLenByteArray => {
                let len = usize::try_from(leaf.type_length?).ok()?;
                if len == 0 || lo.len() != len || hi.len() != len {
                    return None;
                }
            }
            _ => return None,
        }
        (lo <= hi).then(|| (lo.to_vec(), hi.to_vec()))
    }

    /// Decode UTF-8 string bounds (`BYTE_ARRAY`) only when modern bounds and explicit
    /// `ColumnOrder::TypeDefinedOrder` guarantee valid UTF-8 lexicographic ordering.
    pub(crate) fn min_max_str(
        &self,
        leaf: &LeafColumn,
        order: ColumnOrder,
    ) -> Option<(&str, &str)> {
        if leaf.physical_type != PhysicalType::ByteArray || !leaf.is_string() {
            return None;
        }
        let (min_b, max_b) = self.modern_bounds(order)?;
        let lo = std::str::from_utf8(min_b).ok()?;
        let hi = std::str::from_utf8(max_b).ok()?;
        (lo <= hi).then_some((lo, hi))
    }

    /// Decode `BOOLEAN` bounds when modern bounds and `ColumnOrder::TypeDefinedOrder` guarantee
    /// valid ordering.
    pub(crate) fn min_max_bool(
        &self,
        leaf: &LeafColumn,
        order: ColumnOrder,
    ) -> Option<(bool, bool)> {
        if leaf.physical_type != PhysicalType::Boolean
            || leaf.logical_type.is_some()
            || leaf.converted_type.is_some()
        {
            return None;
        }
        let (&[lo], &[hi]) = self.modern_bounds(order)? else {
            return None;
        };
        if lo > 1 || hi > 1 {
            return None;
        }
        let (lo, hi) = (lo != 0, hi != 0);
        (lo <= hi).then_some((lo, hi))
    }
}

/// Coordinate bounds recorded in native geospatial statistics.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct GeoBoundingBox {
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

impl GeoBoundingBox {
    /// Return `[xmin, ymin, xmax, ymax]` in GeoParquet / GeoJSON order.
    #[inline]
    pub const fn to_xy_array(self) -> [f64; 4] {
        [self.xmin, self.ymin, self.xmax, self.ymax]
    }

    /// Convert the XY extent to a typed [`Bbox2D`].
    #[inline]
    pub const fn to_bbox2d(self) -> Bbox2D {
        Bbox2D {
            xmin: self.xmin,
            ymin: self.ymin,
            xmax: self.xmax,
            ymax: self.ymax,
        }
    }
}

/// Native spatial statistics for a column chunk.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GeospatialStatistics {
    /// Bounds of the geometry coordinates, if supplied.
    pub bbox: Option<GeoBoundingBox>,
    /// ISO WKB type codes present in this chunk.
    pub geospatial_types: Vec<i32>,
}

/// Per-chunk column metadata (Thrift `ColumnMetaData`).
///
/// Counts, sizes and offsets are validated non-negative when the footer is parsed.
#[derive(Debug, Clone)]
pub struct ColumnMetaData {
    pub(crate) physical_type: PhysicalType,
    pub(crate) encodings: Vec<Encoding>,
    pub(crate) path_in_schema: Vec<String>,
    pub(crate) codec: CompressionCodec,
    pub(crate) num_values: u64,
    pub(crate) total_uncompressed_size: u64,
    pub(crate) total_compressed_size: u64,
    pub(crate) data_page_offset: u64,
    pub(crate) dictionary_page_offset: Option<u64>,
    pub(crate) statistics: Option<ColumnStats>,
    pub(crate) geospatial_statistics: Option<Box<GeospatialStatistics>>,
}

impl ColumnMetaData {
    /// Parquet 2.11 native spatial statistics, if supplied.
    #[inline]
    pub fn geospatial_statistics(&self) -> Option<&GeospatialStatistics> {
        self.geospatial_statistics.as_deref()
    }

    /// Physical type of the column.
    #[inline]
    pub fn physical_type(&self) -> PhysicalType {
        self.physical_type
    }

    /// Encodings used across this chunk's pages.
    #[inline]
    pub fn encodings(&self) -> &[Encoding] {
        &self.encodings
    }

    /// Schema path of the column.
    #[inline]
    pub fn path_in_schema(&self) -> &[String] {
        &self.path_in_schema
    }

    /// Page compression codec.
    #[inline]
    pub fn codec(&self) -> CompressionCodec {
        self.codec
    }

    /// Number of level entries (values including nulls) in the chunk.
    #[inline]
    pub fn num_values(&self) -> u64 {
        self.num_values
    }

    /// Total uncompressed bytes of all pages, including headers.
    #[inline]
    pub fn total_uncompressed_size(&self) -> u64 {
        self.total_uncompressed_size
    }

    /// Total compressed bytes of all pages, including headers.
    #[inline]
    pub fn total_compressed_size(&self) -> u64 {
        self.total_compressed_size
    }

    /// File offset of the first data page.
    #[inline]
    pub fn data_page_offset(&self) -> u64 {
        self.data_page_offset
    }

    /// File offset of the dictionary page, if any.
    #[inline]
    pub fn dictionary_page_offset(&self) -> Option<u64> {
        self.dictionary_page_offset
    }

    /// Chunk statistics, if any.
    #[inline]
    pub fn statistics(&self) -> Option<&ColumnStats> {
        self.statistics.as_ref()
    }

    /// Validate and return the half-open range covering all pages (dictionary + data) of this
    /// column chunk within `file_len`.
    pub(crate) fn byte_range(&self, file_len: u64) -> Result<ByteRange, ParquetError> {
        let col_label = || {
            if self.path_in_schema.is_empty() {
                String::new()
            } else {
                format!(" for '{}'", self.path_in_schema.join("."))
            }
        };
        let data_off = self.data_page_offset;
        let len = self.total_compressed_size;
        // A dictionary-only empty chunk has no first data page.
        let dictionary_only = self.num_values == 0
            && data_off == 0
            && self.dictionary_page_offset.is_some_and(|offset| offset > 0);
        let mut start = data_off;
        if let Some(dict_off) = self.dictionary_page_offset {
            // fastparquet 0.8 writes `data_page_offset == dictionary_page_offset` for
            // categorical columns; the chunk then simply starts at the dictionary page, which
            // the page walk decodes before the data pages that follow it.
            if !dictionary_only && len > 0 && dict_off > data_off {
                return Err(ParquetError::plan(format!(
                    "Parquet dictionary page offset {dict_off} follows data page offset {data_off}{}",
                    col_label()
                )));
            }
            if dictionary_only || (dict_off > 0 && dict_off < start) {
                start = dict_off;
            }
        }
        let range = ByteRange::from_offset_len(start, len).ok_or_else(|| {
            ParquetError::plan(format!("Parquet column byte range overflow{}", col_label()))
        })?;
        if range.end() > file_len {
            return Err(ParquetError::plan(format!(
                "Parquet column{} byte range {}..{} exceeds file length {file_len}",
                col_label(),
                range.start(),
                range.end()
            )));
        }
        if !dictionary_only && len > 0 && (data_off < range.start() || data_off >= range.end()) {
            return Err(ParquetError::plan(format!(
                "Parquet data page offset {data_off} outside column byte range {}..{}{}",
                range.start(),
                range.end(),
                col_label()
            )));
        }
        Ok(range)
    }
}

/// One column chunk within a row group (Thrift `ColumnChunk`).
#[derive(Debug, Clone)]
pub struct ColumnChunkMetaData {
    pub(crate) encrypted: bool,
    pub(crate) file_path: Option<String>,
    pub(crate) meta_data: Option<ColumnMetaData>,
}

impl ColumnChunkMetaData {
    pub(crate) fn check_inline(&self) -> Result<(), ParquetError> {
        if let Some(path) = &self.file_path {
            return Err(Unsupported::ExternalColumnChunk(path.clone()).into());
        }
        Ok(())
    }

    /// External file holding the chunk; `None` means this file.
    #[inline]
    pub fn file_path(&self) -> Option<&str> {
        self.file_path.as_deref()
    }

    /// Inline column metadata, when present.
    #[inline]
    pub fn meta_data(&self) -> Option<&ColumnMetaData> {
        self.meta_data.as_ref()
    }
}

/// Row-group metadata (Thrift `RowGroup`).
#[derive(Debug, Clone)]
pub struct RowGroupMetaData {
    pub(crate) columns: Vec<ColumnChunkMetaData>,
    pub(crate) total_byte_size: u64,
    pub(crate) num_rows: u64,
}

impl RowGroupMetaData {
    /// Column chunks, one per leaf column in schema order.
    #[inline]
    pub fn columns(&self) -> &[ColumnChunkMetaData] {
        &self.columns
    }

    /// Inline [`ColumnMetaData`] for leaf `leaf_index`, if present.
    #[inline]
    pub fn column(&self, leaf_index: usize) -> Option<&ColumnMetaData> {
        self.columns.get(leaf_index)?.meta_data.as_ref()
    }

    /// Total uncompressed byte size of all column data.
    #[inline]
    pub fn total_byte_size(&self) -> u64 {
        self.total_byte_size
    }

    /// Number of rows in this row group.
    #[inline]
    pub fn num_rows(&self) -> u64 {
        self.num_rows
    }
}

/// Parsed Parquet footer (Thrift `FileMetaData`) plus derived leaf descriptors.
#[derive(Debug, Clone)]
pub struct FileMetaData {
    pub(crate) created_by: Option<String>,
    pub(crate) version: i32,
    pub(crate) schema: Vec<SchemaElement>,
    pub(crate) leaves: Vec<LeafColumn>,
    pub(crate) num_rows: u64,
    pub(crate) row_groups: Vec<RowGroupMetaData>,
    pub(crate) key_value_metadata_raw: Vec<RawKeyValue>,
    pub(crate) key_value_metadata: HashMap<String, String>,
    pub(crate) column_orders: Vec<ColumnOrder>,
}

impl FileMetaData {
    /// Writer identification string from the footer, with invalid UTF-8 replaced by U+FFFD.
    #[inline]
    pub fn created_by(&self) -> Option<&str> {
        self.created_by.as_deref()
    }

    /// Format version written by the producer.
    #[inline]
    pub fn version(&self) -> i32 {
        self.version
    }

    /// Flattened depth-first schema, root first.
    #[inline]
    pub fn schema(&self) -> &[SchemaElement] {
        &self.schema
    }

    /// Leaf columns derived from the schema, in column-chunk order.
    #[inline]
    pub fn leaves(&self) -> &[LeafColumn] {
        &self.leaves
    }

    /// Total number of rows in the file.
    #[inline]
    pub fn num_rows(&self) -> u64 {
        self.num_rows
    }

    /// Row groups in file order.
    #[inline]
    pub fn row_groups(&self) -> &[RowGroupMetaData] {
        &self.row_groups
    }

    /// Footer entries with a UTF-8 key and a present UTF-8 value.
    #[inline]
    pub fn key_value_metadata(&self) -> &HashMap<String, String> {
        &self.key_value_metadata
    }

    /// All footer key/value entries in wire order, including omitted values and non-UTF-8 bytes.
    #[inline]
    pub fn key_value_metadata_bytes(&self) -> &[(Vec<u8>, Option<Vec<u8>>)] {
        &self.key_value_metadata_raw
    }

    /// Last recorded value for a byte key, skipping entries with an omitted value.
    #[inline]
    pub fn key_value_bytes(&self, key: &[u8]) -> Option<&[u8]> {
        self.key_value_metadata_raw
            .iter()
            .rev()
            .filter(|(k, _)| k == key)
            .find_map(|(_, v)| v.as_deref())
    }

    /// Per-leaf statistics sort orders as written; empty when the writer omitted them.
    /// Prefer [`Self::column_order`].
    #[inline]
    pub fn column_orders(&self) -> &[ColumnOrder] {
        &self.column_orders
    }

    /// Find the leaf column whose full schema path equals `path`.
    #[inline]
    pub fn leaf_by_path(&self, path: &[&str]) -> Option<&LeafColumn> {
        self.leaves.iter().find(|leaf| leaf.path_matches(path))
    }

    /// Resolve effective [`ColumnOrder`] for `leaf_index`, honoring the footer `column_orders`
    /// when present. Without a declared order, modern statistics have undefined ordering.
    #[inline]
    pub fn column_order(&self, leaf_index: usize) -> ColumnOrder {
        let Some(leaf) = self.leaves.get(leaf_index) else {
            return ColumnOrder::Undefined;
        };
        if matches!(
            leaf.logical_type,
            Some(LogicalType::Geometry { .. } | LogicalType::Geography { .. })
        ) {
            return ColumnOrder::Undefined;
        }
        self.column_orders
            .get(leaf_index)
            .copied()
            .unwrap_or(ColumnOrder::Undefined)
    }
}

/// Outcome of inspecting a suffix tail of a Parquet file.
#[derive(Debug)]
pub(crate) enum FooterParse {
    /// The tail contained the whole footer, which parsed successfully.
    Complete(FileMetaData),
    /// The Thrift footer starts before the tail; fetch exactly this range.
    NeedBytes(ByteRange),
}

/// Shared footer-size limit applied by every metadata entry point.
fn check_footer_len(meta_len: usize) -> Result<(), ParquetError> {
    if meta_len > MAX_FOOTER_METADATA_BYTES {
        return Err(ParquetError::LimitExceeded(format!(
            "footer length {meta_len} exceeds limit {MAX_FOOTER_METADATA_BYTES}"
        )));
    }
    if meta_len == 0 {
        return Err(ParquetError::footer(format!(
            "invalid Parquet footer length {meta_len} bytes"
        )));
    }
    Ok(())
}

/// Validate that a fetched footer buffer is exactly the `expected` length requested.
pub(crate) fn check_fetched_footer_len(actual: usize, expected: u64) -> Result<(), ParquetError> {
    if actual as u64 != expected {
        return Err(ParquetError::invalid(format!(
            "fetched Parquet footer is {actual} bytes, expected exactly {expected}"
        )));
    }
    Ok(())
}

/// Parse a Parquet `FileMetaData` from a suffix slice `tail` ending at `file_len`.
pub(crate) fn parse_footer_from_tail(
    tail: &[u8],
    file_len: u64,
) -> Result<FooterParse, ParquetError> {
    if file_len < 12 {
        return Err(ParquetError::footer(format!(
            "Parquet file too small ({file_len} bytes)"
        )));
    }
    if tail.len() as u64 > file_len {
        return Err(ParquetError::invalid(format!(
            "tail of {} bytes is longer than the {file_len}-byte file",
            tail.len()
        )));
    }
    let Some((&len_bytes, magic)) = tail
        .len()
        .checked_sub(8)
        .and_then(|at| tail[at..].split_first_chunk::<4>())
    else {
        return Err(ParquetError::footer("Parquet tail buffer < 8 bytes".into()));
    };
    let full_file = tail.len() as u64 == file_len;
    if magic == b"PARE" || (full_file && tail.starts_with(b"PARE")) {
        return Err(Unsupported::EncryptedFooter.into());
    }
    if full_file && !tail.starts_with(PARQUET_MAGIC) {
        return Err(ParquetError::footer(
            "missing leading PAR1 magic bytes".into(),
        ));
    }
    if magic != PARQUET_MAGIC {
        return Err(ParquetError::footer(
            "missing trailing PAR1 magic bytes".into(),
        ));
    }
    let meta_len = u32::from_le_bytes(len_bytes) as usize;
    check_footer_len(meta_len)?;
    let needed_tail = meta_len + 8;
    if (needed_tail as u64).saturating_add(4) > file_len {
        return Err(ParquetError::footer(format!(
            "Parquet footer length {meta_len} exceeds file size {file_len} after 4-byte PAR1 header"
        )));
    }
    if tail.len() < needed_tail {
        let range = ByteRange::from_offset_len(file_len - needed_tail as u64, meta_len as u64)
            .ok_or_else(|| ParquetError::footer("footer range overflow".into()))?;
        return Ok(FooterParse::NeedBytes(range));
    }
    let meta_slice = &tail[tail.len() - needed_tail..tail.len() - 8];
    let meta = parse_file_metadata(meta_slice)?;
    Ok(FooterParse::Complete(meta))
}

fn non_negative(v: i64, what: &str) -> Result<u64, ParquetError> {
    u64::try_from(v).map_err(|_| ParquetError::footer(format!("negative Parquet {what}: {v}")))
}

/// Parse a Thrift-encoded Parquet `FileMetaData` (the footer body without length or magic).
///
/// Rejects inputs larger than [`MAX_FOOTER_METADATA_BYTES`], the same limit
/// `parse_footer_from_tail` enforces on the declared footer length.
pub(crate) fn parse_file_metadata(bytes: &[u8]) -> Result<FileMetaData, ParquetError> {
    check_footer_len(bytes.len())?;
    let mut r = CompactReader::new(bytes);
    let mut version = 0i32;
    let mut schema = Vec::new();
    let mut num_rows = 0i64;
    let mut row_groups = Vec::new();
    let mut kv_raw = Vec::new();
    let mut kv = HashMap::new();
    let mut created_by = None;
    let mut column_orders = Vec::new();

    let mut last = 0i16;
    let mut seen_schema = false;
    let mut seen_row_groups = false;
    let mut seen_kv = false;
    let mut seen_column_orders = false;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => version = r.read_i32()?,
            (2, CompactType::List) => {
                if seen_schema {
                    return Err(ParquetError::footer(
                        "duplicate schema field in FileMetaData".into(),
                    ));
                }
                seen_schema = true;
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::footer(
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
                if elem != CompactType::Struct && !(count == 0 && elem == CompactType::Stop) {
                    return Err(ParquetError::footer(
                        "row_groups must contain structs".into(),
                    ));
                }
                if count > MAX_ROW_GROUPS.saturating_sub(row_groups.len()) {
                    return Err(ParquetError::LimitExceeded(format!(
                        "row group count {} exceeds limit {MAX_ROW_GROUPS}",
                        row_groups.len().saturating_add(count)
                    )));
                }
                if seen_row_groups {
                    return Err(ParquetError::footer(
                        "duplicate row_groups field in FileMetaData".into(),
                    ));
                }
                seen_row_groups = true;
                row_groups.reserve(count.min(4096));
                for _ in 0..count {
                    row_groups.push(read_row_group(&mut r)?);
                }
            }
            (5, CompactType::List) => {
                if seen_kv {
                    return Err(ParquetError::footer(
                        "duplicate key_value_metadata field in FileMetaData".into(),
                    ));
                }
                seen_kv = true;
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct && !(count == 0 && elem == CompactType::Stop) {
                    return Err(ParquetError::footer(
                        "key_value_metadata must contain structs".into(),
                    ));
                }
                for _ in 0..count {
                    let (k, v) = read_key_value(&mut r)?;
                    if let Some(val) = v.as_deref()
                        && let (Ok(k), Ok(v)) = (std::str::from_utf8(&k), std::str::from_utf8(val))
                    {
                        kv.insert(k.to_owned(), v.to_owned());
                    }
                    kv_raw.push((k, v));
                }
            }
            (6, CompactType::Binary) => {
                created_by = Some(String::from_utf8_lossy(r.read_binary()?).into_owned())
            }
            (7, CompactType::List) => {
                if seen_column_orders {
                    return Err(ParquetError::footer(
                        "duplicate column_orders field in FileMetaData".into(),
                    ));
                }
                seen_column_orders = true;
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct && !(count == 0 && elem == CompactType::Stop) {
                    return Err(ParquetError::footer(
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
    validate_row_groups(&row_groups, &leaves, num_rows)?;
    Ok(FileMetaData {
        created_by,
        version,
        schema,
        leaves,
        num_rows: non_negative(num_rows, "file num_rows")?,
        row_groups,
        key_value_metadata_raw: kv_raw,
        key_value_metadata: kv,
        column_orders,
    })
}

/// Check the file row total and match each inline column chunk to its schema leaf by ordinal.
fn validate_row_groups(
    row_groups: &[RowGroupMetaData],
    leaves: &[LeafColumn],
    file_rows: i64,
) -> Result<(), ParquetError> {
    let mut rows = 0i64;
    for (rg_idx, rg) in row_groups.iter().enumerate() {
        if rg.columns.len() != leaves.len() {
            return Err(ParquetError::footer(format!(
                "row group {rg_idx} has {} column chunks for {} schema leaves",
                rg.columns.len(),
                leaves.len()
            )));
        }
        // Each row count was read from a nonnegative Thrift i64.
        rows = rows
            .checked_add(rg.num_rows as i64)
            .ok_or_else(|| ParquetError::footer("row group num_rows sum overflows i64".into()))?;
        for (chunk, leaf) in rg.columns.iter().zip(leaves) {
            chunk.check_inline()?;
            let Some(cm) = &chunk.meta_data else { continue };
            if cm.path_in_schema != leaf.path || cm.physical_type != leaf.physical_type {
                return Err(ParquetError::footer(format!(
                    "row group {rg_idx} column chunk {} ('{}', {:?}) does not match schema leaf '{}' ({:?})",
                    leaf.leaf_index,
                    cm.path_in_schema.join("."),
                    cm.physical_type,
                    leaf.path.join("."),
                    leaf.physical_type
                )));
            }
        }
    }
    if rows != file_rows {
        return Err(ParquetError::footer(format!(
            "file num_rows {file_rows} differs from row group sum {rows}"
        )));
    }
    Ok(())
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
    let mut scale = None;
    let mut precision = None;
    let mut logical_type = None;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => physical_type = Some(PhysicalType::from(r.read_i32()?)),
            (2, CompactType::I32) => type_length = Some(r.read_i32()?),
            (3, CompactType::I32) => repetition = Some(Repetition::from_i32(r.read_i32()?)?),
            (4, CompactType::Binary) => name = r.read_string()?,
            (5, CompactType::I32) => num_children = Some(r.read_i32()?),
            (6, CompactType::I32) => converted_type = Some(r.read_i32()?),
            (7, CompactType::I32) => scale = Some(r.read_i32()?),
            (8, CompactType::I32) => precision = Some(r.read_i32()?),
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
        scale,
        precision,
        logical_type,
    })
}

fn read_logical_type(r: &mut CompactReader<'_>) -> Result<LogicalType, ParquetError> {
    let mut last = 0i16;
    let mut out: Option<LogicalType> = None;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        if out.is_some() {
            return Err(ParquetError::footer(
                "LogicalType union has multiple members".into(),
            ));
        }
        let member = match (fid, wire) {
            (1, CompactType::Struct) => {
                r.skip_value(wire)?;
                LogicalType::String
            }
            (2, CompactType::Struct) => {
                r.skip_value(wire)?;
                LogicalType::Map
            }
            (3, CompactType::Struct) => {
                r.skip_value(wire)?;
                LogicalType::List
            }
            (4, CompactType::Struct) => {
                r.skip_value(wire)?;
                LogicalType::Enum
            }
            (5, CompactType::Struct) => {
                let mut dl = 0i16;
                let mut scale = None;
                let mut precision = None;
                while let Some((dfid, dwire)) = r.read_field_header(&mut dl)? {
                    match (dfid, dwire) {
                        (1, CompactType::I32) => scale = Some(r.read_i32()?),
                        (2, CompactType::I32) => precision = Some(r.read_i32()?),
                        (_, w) => r.skip_value(w)?,
                    }
                }
                let scale = scale.ok_or_else(|| {
                    ParquetError::footer("DecimalType missing required scale field".into())
                })?;
                let precision = precision.ok_or_else(|| {
                    ParquetError::footer("DecimalType missing required precision field".into())
                })?;
                if precision <= 0 || scale < 0 || scale > precision {
                    return Err(ParquetError::footer(format!(
                        "invalid DecimalType parameters: precision={precision}, scale={scale}"
                    )));
                }
                LogicalType::Decimal { scale, precision }
            }
            (6, CompactType::Struct) => {
                r.skip_value(wire)?;
                LogicalType::Date
            }
            (7 | 8, CompactType::Struct) => {
                let (is_adjusted_to_utc, unit) = read_time_or_timestamp_type(r)?;
                match unit {
                    Some(unit) if fid == 7 => LogicalType::Time {
                        is_adjusted_to_utc,
                        unit,
                    },
                    Some(unit) => LogicalType::Timestamp {
                        is_adjusted_to_utc,
                        unit,
                    },
                    None => LogicalType::Other,
                }
            }
            (10, CompactType::Struct) => {
                let mut il = 0i16;
                let mut bit_width = None;
                let mut is_signed = None;
                while let Some((ifid, iwire)) = r.read_field_header(&mut il)? {
                    match (ifid, iwire) {
                        (1, CompactType::Byte) => bit_width = Some(r.read_u8()? as i8),
                        (2, CompactType::BoolTrue) => is_signed = Some(true),
                        (2, CompactType::BoolFalse) => is_signed = Some(false),
                        (_, w) => r.skip_value(w)?,
                    }
                }
                let bit_width = bit_width.ok_or_else(|| {
                    ParquetError::footer("IntType missing required bitWidth field".into())
                })?;
                let is_signed = is_signed.ok_or_else(|| {
                    ParquetError::footer("IntType missing required isSigned field".into())
                })?;
                if !matches!(bit_width, 8 | 16 | 32 | 64) {
                    return Err(ParquetError::footer(format!(
                        "invalid IntType bitWidth: {bit_width}"
                    )));
                }
                LogicalType::Integer {
                    bit_width,
                    is_signed,
                }
            }
            (11, CompactType::Struct) => {
                r.skip_value(wire)?;
                LogicalType::Unknown
            }
            (12, CompactType::Struct) => {
                r.skip_value(wire)?;
                LogicalType::Json
            }
            (13, CompactType::Struct) => {
                r.skip_value(wire)?;
                LogicalType::Bson
            }
            (14, CompactType::Struct) => {
                r.skip_value(wire)?;
                LogicalType::Uuid
            }
            (15, CompactType::Struct) => {
                r.skip_value(wire)?;
                LogicalType::Float16
            }
            (17 | 18, CompactType::Struct) => {
                let mut nested = 0;
                let mut crs = None;
                let mut algorithm = None;
                while let Some(field) = r.read_field_header(&mut nested)? {
                    match field {
                        (1, CompactType::Binary) => crs = Some(r.read_string()?),
                        (2, CompactType::I32) if fid == 18 => {
                            algorithm = Some(r.read_i32()?.into())
                        }
                        (_, w) => r.skip_value(w)?,
                    }
                }
                if fid == 17 {
                    LogicalType::Geometry { crs }
                } else {
                    LogicalType::Geography { crs, algorithm }
                }
            }
            (_, w) => {
                r.skip_value(w)?;
                LogicalType::Other
            }
        };
        out = Some(member);
    }
    out.ok_or_else(|| ParquetError::footer("LogicalType union has no member".into()))
}

fn read_time_or_timestamp_type(
    r: &mut CompactReader<'_>,
) -> Result<(bool, Option<TimeUnit>), ParquetError> {
    let mut last = 0i16;
    let mut is_adjusted_to_utc = None;
    let mut unit: Option<Option<TimeUnit>> = None;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::BoolTrue) => is_adjusted_to_utc = Some(true),
            (1, CompactType::BoolFalse) => is_adjusted_to_utc = Some(false),
            (2, CompactType::Struct) => {
                let mut ul = 0i16;
                let mut seen_unit_member = false;
                let mut parsed_unit = None;
                while let Some((ufid, uwire)) = r.read_field_header(&mut ul)? {
                    if seen_unit_member {
                        return Err(ParquetError::footer(
                            "TimeUnit union has multiple members".into(),
                        ));
                    }
                    seen_unit_member = true;
                    r.skip_value(uwire)?;
                    parsed_unit = match (ufid, uwire) {
                        (1, CompactType::Struct) => Some(TimeUnit::Millis),
                        (2, CompactType::Struct) => Some(TimeUnit::Micros),
                        (3, CompactType::Struct) => Some(TimeUnit::Nanos),
                        (1..=3, _) => {
                            return Err(ParquetError::footer(
                                "invalid TimeUnit member wire type".into(),
                            ));
                        }
                        _ => None,
                    };
                }
                if !seen_unit_member {
                    return Err(ParquetError::footer("TimeUnit union has no member".into()));
                }
                unit = Some(parsed_unit);
            }
            (_, w) => r.skip_value(w)?,
        }
    }
    let is_adjusted_to_utc = is_adjusted_to_utc.ok_or_else(|| {
        ParquetError::footer("Time/Timestamp missing required isAdjustedToUTC field".into())
    })?;
    let unit = unit
        .ok_or_else(|| ParquetError::footer("Time/Timestamp missing required unit field".into()))?;
    Ok((is_adjusted_to_utc, unit))
}

type RawKeyValue = (Vec<u8>, Option<Vec<u8>>);

fn read_key_value(r: &mut CompactReader<'_>) -> Result<RawKeyValue, ParquetError> {
    let mut last = 0i16;
    let mut key = Vec::new();
    let mut val = None;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Binary) => key = r.read_binary()?.to_vec(),
            (2, CompactType::Binary) => val = Some(r.read_binary()?.to_vec()),
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok((key, val))
}

fn read_row_group(r: &mut CompactReader<'_>) -> Result<RowGroupMetaData, ParquetError> {
    let mut last = 0i16;
    let mut columns = Vec::new();
    let mut seen_columns = false;
    let mut total_byte_size = 0i64;
    let mut num_rows = 0i64;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::List) => {
                if seen_columns {
                    return Err(ParquetError::footer(
                        "duplicate columns field in RowGroup".into(),
                    ));
                }
                seen_columns = true;
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Struct {
                    return Err(ParquetError::footer("columns must contain structs".into()));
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
        total_byte_size: non_negative(total_byte_size, "row group total_byte_size")?,
        num_rows: non_negative(num_rows, "row group num_rows")?,
    })
}

fn read_column_chunk(r: &mut CompactReader<'_>) -> Result<ColumnChunkMetaData, ParquetError> {
    let mut last = 0i16;
    let mut encrypted = false;
    let mut file_path = None;
    let mut meta_data = None;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Binary) => file_path = Some(r.read_string()?),
            (3, CompactType::Struct) => meta_data = Some(read_column_metadata(r)?),
            (8, CompactType::Struct) | (9, CompactType::Binary) => {
                encrypted = true;
                r.skip_value(wire)?;
            }
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok(ColumnChunkMetaData {
        encrypted,
        file_path,
        meta_data,
    })
}

fn read_column_metadata(r: &mut CompactReader<'_>) -> Result<ColumnMetaData, ParquetError> {
    let mut last = 0i16;
    let mut physical_type = None;
    let mut encodings = Vec::new();
    let mut seen_encodings = false;
    let mut path_in_schema = Vec::new();
    let mut seen_path = false;
    let mut codec = None;
    let mut num_values = None;
    let mut total_uncompressed_size = None;
    let mut total_compressed_size = None;
    let mut data_page_offset = None;
    let mut dictionary_page_offset = None;
    let mut statistics = None;
    let mut geospatial_statistics = None;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => physical_type = Some(PhysicalType::from(r.read_i32()?)),
            (2, CompactType::List) => {
                if seen_encodings {
                    return Err(ParquetError::footer(
                        "duplicate encodings field in ColumnMetaData".into(),
                    ));
                }
                seen_encodings = true;
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::I32 && !(count == 0 && elem == CompactType::Stop) {
                    return Err(ParquetError::footer("encodings list must be I32".into()));
                }
                for _ in 0..count {
                    encodings.push(Encoding::from(r.read_i32()?));
                }
            }
            (3, CompactType::List) => {
                if seen_path {
                    return Err(ParquetError::footer(
                        "duplicate path_in_schema field in ColumnMetaData".into(),
                    ));
                }
                seen_path = true;
                let (elem, count) = r.read_list_header()?;
                if elem != CompactType::Binary {
                    return Err(ParquetError::footer("path_in_schema must be Binary".into()));
                }
                for _ in 0..count {
                    path_in_schema.push(r.read_string()?);
                }
            }
            (4, CompactType::I32) => codec = Some(CompressionCodec::from(r.read_i32()?)),
            (5, CompactType::I64) => num_values = Some(r.read_i64()?),
            (6, CompactType::I64) => total_uncompressed_size = Some(r.read_i64()?),
            (7, CompactType::I64) => total_compressed_size = Some(r.read_i64()?),
            (9, CompactType::I64) => data_page_offset = Some(r.read_i64()?),
            (11, CompactType::I64) => dictionary_page_offset = Some(r.read_i64()?),
            (12, CompactType::Struct) => statistics = Some(read_statistics(r)?),
            (17, CompactType::Struct) => {
                geospatial_statistics = Some(Box::new(read_geospatial_statistics(r)?))
            }
            (_, w) => r.skip_value(w)?,
        }
    }

    let physical_type = physical_type
        .ok_or_else(|| ParquetError::footer("ColumnMetaData missing required type field".into()))?;
    if !seen_encodings {
        return Err(ParquetError::footer(
            "ColumnMetaData missing required encodings field".into(),
        ));
    }
    if !seen_path {
        return Err(ParquetError::footer(
            "ColumnMetaData missing required path_in_schema field".into(),
        ));
    }
    let codec = codec.ok_or_else(|| {
        ParquetError::footer("ColumnMetaData missing required codec field".into())
    })?;
    let num_values = num_values.ok_or_else(|| {
        ParquetError::footer("ColumnMetaData missing required num_values field".into())
    })?;
    let total_uncompressed_size = total_uncompressed_size.ok_or_else(|| {
        ParquetError::footer("ColumnMetaData missing required total_uncompressed_size field".into())
    })?;
    let total_compressed_size = total_compressed_size.ok_or_else(|| {
        ParquetError::footer("ColumnMetaData missing required total_compressed_size field".into())
    })?;
    let data_page_offset = data_page_offset.ok_or_else(|| {
        ParquetError::footer("ColumnMetaData missing required data_page_offset field".into())
    })?;

    Ok(ColumnMetaData {
        physical_type,
        encodings,
        path_in_schema,
        codec,
        num_values: non_negative(num_values, "column num_values")?,
        total_uncompressed_size: non_negative(total_uncompressed_size, "uncompressed column size")?,
        total_compressed_size: non_negative(total_compressed_size, "compressed column size")?,
        data_page_offset: non_negative(data_page_offset, "data page offset")?,
        dictionary_page_offset: dictionary_page_offset
            .map(|o| non_negative(o, "dictionary page offset"))
            .transpose()?,
        statistics,
        geospatial_statistics,
    })
}

fn read_geospatial_statistics(
    r: &mut CompactReader<'_>,
) -> Result<GeospatialStatistics, ParquetError> {
    let mut stats = GeospatialStatistics::default();
    let mut seen_types = false;
    let mut last = 0;
    while let Some(field) = r.read_field_header(&mut last)? {
        match field {
            (1, CompactType::Struct) => stats.bbox = Some(read_geo_bbox(r)?),
            (2, CompactType::List) => {
                if seen_types {
                    return Err(ParquetError::footer(
                        "duplicate geospatial_types field in GeospatialStatistics".into(),
                    ));
                }
                seen_types = true;
                let (elem, len) = r.read_list_header()?;
                if elem != CompactType::I32 && !(len == 0 && elem == CompactType::Stop) {
                    return Err(ParquetError::footer("geospatial_types must be I32".into()));
                }
                for _ in 0..len {
                    stats.geospatial_types.push(r.read_i32()?);
                }
            }
            (_, w) => r.skip_value(w)?,
        }
    }
    Ok(stats)
}

fn read_geo_bbox(r: &mut CompactReader<'_>) -> Result<GeoBoundingBox, ParquetError> {
    let mut axes = [None; 8];
    let mut last = 0;
    while let Some((id, wire)) = r.read_field_header(&mut last)? {
        if (1..=8).contains(&id) && wire == CompactType::Double {
            let mut word = [0; 8];
            word.copy_from_slice(r.read_bytes(8)?);
            axes[(id - 1) as usize] = Some(f64::from_le_bytes(word));
        } else {
            r.skip_value(wire)?;
        }
    }
    let [
        Some(xmin),
        Some(xmax),
        Some(ymin),
        Some(ymax),
        zmin,
        zmax,
        mmin,
        mmax,
    ] = axes
    else {
        return Err(ParquetError::footer(
            "missing required geospatial bbox ordinate".into(),
        ));
    };
    Ok(GeoBoundingBox {
        xmin,
        xmax,
        ymin,
        ymax,
        zmin,
        zmax,
        mmin,
        mmax,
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
    let mut is_max_value_exact = None;
    let mut is_min_value_exact = None;

    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::Binary) => old_max = Some(r.read_binary()?.to_vec()),
            (2, CompactType::Binary) => old_min = Some(r.read_binary()?.to_vec()),
            (3, CompactType::I64) => null_count = Some(r.read_i64()?),
            (5, CompactType::Binary) => max_value = Some(r.read_binary()?.to_vec()),
            (6, CompactType::Binary) => min_value = Some(r.read_binary()?.to_vec()),
            (7, CompactType::BoolTrue | CompactType::BoolFalse) => {
                is_max_value_exact = Some(wire == CompactType::BoolTrue)
            }
            (8, CompactType::BoolTrue | CompactType::BoolFalse) => {
                is_min_value_exact = Some(wire == CompactType::BoolTrue)
            }
            (9, CompactType::I64) => nan_count = Some(r.read_i64()?),
            (_, w) => r.skip_value(w)?,
        }
    }

    // Bounds come from exactly one source: the v2 `min_value`/`max_value` pair when either is
    // present, otherwise the deprecated `min`/`max` pair. Never mix the two; a pair missing
    // either half carries no usable bounds.
    let bounds = if min_value.is_some() || max_value.is_some() {
        match (min_value, max_value) {
            (Some(min), Some(max)) => StoredBounds::Modern(min, max),
            _ => StoredBounds::Missing,
        }
    } else {
        match (old_min, old_max) {
            (Some(min), Some(max)) => StoredBounds::Legacy(min, max),
            _ => StoredBounds::Missing,
        }
    };
    Ok(ColumnStats {
        bounds,
        is_max_value_exact,
        is_min_value_exact,
        null_count: null_count.and_then(|n| u64::try_from(n).ok()),
        nan_count: nan_count.and_then(|n| u64::try_from(n).ok()),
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
                ParquetError::footer(format!("negative Parquet schema num_children: {n_kids}"))
            })?;
            total_children = total_children.checked_add(n).ok_or_else(|| {
                ParquetError::footer("Parquet schema num_children total overflow".into())
            })?;
        }
    }
    if total_children > schema.len() - 1 {
        return Err(ParquetError::footer(format!(
            "Parquet schema declares {total_children} children across {} elements",
            schema.len()
        )));
    }

    let root_children = schema[0].num_children.unwrap_or(0) as usize;

    struct SchemaFrame {
        remaining_children: usize,
        def_depth: u16,
        rep_depth: u16,
        pushed_rep_def: bool,
        pushed_name: bool,
    }

    let mut stack = Vec::with_capacity(16);
    stack.push(SchemaFrame {
        remaining_children: root_children,
        def_depth: 0,
        rep_depth: 0,
        pushed_rep_def: false,
        pushed_name: false,
    });
    let mut idx = 1usize;
    let mut path: Vec<String> = Vec::new();
    let mut repeated_def_levels: Vec<u16> = Vec::new();
    // Bytes of the current ancestor path (names + one `String` header per component).
    let mut path_bytes = 0usize;
    // Aggregate bytes charged across every materialized leaf path.
    let mut total_path_bytes = 0usize;
    let mut leaves = Vec::new();

    while let Some(top) = stack.last_mut() {
        if top.remaining_children == 0 {
            let pushed_name = top.pushed_name;
            let pushed_rep_def = top.pushed_rep_def;
            stack.pop();
            if pushed_rep_def {
                repeated_def_levels.pop();
            }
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
            .ok_or_else(|| ParquetError::footer("truncated Parquet schema tree".into()))?;
        idx += 1;

        let (d, r) = match elem.repetition.unwrap_or(Repetition::Required) {
            Repetition::Required => (parent_def, parent_rep),
            Repetition::Optional => (
                parent_def.checked_add(1).ok_or_else(|| {
                    ParquetError::footer("Parquet schema definition level overflow".into())
                })?,
                parent_rep,
            ),
            Repetition::Repeated => (
                parent_def.checked_add(1).ok_or_else(|| {
                    ParquetError::footer("Parquet schema definition level overflow".into())
                })?,
                parent_rep.checked_add(1).ok_or_else(|| {
                    ParquetError::footer("Parquet schema repetition level overflow".into())
                })?,
            ),
        };

        let is_repeated_step = r > parent_rep;
        if let Some(n_kids) = elem.num_children
            && n_kids > 0
        {
            if depth >= MAX_SCHEMA_DEPTH {
                return Err(ParquetError::LimitExceeded(format!(
                    "Parquet schema nesting depth exceeds limit {MAX_SCHEMA_DEPTH}"
                )));
            }
            path_bytes += elem.name.len() + size_of::<String>();
            path.push(elem.name.clone());
            if is_repeated_step {
                repeated_def_levels.push(d);
            }
            stack.push(SchemaFrame {
                remaining_children: n_kids as usize,
                def_depth: d,
                rep_depth: r,
                pushed_rep_def: is_repeated_step,
                pushed_name: true,
            });
        } else if let Some(ptype) = elem.physical_type {
            let leaf_path_bytes = path_bytes + elem.name.len() + size_of::<String>();
            total_path_bytes = total_path_bytes
                .checked_add(leaf_path_bytes)
                .filter(|&t| t <= MAX_SCHEMA_PATH_BYTES)
                .ok_or_else(|| {
                    ParquetError::LimitExceeded(format!(
                        "Parquet schema leaf paths exceed aggregate limit {MAX_SCHEMA_PATH_BYTES} bytes"
                    ))
                })?;
            path.push(elem.name.clone());
            if is_repeated_step {
                repeated_def_levels.push(d);
            }
            let leaf_index = leaves.len();
            leaves.push(LeafColumn {
                leaf_index,
                path: path.clone(),
                physical_type: ptype,
                type_length: elem.type_length,
                max_def_level: d,
                max_rep_level: r,
                repeated_def_levels: repeated_def_levels.clone(),
                converted_type: elem.converted_type,
                decimal_params: elem.decimal_params(),
                logical_type: elem.logical_type.clone(),
            });
            if is_repeated_step {
                repeated_def_levels.pop();
            }
            path.pop();
        }
    }

    if idx != schema.len() {
        return Err(ParquetError::footer(format!(
            "schema tree consumed {idx} of {} elements",
            schema.len()
        )));
    }
    Ok(leaves)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageType {
    DataPage,
    IndexPage,
    DictionaryPage,
    DataPageV2,
}

/// Parsed Thrift `PageHeader` body. The variant is the page type, so a header can never carry
/// a type tag that disagrees with its body.
#[derive(Debug, Clone)]
pub(crate) enum PageHeaderKind {
    /// `DataPageHeader` (v1).
    Data {
        def_encoding: Encoding,
        rep_encoding: Encoding,
        num_values: usize,
        encoding: Encoding,
    },
    /// `DictionaryPageHeader`.
    Dictionary {
        num_values: usize,
        encoding: Encoding,
    },
    /// `DataPageHeaderV2`.
    ///
    /// `num_nulls` and `num_rows` are validated against `num_values` but not kept: like
    /// parquet-cpp and arrow-rs, decoding takes nulls and row boundaries from the levels.
    DataV2 {
        num_values: usize,
        encoding: Encoding,
        def_levels_byte_len: usize,
        rep_levels_byte_len: usize,
        is_compressed: bool,
    },
    /// Index page (skipped).
    Index,
}

/// Parsed Thrift `PageHeader`.
#[derive(Debug, Clone)]
pub(crate) struct PageHeader {
    pub(crate) crc: Option<u32>,
    pub(crate) uncompressed_page_size: usize,
    pub(crate) compressed_page_size: usize,
    pub(crate) kind: PageHeaderKind,
}

/// Parse a Thrift `PageHeader` from the start of `bytes`, returning it and the number of header bytes consumed.
pub(crate) fn read_page_header(bytes: &[u8]) -> Result<(PageHeader, usize), ParquetError> {
    read_page_header_inner(bytes).map_err(|e| e.at_stage(crate::Stage::PageHeader))
}

fn read_page_header_inner(bytes: &[u8]) -> Result<(PageHeader, usize), ParquetError> {
    let mut r = CompactReader::new(bytes);
    let mut crc = None;
    let mut page_type = None;
    let mut uncompressed_page_size = None;
    let mut compressed_page_size = None;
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
                        return Err(Unsupported::Type(format!("page type {other}")).into());
                    }
                });
            }
            (2, CompactType::I32) => uncompressed_page_size = Some(r.read_i32()?),
            (3, CompactType::I32) => compressed_page_size = Some(r.read_i32()?),
            (4, CompactType::I32) => crc = Some(r.read_i32()? as u32),
            (5..=8, CompactType::Struct) => {
                if body.is_some() {
                    return Err(ParquetError::page_header(
                        "multiple Parquet page header bodies".into(),
                    ));
                }
                body = Some(match fid {
                    5 | 7 => read_v1_or_dict_page_header(&mut r, fid == 7)?,
                    6 => {
                        r.skip_value(wire)?;
                        PageHeaderKind::Index
                    }
                    _ => read_data_page_header_v2(&mut r)?,
                });
            }
            (_, w) => r.skip_value(w)?,
        }
    }

    let uncompressed_page_size = uncompressed_page_size.ok_or_else(|| {
        ParquetError::page_header("PageHeader missing required uncompressed_page_size field".into())
    })?;
    let compressed_page_size = compressed_page_size.ok_or_else(|| {
        ParquetError::page_header("PageHeader missing required compressed_page_size field".into())
    })?;
    let (Ok(uncompressed_page_size), Ok(compressed_page_size)) = (
        usize::try_from(uncompressed_page_size),
        usize::try_from(compressed_page_size),
    ) else {
        return Err(ParquetError::page_header(
            "negative Parquet page size".into(),
        ));
    };
    let kind = match (page_type, body) {
        (Some(PageType::DataPage), Some(kind @ PageHeaderKind::Data { .. }))
        | (Some(PageType::DictionaryPage), Some(kind @ PageHeaderKind::Dictionary { .. }))
        | (Some(PageType::DataPageV2), Some(kind @ PageHeaderKind::DataV2 { .. })) => kind,
        (Some(PageType::IndexPage), None | Some(PageHeaderKind::Index)) => PageHeaderKind::Index,
        (None, _) => {
            return Err(ParquetError::page_header(
                "missing Parquet page type".into(),
            ));
        }
        (Some(tag), _) => {
            return Err(ParquetError::page_header(format!(
                "missing or mismatched header for {tag:?}"
            )));
        }
    };

    Ok((
        PageHeader {
            crc,
            uncompressed_page_size,
            compressed_page_size,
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
    let mut num_values = None;
    let mut encoding = None;
    let mut def_encoding = None;
    let mut rep_encoding = None;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => num_values = Some(r.read_i32()?),
            (2, CompactType::I32) => encoding = Some(Encoding::read_page_encoding(r)?),
            (3, CompactType::I32) if !dictionary => {
                def_encoding = Some(Encoding::read_page_encoding(r)?)
            }
            (4, CompactType::I32) if !dictionary => {
                rep_encoding = Some(Encoding::read_page_encoding(r)?)
            }
            (_, w) => r.skip_value(w)?,
        }
    }
    let num_values = num_values.ok_or_else(|| {
        ParquetError::page_header("page header missing required num_values field".into())
    })?;
    let encoding = encoding.ok_or_else(|| {
        ParquetError::page_header("page header missing required encoding field".into())
    })?;
    let num_values = usize::try_from(num_values).map_err(|_| {
        ParquetError::page_header(format!("negative Parquet page num_values: {num_values}"))
    })?;
    Ok(if dictionary {
        PageHeaderKind::Dictionary {
            num_values,
            encoding,
        }
    } else {
        let def_encoding = def_encoding.ok_or_else(|| {
            ParquetError::page_header(
                "DataPageHeader missing required definition_level_encoding field".into(),
            )
        })?;
        let rep_encoding = rep_encoding.ok_or_else(|| {
            ParquetError::page_header(
                "DataPageHeader missing required repetition_level_encoding field".into(),
            )
        })?;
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
    let mut num_values = None;
    let mut num_nulls = None;
    let mut num_rows = None;
    let mut encoding = None;
    let mut def_len = None;
    let mut rep_len = None;
    let mut is_compressed = true;
    while let Some((fid, wire)) = r.read_field_header(&mut last)? {
        match (fid, wire) {
            (1, CompactType::I32) => num_values = Some(r.read_i32()?),
            (2, CompactType::I32) => num_nulls = Some(r.read_i32()?),
            (3, CompactType::I32) => num_rows = Some(r.read_i32()?),
            (4, CompactType::I32) => encoding = Some(Encoding::read_page_encoding(r)?),
            (5, CompactType::I32) => def_len = Some(r.read_i32()?),
            (6, CompactType::I32) => rep_len = Some(r.read_i32()?),
            (7, CompactType::BoolTrue) => is_compressed = true,
            (7, CompactType::BoolFalse) => is_compressed = false,
            (_, w) => r.skip_value(w)?,
        }
    }
    let num_values = num_values.ok_or_else(|| {
        ParquetError::page_header("DataPageHeaderV2 missing required num_values field".into())
    })?;
    let num_nulls = num_nulls.ok_or_else(|| {
        ParquetError::page_header("DataPageHeaderV2 missing required num_nulls field".into())
    })?;
    let num_rows = num_rows.ok_or_else(|| {
        ParquetError::page_header("DataPageHeaderV2 missing required num_rows field".into())
    })?;
    let encoding = encoding.ok_or_else(|| {
        ParquetError::page_header("DataPageHeaderV2 missing required encoding field".into())
    })?;
    let def_len = def_len.ok_or_else(|| {
        ParquetError::page_header(
            "DataPageHeaderV2 missing required definition_levels_byte_length field".into(),
        )
    })?;
    let rep_len = rep_len.ok_or_else(|| {
        ParquetError::page_header(
            "DataPageHeaderV2 missing required repetition_levels_byte_length field".into(),
        )
    })?;
    if !(0..=num_values).contains(&num_nulls) || !(0..=num_values).contains(&num_rows) {
        return Err(ParquetError::page_header(format!(
            "inconsistent DataPageV2 counts: num_values={num_values}, num_nulls={num_nulls}, num_rows={num_rows}"
        )));
    }
    let def_levels_byte_len = usize::try_from(def_len).map_err(|_| {
        ParquetError::page_header(format!(
            "negative Parquet DataPageV2 def_levels_byte_len: {def_len}"
        ))
    })?;
    let rep_levels_byte_len = usize::try_from(rep_len).map_err(|_| {
        ParquetError::page_header(format!(
            "negative Parquet DataPageV2 rep_levels_byte_len: {rep_len}"
        ))
    })?;
    Ok(PageHeaderKind::DataV2 {
        num_values: num_values as usize,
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

#[cfg(test)]
mod thrift_validation_tests;

#[test]
fn schema_descriptors_support_equality() {
    fn assert_eq_traits<T: PartialEq + Eq>() {}

    assert_eq_traits::<SchemaElement>();
    assert_eq_traits::<LeafColumn>();
}
