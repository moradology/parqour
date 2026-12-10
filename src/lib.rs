#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]
#![cfg_attr(docsrs, feature(doc_cfg))]
//! Minimal, pure-Rust, sans-IO Apache Parquet reader and writer.
//!
//! Avoids the heavy `arrow` / `parquet` / `thrift` crate trees while supporting:
//! - Ranged footer open (`PAR1` + 4-byte metadata length) via a speculative suffix read
//! - Row-group column byte-range planning and statistics-based pruning
//! - `UNCOMPRESSED`, `SNAPPY`, `GZIP`, `BROTLI`, `ZSTD`, `LZ4_RAW` (and read-only Hadoop `LZO` and legacy `LZ4`) pages (`DataPage` v1, `DataPageV2`,
//!   `DictionaryPage`)
//! - `PLAIN`, `RLE_DICTIONARY` / `PLAIN_DICTIONARY`, `RLE`, `BYTE_STREAM_SPLIT`, and `DELTA_*` encodings
//! - Flat scalar columns, nested `STRUCT`s (`bbox.{xmin,ymin,xmax,ymax}`), `LIST`s and `MAP`s
//!
//! # Reading
//!
//! The crate does no I/O. Reading is one chain of values, each produced by the previous step:
//!
//! 1. [`ParquetFile::open`] a suffix of the file (see [`ParquetFile::tail_range`]); if it
//!    returns [`Open::NeedFooter`], fetch [`FooterRequest::range`] and
//!    [`FooterRequest::finish`]. [`ParquetFile::from_slice`] covers in-memory files and
//!    [`ParquetFile::open_with`] wraps the two steps around an async fetch.
//! 2. [`ParquetFile::plan`] leaf columns of a row group into a [`RowGroupPlan`] of checked
//!    byte ranges.
//! 3. [`RowGroupPlan::admit`] the plan against a [`MemoryPool`] ([`Unbounded`] for none),
//!    giving an [`AdmittedRowGroup`] that owns its reservation.
//! 4. Fetch [`AdmittedRowGroup::ranges`] and [`AdmittedRowGroup::decode`] them into a
//!    [`DecodedRowGroup`] of [`DecodedColumn`]s.
//!
//! ```
//! # #[cfg(feature = "writer")] {
//! use mini_parquet::writer::{Column, ColumnData, Values, WriterOptions, write_parquet};
//! use mini_parquet::{DecodeOptions, ParquetFile, Unbounded};
//!
//! let cols = [Column::new("id", ColumnData::Int64(Values::Required(vec![1, 2])))];
//! let bytes = write_parquet(&cols, &WriterOptions::default())?;
//!
//! let file = ParquetFile::from_slice(&bytes)?;
//! assert_eq!(file.num_rows(), 2);
//!
//! let id = file.leaf_index(&["id"])?;
//! let admitted = file.plan(0, &[id])?.admit(&Unbounded)?;
//! let chunks: Vec<&[u8]> = admitted.ranges().map(|r| r.slice(&bytes).unwrap()).collect();
//! let mut decoded = admitted.decode(&chunks, &DecodeOptions::default())?;
//! let ids = decoded.take(id).unwrap().into_flat_i64()?;
//! assert_eq!(ids, [Some(1), Some(2)]);
//! # }
//! # Ok::<(), mini_parquet::ParquetError>(())
//! ```
//!
//! # Features
//!
//! | Feature | Default | Enables |
//! |---|---|---|
//! | `snappy`, `gzip`, `zstd`, `brotli`, `lz4` | yes | that page codec (`lz4`: `LZ4_RAW` plus read-only legacy `LZ4`); without it, pages using it fail with [`Unsupported::FeatureDisabled`] |
//! | `lzo` | no | read-only Hadoop-framed LZO1X (wire ID 3), implemented in safe Rust without additional dependencies |
//! | `geoparquet` | yes | the `geoparquet` module (pulls in `serde_json`) |
//! | `writer` | yes | the `writer` module |

mod codec;
mod compact;
mod encoding;
mod error;
mod file;
mod memory;
mod metadata;
mod range;
mod varint;

#[cfg(feature = "geoparquet")]
#[cfg_attr(docsrs, doc(cfg(feature = "geoparquet")))]
pub mod geoparquet;
#[cfg(any(feature = "geoparquet", feature = "writer"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "geoparquet", feature = "writer"))))]
pub mod wkb;
#[cfg(feature = "writer")]
#[cfg_attr(docsrs, doc(cfg(feature = "writer")))]
pub mod writer;

pub use encoding::{
    ByteArrayBuffer, ByteArrayIter, DecodedColumn, Levels, TypedValues, int96_to_unix_nanos,
};
pub use error::{ErrorKind, ParquetError, ReadError, Stage, Unsupported};
pub use file::{
    AdmittedRowGroup, DecodeOptions, DecodedRowGroup, FooterRequest, Open, ParquetFile,
    RowGroupPlan,
};
pub use memory::{BoundedPool, MemoryError, MemoryPool, MemoryReservation, Reservation, Unbounded};
pub use metadata::{
    Bounds, ColumnChunkMetaData, ColumnMetaData, ColumnOrder, ColumnStats, CompressionCodec,
    EdgeInterpolationAlgorithm, Encoding, FileMetaData, GeoBoundingBox, GeospatialStatistics,
    LeafColumn, LogicalType, PhysicalType, Repetition, RowGroupMetaData, SchemaElement, TimeUnit,
};
pub use range::ByteRange;

/// Hard limits applied to untrusted input.
pub mod limits {
    pub use crate::encoding::{
        DEFAULT_MAX_COLUMN_BYTES, MAX_COLUMN_CHUNK_VALUES, MAX_PAGE_VALUES,
        MAX_UNCOMPRESSED_PAGE_BYTES,
    };
    pub use crate::metadata::{
        MAX_FOOTER_METADATA_BYTES, MAX_ROW_GROUPS, MAX_SCHEMA_DEPTH, MAX_SCHEMA_PATH_BYTES,
    };
}

#[cfg(test)]
extern crate self as mini_parquet;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;

/// Compiles and runs the README example as a doctest.
#[cfg(all(doctest, feature = "writer"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
