#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]
//! Minimal, pure-Rust, IO-free Apache Parquet reader and writer.
//!
//! Avoids pulling heavy `arrow` / `parquet` / `thrift` crate trees while supporting:
//! - Ranged footer open (`PAR1` + 4-byte metadata length) via 1-RTT speculative suffix reads
//! - Row-group column byte-range calculation and statistics-based pruning
//! - `UNCOMPRESSED`, `SNAPPY`, `GZIP`, `BROTLI`, `ZSTD` pages (`DataPage` v1, `DataPageV2`, `DictionaryPage`)
//! - `PLAIN`, `RLE_DICTIONARY` / `PLAIN_DICTIONARY`, `RLE`, and `DELTA_*` encodings
//! - Flat scalar columns, nested `STRUCT`s (`bbox.{xmin,ymin,xmax,ymax}`), and `MAP<K, V>` (`assets`)
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Open an in-memory file and project row-group columns | [`ParquetFile::from_slice`], [`ParquetFile::project_row_group`], [`RowGroupProjection`], [`ProjectedColumn`] |
//! | Parse a footer from a speculative suffix or async range fetcher | [`footer_tail_range`], [`SPECULATIVE_FOOTER_BYTES`], [`parse_footer_from_tail`], [`parse_footer_with_fetch`], [`FileMetaData`] |
//! | Plan and decode column chunk byte ranges | [`FileMetaData::column_byte_range`], [`plan_row_group_leaves`], [`decode_column_chunk`], [`decode_row_group_leaves`], [`TypedValues`] |
//! | Inspect GeoParquet metadata and row-group bbox statistics | [`parse_geo_metadata`], [`GeoParquetMeta`], [`find_bbox_cols`], [`extract_rg_bbox_stat`], [`aggregate_rg_bounds`] |
//! | Write minimal Parquet files and fixtures | [`writer::write_parquet`], [`writer::WriteColumn`], [`writer::WriteColumnData`], [`writer::ParquetWriterOptions`] |
//!
//! # Typical ranged read workflow
//!
//! 1. Fetch a suffix tail of the file (see [`footer_tail_range`] and [`SPECULATIVE_FOOTER_BYTES`])
//!    and parse [`FileMetaData`] via [`parse_footer_from_tail`] (or [`parse_footer_with_fetch`]).
//! 2. Resolve the `[start, end)` byte range for a column with [`FileMetaData::column_byte_range`]
//!    (or batch multiple columns with [`plan_row_group_leaves`]).
//! 3. Fetch those bytes and decode with [`decode_column_chunk`] (or [`decode_row_group_leaves`]).
//!
//! # Example
//!
//! ```
//! use mini_parquet::writer::{
//!     ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet,
//! };
//! use mini_parquet::{ParquetFile, TypedValues};
//!
//! let cols = [WriteColumn::required(
//!     "id",
//!     WriteColumnData::Int64(vec![Some(1), Some(2)]),
//! )];
//! let bytes = write_parquet(&cols, &ParquetWriterOptions::default())?;
//!
//! let file = ParquetFile::from_slice(&bytes)?;
//! assert_eq!(file.metadata().num_rows, 2);
//!
//! let proj = file.project_row_group(0, &[&["id"]])?;
//! let id_col = proj.column(&["id"]).expect("projected id column");
//! let range = id_col.range();
//! let decoded = id_col.decode(&bytes[range.start as usize..range.end as usize])?;
//! assert!(matches!(decoded.values, TypedValues::Int64(ref v) if v == &[1, 2]));
//! # Ok::<(), mini_parquet::ParquetError>(())
//! ```

use std::collections::HashMap;
use std::future::Future;

pub(crate) mod codec;
pub mod compact;
pub mod encoding;
pub mod file;
#[doc(hidden)]
pub mod fixture;
pub mod geoparquet;
pub mod metadata;
mod range;
pub(crate) mod varint;
mod wkb;
pub mod work;
pub mod writer;

pub use encoding::{DecodedColumn, TypedValues, decode_column_chunk};
pub use file::{ParquetFile, ProjectedColumn, RowGroupProjection};
pub use geoparquet::{
    BboxCols, BboxCovering, GeoColumnMeta, GeoCrs, GeoCrsState, GeoParquetMeta,
    GeoParquetSpatialIndex, RowGroupBboxStat, SpatialBoundEvidence, aggregate_rg_bounds,
    aggregate_spatial_bounds, extract_rg_bbox_evidence, extract_rg_bbox_evidence_with_meta,
    extract_rg_bbox_stat, extract_rg_bbox_stat_with_meta, find_bbox_cols, is_geoparquet_path,
    parse_geo_metadata,
};
pub use metadata::{
    ColumnChunkMetaData, ColumnMetaData, ColumnOrder, ColumnStats, CompressionCodec, Encoding,
    FileMetaData, FooterParse, LeafColumn, LogicalType, MAX_FOOTER_METADATA_BYTES, MAX_ROW_GROUPS,
    MAX_SCHEMA_DEPTH, MAX_SCHEMA_PATH_BYTES, PARQUET_MAGIC, PhysicalType, Repetition,
    RowGroupMetaData, SPECULATIVE_FOOTER_BYTES, SchemaElement, TimeUnit, parse_file_metadata,
    parse_footer_from_tail,
};
pub use range::ByteRange;

/// High-level cause classification for [`ParquetError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// The caller cancelled the work.
    Cancelled,
    /// A requested column or object does not exist.
    NotFound,
    /// A feature, codec or encoding is not supported.
    Unsupported,
    /// A configured memory budget was exceeded.
    LimitExceeded,
    /// The input is structurally corrupt or truncated.
    Corrupt,
}

/// Errors returned by Parquet parsing, decoding and writing.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ParquetError {
    /// Cancellation or a working-memory budget limit from [`work`].
    #[error(transparent)]
    Work(#[from] work::WorkError),
    /// Structurally invalid, truncated or inconsistent Parquet data.
    #[error("invalid Parquet format: {0}")]
    Format(String),
    /// Malformed Thrift `CompactProtocol` encoding in footer or page headers.
    #[error("Thrift CompactProtocol decode error: {0}")]
    Thrift(String),
    /// Page compression or decompression failure.
    #[error("Parquet page codec error: {0}")]
    Codec(String),
    /// A valid Parquet feature (codec, encoding, type) this crate does not implement.
    #[error("unsupported Parquet feature: {0}")]
    Unsupported(String),
    /// A requested column path does not match any schema leaf.
    #[error("unknown Parquet column: {}", path.join("."))]
    UnknownColumn {
        /// The requested column path components.
        path: Vec<String>,
    },
}

impl ParquetError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Format(_) | Self::Thrift(_) | Self::Codec(_) => ErrorKind::Corrupt,
            Self::Work(work::WorkError::Cancelled) => ErrorKind::Cancelled,
            Self::Work(_) => ErrorKind::LimitExceeded,
            Self::Unsupported(_) => ErrorKind::Unsupported,
            Self::UnknownColumn { .. } => ErrorKind::NotFound,
        }
    }
}

/// Planned byte range for a single column chunk within a row group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedColumnChunk {
    /// Index of the leaf column in [`FileMetaData::leaves`].
    pub leaf_index: usize,
    /// Absolute byte offset of the column chunk in the file.
    pub offset: u64,
    /// Column chunk length in bytes.
    pub length: u64,
}

impl PlannedColumnChunk {
    /// Exclusive end byte offset (`offset + length`).
    #[inline]
    pub fn end(&self) -> u64 {
        self.offset.saturating_add(self.length)
    }
}

/// Compute `(offset, length)` for a speculative footer tail read of `file_size`.
#[inline]
pub fn footer_tail_range(file_size: u64, max_tail_bytes: u64) -> (u64, u64) {
    let len = max_tail_bytes.min(file_size);
    (file_size.saturating_sub(len), len)
}

/// Parse a Parquet [`FileMetaData`] from a speculative `tail` slice, calling
/// `fetch_range(offset, length)` when the Thrift footer metadata extends earlier than `tail`.
///
/// The fetched buffer must be exactly `length` bytes; shorter or longer responses are
/// rejected with [`ParquetError::Format`].
pub async fn parse_footer_with_fetch<B, E, F, Fut>(
    tail: &[u8],
    file_size: u64,
    fetch_range: F,
    map_parquet_err: impl FnOnce(ParquetError) -> E,
) -> Result<FileMetaData, E>
where
    B: AsRef<[u8]>,
    F: FnOnce(u64, u64) -> Fut,
    Fut: Future<Output = Result<B, E>>,
{
    match parse_footer_from_tail(tail, file_size) {
        Ok(FooterParse::Complete(meta)) => Ok(meta),
        Ok(FooterParse::NeedBytes { offset, length }) => {
            if ByteRange::from_offset_len(offset, length).is_none_or(|r| r.end > file_size) {
                return Err(map_parquet_err(ParquetError::Format(format!(
                    "Parquet footer range {offset}..+{length} exceeds file length {file_size}"
                ))));
            }
            let meta_bytes = fetch_range(offset, length).await?;
            metadata::check_fetched_footer_len(meta_bytes.as_ref().len(), length)
                .and_then(|()| parse_file_metadata(meta_bytes.as_ref()))
                .map_err(map_parquet_err)
        }
        Err(e) => Err(map_parquet_err(e)),
    }
}

/// Plan deduplicated, sorted column-chunk byte ranges for `leaf_indices` in row group `rg_idx`.
///
/// Missing columns (out of range or without `ColumnMetaData`) and zero-length chunks are skipped.
pub fn plan_row_group_leaves(
    meta: &FileMetaData,
    rg_idx: usize,
    file_size: u64,
    leaf_indices: &[usize],
) -> Result<Vec<PlannedColumnChunk>, ParquetError> {
    let rg = meta.row_groups.get(rg_idx).ok_or_else(|| {
        ParquetError::Format(format!(
            "row group index {rg_idx} out of range (len {})",
            meta.row_groups.len()
        ))
    })?;
    let mut sorted = leaf_indices.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let mut planned = Vec::with_capacity(sorted.len());
    for li in sorted {
        if let Some(cm) = rg.columns.get(li).and_then(|c| c.meta_data.as_ref()) {
            let (s, e) = cm.byte_range(file_size)?;
            if e > s {
                planned.push(PlannedColumnChunk {
                    leaf_index: li,
                    offset: s,
                    length: e - s,
                });
            }
        }
    }
    Ok(planned)
}

/// Reserve the projected row-group inputs, decoded values, levels and conversion
/// buffers before range I/O. Hold the lease until the consumer drops the projection.
pub fn reserve_row_group(
    budget: Option<&std::sync::Arc<work::WorkingMemoryBudget>>,
    rg: &RowGroupMetaData,
    planned: &[PlannedColumnChunk],
) -> Result<work::WorkingMemoryLease, ParquetError> {
    let Some(budget) = budget else {
        return Ok(work::WorkingMemoryLease::inert());
    };
    let rows = u64::try_from(rg.num_rows)
        .map_err(|_| ParquetError::Format("negative row group size".into()))?;
    // Row-aligned bboxes and the selected-row index coexist with the projection.
    let mut retained =
        rows.saturating_mul((size_of::<Option<[f64; 4]>>() + size_of::<usize>()) as u64);
    let mut scratch = 0;
    for chunk in planned {
        let cm = rg
            .columns
            .get(chunk.leaf_index)
            .and_then(|c| c.meta_data.as_ref())
            .ok_or_else(|| ParquetError::Format("missing projected column metadata".into()))?;
        let plain = u64::try_from(cm.total_uncompressed_size)
            .map_err(|_| ParquetError::Format("negative uncompressed column size".into()))?;
        let count = u64::try_from(cm.num_values)
            .map_err(|_| ParquetError::Format("negative column value count".into()))?;
        // Byte-array values and their row-aligned optional WKB/string representation
        // can coexist. Include both sets of descriptors and both level vectors.
        let values = plain.saturating_add(count.saturating_mul(32));
        retained = retained
            .saturating_add(chunk.length)
            .saturating_add(values.saturating_mul(2));
        scratch = scratch.max(
            plain
                .saturating_mul(2)
                .saturating_add(count.saturating_mul(4)),
        );
    }
    Ok(budget.try_acquire(retained.saturating_add(scratch))?)
}

/// Decode a batch of fetched column chunks produced by [`plan_row_group_leaves`].
///
/// `raw_chunks` must align 1-to-1 with `planned`.
pub fn decode_row_group_leaves<B: AsRef<[u8]>>(
    meta: &FileMetaData,
    rg_idx: usize,
    planned: &[PlannedColumnChunk],
    raw_chunks: &[B],
) -> Result<HashMap<usize, DecodedColumn>, ParquetError> {
    decode_row_group_leaves_inner(meta, rg_idx, planned, raw_chunks, None, &Default::default())
}

/// Decode a reserved projection, extending its lease for observed dictionary and
/// delta-prefix expansion before materializing variable-length values.
pub fn decode_admitted_row_group<B: AsRef<[u8]>>(
    meta: &FileMetaData,
    rg_idx: usize,
    planned: &[PlannedColumnChunk],
    raw_chunks: &[B],
    lease: &mut work::WorkingMemoryLease,
) -> Result<HashMap<usize, DecodedColumn>, ParquetError> {
    decode_admitted_row_group_with_probe(
        meta,
        rg_idx,
        planned,
        raw_chunks,
        lease,
        &Default::default(),
    )
}

/// Decode an admitted projection with cooperative page checkpoints.
pub fn decode_admitted_row_group_with_probe<B: AsRef<[u8]>>(
    meta: &FileMetaData,
    rg_idx: usize,
    planned: &[PlannedColumnChunk],
    raw_chunks: &[B],
    lease: &mut work::WorkingMemoryLease,
    probe: &work::CancelProbe,
) -> Result<HashMap<usize, DecodedColumn>, ParquetError> {
    decode_row_group_leaves_inner(meta, rg_idx, planned, raw_chunks, Some(lease), probe)
}

/// Pipeline stage that produced a [`ParquetError`] inside [`fetch_row_group_leaves`], so callers
/// can keep their own error mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowGroupStage {
    /// [`plan_row_group_leaves`].
    Plan,
    /// [`reserve_row_group`].
    Reserve,
    /// [`decode_admitted_row_group`].
    Decode,
}

/// Plan, reserve working memory, fetch via `fetch(&ranges)`, and decode `leaf_indices` of row
/// group `rg_idx`, returning the decoded columns and the held working-memory lease.
///
/// `fetch` receives `(offset, length)` ranges and must return one buffer per range, in order.
/// When nothing is planned, no memory is reserved, `fetch` is not called, and the lease is inert.
/// Parquet-side errors are mapped with `map_err(stage, error)`; fetch errors pass through.
pub async fn fetch_row_group_leaves<B, E, F, Fut>(
    meta: &FileMetaData,
    rg_idx: usize,
    file_size: u64,
    leaf_indices: &[usize],
    budget: Option<&std::sync::Arc<work::WorkingMemoryBudget>>,
    fetch: F,
    map_err: impl Fn(RowGroupStage, ParquetError) -> E,
) -> Result<(HashMap<usize, DecodedColumn>, work::WorkingMemoryLease), E>
where
    B: AsRef<[u8]>,
    F: FnOnce(Vec<(u64, u64)>) -> Fut,
    Fut: Future<Output = Result<Vec<B>, E>>,
{
    fetch_row_group_leaves_with_probe(
        meta,
        rg_idx,
        file_size,
        leaf_indices,
        budget,
        &work::CancelProbe::default(),
        fetch,
        map_err,
    )
    .await
}

/// Like [`fetch_row_group_leaves`], checking `probe` cooperatively before planning and between
/// column pages during decode.
#[allow(clippy::too_many_arguments)]
pub async fn fetch_row_group_leaves_with_probe<B, E, F, Fut>(
    meta: &FileMetaData,
    rg_idx: usize,
    file_size: u64,
    leaf_indices: &[usize],
    budget: Option<&std::sync::Arc<work::WorkingMemoryBudget>>,
    probe: &work::CancelProbe,
    fetch: F,
    map_err: impl Fn(RowGroupStage, ParquetError) -> E,
) -> Result<(HashMap<usize, DecodedColumn>, work::WorkingMemoryLease), E>
where
    B: AsRef<[u8]>,
    F: FnOnce(Vec<(u64, u64)>) -> Fut,
    Fut: Future<Output = Result<Vec<B>, E>>,
{
    probe
        .check()
        .map_err(|w| map_err(RowGroupStage::Plan, ParquetError::from(w)))?;
    let planned = plan_row_group_leaves(meta, rg_idx, file_size, leaf_indices)
        .map_err(|e| map_err(RowGroupStage::Plan, e))?;
    if planned.is_empty() {
        return Ok((HashMap::new(), work::WorkingMemoryLease::inert()));
    }
    let mut lease = reserve_row_group(budget, &meta.row_groups[rg_idx], &planned)
        .map_err(|e| map_err(RowGroupStage::Reserve, e))?;
    let ranges = planned.iter().map(|p| (p.offset, p.length)).collect();
    let raw_chunks = fetch(ranges).await?;
    let cols = decode_admitted_row_group_with_probe(
        meta,
        rg_idx,
        &planned,
        &raw_chunks,
        &mut lease,
        probe,
    )
    .map_err(|e| map_err(RowGroupStage::Decode, e))?;
    Ok((cols, lease))
}

fn decode_row_group_leaves_inner<B: AsRef<[u8]>>(
    meta: &FileMetaData,
    rg_idx: usize,
    planned: &[PlannedColumnChunk],
    raw_chunks: &[B],
    mut lease: Option<&mut work::WorkingMemoryLease>,
    probe: &work::CancelProbe,
) -> Result<HashMap<usize, DecodedColumn>, ParquetError> {
    probe.check()?;
    if planned.len() != raw_chunks.len() {
        return Err(ParquetError::Format(format!(
            "row group chunk count mismatch: planned {} vs fetched {}",
            planned.len(),
            raw_chunks.len()
        )));
    }
    let rg = meta.row_groups.get(rg_idx).ok_or_else(|| {
        ParquetError::Format(format!(
            "row group index {rg_idx} out of range (len {})",
            meta.row_groups.len()
        ))
    })?;
    if rg.num_rows < 0 {
        return Err(ParquetError::Format(format!(
            "negative Parquet row group num_rows: {}",
            rg.num_rows
        )));
    }
    let base = lease.as_ref().map(|l| l.bytes());
    let result = decode_planned_columns(meta, rg, planned, raw_chunks, lease.as_deref_mut(), probe);
    if result.is_err()
        && let (Some(lease), Some(base)) = (lease, base)
    {
        // Don't leave expansion charged for pages/columns whose output is being discarded.
        lease.shrink_to(base);
    }
    result
}

fn decode_planned_columns<B: AsRef<[u8]>>(
    meta: &FileMetaData,
    rg: &metadata::RowGroupMetaData,
    planned: &[PlannedColumnChunk],
    raw_chunks: &[B],
    mut lease: Option<&mut work::WorkingMemoryLease>,
    probe: &work::CancelProbe,
) -> Result<HashMap<usize, DecodedColumn>, ParquetError> {
    let mut decoded = HashMap::with_capacity(planned.len());
    for (plan, raw) in planned.iter().zip(raw_chunks.iter()) {
        let leaf = meta.leaves.get(plan.leaf_index).ok_or_else(|| {
            ParquetError::Format(format!("leaf index {} out of range", plan.leaf_index))
        })?;
        let cm = rg
            .columns
            .get(plan.leaf_index)
            .and_then(|c| c.meta_data.as_ref())
            .ok_or_else(|| {
                ParquetError::Format(format!(
                    "missing ColumnMetaData for leaf {}",
                    plan.leaf_index
                ))
            })?;
        if leaf.max_rep_level == 0 && cm.num_values != rg.num_rows {
            return Err(ParquetError::Format(format!(
                "Parquet scalar column '{}' num_values {} does not match row group num_rows {}",
                leaf.path.join("."),
                cm.num_values,
                rg.num_rows
            )));
        }
        if leaf.max_rep_level > 0 && cm.num_values < rg.num_rows {
            return Err(ParquetError::Format(format!(
                "Parquet repeated column '{}' num_values {} is less than row group num_rows {}",
                leaf.path.join("."),
                cm.num_values,
                rg.num_rows
            )));
        }
        let dc = encoding::decode_column_chunk_admitted(
            leaf,
            cm,
            raw.as_ref(),
            encoding::MAX_DECODED_COLUMN_BYTES,
            lease.as_deref_mut(),
            probe,
        )?;
        encoding::validate_scalar_cardinality(leaf, &dc, rg.num_rows)?;
        decoded.insert(plan.leaf_index, dc);
    }
    Ok(decoded)
}

/// Plan and decode `leaf_indices` of row group `rg_idx` directly from an in-memory Parquet buffer.
pub fn decode_row_group_leaves_from_slice(
    meta: &FileMetaData,
    rg_idx: usize,
    file_bytes: &[u8],
    leaf_indices: &[usize],
) -> Result<HashMap<usize, DecodedColumn>, ParquetError> {
    let planned = plan_row_group_leaves(meta, rg_idx, file_bytes.len() as u64, leaf_indices)?;
    let mut slices = Vec::with_capacity(planned.len());
    for p in &planned {
        let s = p.offset as usize;
        let e = p.end() as usize;
        let slice = file_bytes.get(s..e).ok_or_else(|| {
            ParquetError::Format(format!(
                "column chunk range {s}..{e} exceeds buffer length {}",
                file_bytes.len()
            ))
        })?;
        slices.push(slice);
    }
    decode_row_group_leaves(meta, rg_idx, &planned, &slices)
}

#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub fn compress_snappy_for_test(raw: &[u8]) -> Result<Vec<u8>, ParquetError> {
    writer::compress_page(raw, CompressionCodec::Snappy, 3)
}

#[cfg(test)]
mod tests;
