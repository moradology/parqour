//! Opened Parquet file and the `plan -> admit -> decode` row-group chain.

use std::fmt;
use std::future::Future;

use crate::encoding::{self, DecodedColumn, check_cancel};
use crate::memory::{MemoryPool, Reservation};
use crate::metadata::{
    ColumnMetaData, FileMetaData, FooterParse, LeafColumn, RowGroupMetaData,
    check_fetched_footer_len, parse_file_metadata, parse_footer_from_tail,
};
use crate::{ByteRange, ParquetError, ReadError, Unsupported};

/// An opened Parquet file: parsed [`FileMetaData`] bound to the authoritative file length, so
/// every planned byte range is checked against the real file.
#[derive(Debug, Clone)]
pub struct ParquetFile {
    meta: FileMetaData,
    file_len: u64,
}

/// Result of [`ParquetFile::open`] on a suffix of the file.
#[must_use]
#[derive(Debug)]
pub enum Open {
    /// The suffix held the whole footer.
    Ready(ParquetFile),
    /// The footer starts before the suffix; fetch [`FooterRequest::range`] and
    /// [`FooterRequest::finish`] with the bytes.
    NeedFooter(FooterRequest),
}

/// The Thrift footer byte range still needed to open a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FooterRequest {
    range: ByteRange,
    file_len: u64,
}

impl FooterRequest {
    /// Exact byte range of the Thrift footer to fetch. Always within the file.
    pub fn range(&self) -> ByteRange {
        self.range
    }

    /// Parse the fetched footer bytes, which must be exactly [`Self::range`] long.
    pub fn finish(self, bytes: &[u8]) -> Result<ParquetFile, ParquetError> {
        check_fetched_footer_len(bytes.len(), self.range.len())?;
        Ok(ParquetFile {
            meta: parse_file_metadata(bytes)?,
            file_len: self.file_len,
        })
    }
}

impl ParquetFile {
    /// Suggested suffix length for a speculative single-round-trip footer read.
    pub const TAIL_HINT: u64 = 64 * 1024;

    /// The last `min(hint, file_len)` bytes of a `file_len`-byte file: the suffix to pass to
    /// [`Self::open`].
    pub fn tail_range(file_len: u64, hint: u64) -> ByteRange {
        ByteRange::suffix(file_len, hint.min(file_len))
    }

    /// Open a Parquet file from its complete bytes, checking both `PAR1` magic markers.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, ParquetError> {
        let file_len = bytes.len() as u64;
        match parse_footer_from_tail(bytes, file_len)? {
            FooterParse::Complete(meta) => Ok(Self { meta, file_len }),
            FooterParse::NeedBytes(_) => Err(ParquetError::footer(
                "incomplete Parquet footer in full-file slice".into(),
            )),
        }
    }

    /// Open from `tail`, a suffix of a `file_len`-byte file (see [`Self::tail_range`]).
    ///
    /// Returns [`Open::NeedFooter`] when the footer starts before `tail`.
    pub fn open(tail: &[u8], file_len: u64) -> Result<Open, ParquetError> {
        Ok(match parse_footer_from_tail(tail, file_len)? {
            FooterParse::Complete(meta) => Open::Ready(Self { meta, file_len }),
            FooterParse::NeedBytes(range) => Open::NeedFooter(FooterRequest { range, file_len }),
        })
    }

    /// [`Self::open`], calling `fetch` once for the footer range when `tail` is too short.
    ///
    /// The fetched buffer must be exactly the requested length.
    pub async fn open_with<B, E, F, Fut>(
        tail: &[u8],
        file_len: u64,
        fetch: F,
    ) -> Result<Self, ReadError<E>>
    where
        B: AsRef<[u8]>,
        F: FnOnce(ByteRange) -> Fut,
        Fut: Future<Output = Result<B, E>>,
    {
        match Self::open(tail, file_len)? {
            Open::Ready(file) => Ok(file),
            Open::NeedFooter(req) => {
                let bytes = fetch(req.range()).await.map_err(ReadError::Fetch)?;
                Ok(req.finish(bytes.as_ref())?)
            }
        }
    }

    /// Borrow the parsed [`FileMetaData`].
    #[inline]
    pub fn metadata(&self) -> &FileMetaData {
        &self.meta
    }

    /// Consume this handle and return its parsed [`FileMetaData`].
    #[inline]
    pub fn into_metadata(self) -> FileMetaData {
        self.meta
    }

    /// Authoritative byte length of the file.
    #[inline]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Total number of rows reported in the footer.
    #[inline]
    pub fn num_rows(&self) -> u64 {
        self.meta.num_rows
    }

    /// Number of row groups.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.meta.row_groups.len()
    }

    /// Leaf index of the column at schema `path` (e.g. `&["bbox", "xmin"]`).
    ///
    /// Returns [`ParquetError::UnknownColumn`] when no leaf matches.
    pub fn leaf_index(&self, path: &[&str]) -> Result<usize, ParquetError> {
        self.meta
            .leaf_by_path(path)
            .map(LeafColumn::leaf_index)
            .ok_or_else(|| ParquetError::UnknownColumn {
                path: path.iter().map(|s| (*s).to_string()).collect(),
            })
    }

    /// Plan reading `leaves` of `row_group`: sort and dedup the leaf indices, check each column
    /// chunk's value count against the row count, and compute byte ranges within the file.
    pub fn plan(
        &self,
        row_group: usize,
        leaves: &[usize],
    ) -> Result<RowGroupPlan<'_>, ParquetError> {
        let rg = self.meta.row_groups.get(row_group).ok_or_else(|| {
            ParquetError::invalid(format!(
                "row group index {row_group} out of range ({} row groups)",
                self.meta.row_groups.len()
            ))
        })?;
        let mut sorted = leaves.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let chunks = sorted
            .into_iter()
            .map(|li| self.plan_chunk(rg, li))
            .collect::<Result<_, _>>()?;
        Ok(RowGroupPlan {
            file: self,
            row_group,
            rg,
            chunks,
        })
    }

    fn plan_chunk(&self, rg: &RowGroupMetaData, li: usize) -> Result<PlannedChunk, ParquetError> {
        let leaf = self.meta.leaves.get(li).ok_or_else(|| {
            ParquetError::invalid(format!(
                "leaf index {li} out of range ({} leaves)",
                self.meta.leaves.len()
            ))
        })?;
        if let crate::PhysicalType::Unknown(id) = leaf.physical_type {
            return Err(Unsupported::Type(format!("physical type id {id}")).into());
        }
        let label = || leaf.path.join(".");
        let chunk = rg
            .columns
            .get(li)
            .ok_or_else(|| ParquetError::plan(format!("missing column chunk for '{}'", label())))?;
        chunk.check_inline()?;
        if chunk.encrypted {
            return Err(crate::Unsupported::EncryptedColumn.into());
        }
        let cm = chunk.meta_data.as_ref().ok_or_else(|| {
            ParquetError::plan(format!("missing ColumnMetaData for '{}'", label()))
        })?;
        if !leaf.is_repeated() && cm.num_values != rg.num_rows {
            return Err(ParquetError::plan(format!(
                "Parquet scalar column '{}' num_values {} does not match row group num_rows {}",
                label(),
                cm.num_values,
                rg.num_rows
            )));
        }
        if leaf.is_repeated() && cm.num_values < rg.num_rows {
            return Err(ParquetError::plan(format!(
                "Parquet repeated column '{}' num_values {} is less than row group num_rows {}",
                label(),
                cm.num_values,
                rg.num_rows
            )));
        }
        Ok(PlannedChunk {
            leaf: li,
            range: cm.byte_range(self.file_len)?,
        })
    }

    fn leaf_and_meta<'a>(
        &'a self,
        rg: &'a RowGroupMetaData,
        li: usize,
    ) -> (&'a LeafColumn, &'a ColumnMetaData) {
        // Both lookups were checked by `plan_chunk`.
        match (self.meta.leaves.get(li), rg.column(li)) {
            (Some(leaf), Some(cm)) => (leaf, cm),
            _ => unreachable!("planned leaf {li} lost its metadata"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PlannedChunk {
    leaf: usize,
    range: ByteRange,
}

/// Checked byte ranges for a set of leaf columns in one row group, sorted by leaf index.
///
/// Created by [`ParquetFile::plan`]; admit it against a [`MemoryPool`] before fetching.
#[derive(Debug, Clone)]
pub struct RowGroupPlan<'f> {
    file: &'f ParquetFile,
    row_group: usize,
    rg: &'f RowGroupMetaData,
    chunks: Vec<PlannedChunk>,
}

impl<'f> RowGroupPlan<'f> {
    /// Zero-based row group index.
    pub fn row_group(&self) -> usize {
        self.row_group
    }

    /// Number of rows in the row group.
    pub fn num_rows(&self) -> u64 {
        self.rg.num_rows
    }

    /// Planned leaf indices, ascending and deduplicated.
    pub fn leaves(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.chunks.iter().map(|c| c.leaf)
    }

    /// Column-chunk byte ranges, one per planned leaf in [`Self::leaves`] order. A range is
    /// empty only for an empty column chunk; pass an empty buffer for it.
    pub fn ranges(&self) -> impl ExactSizeIterator<Item = ByteRange> + '_ {
        self.chunks.iter().map(|c| c.range)
    }

    /// Conservative working-memory estimate for fetching and decoding this plan: the fetched
    /// chunks, decoded values with their descriptors and levels (twice, for a caller's
    /// row-aligned copy), and the largest single column's decompression scratch.
    pub fn memory_estimate(&self) -> u64 {
        let mut retained = 0u64;
        let mut scratch = 0u64;
        for chunk in &self.chunks {
            let (leaf, cm) = self.file.leaf_and_meta(self.rg, chunk.leaf);
            let plain = cm.total_uncompressed_size;
            let count = cm.num_values;
            // Even an empty binary column retains its initial offset.
            let initial_offset = match leaf.physical_type {
                crate::PhysicalType::ByteArray | crate::PhysicalType::FixedLenByteArray => 4,
                _ => 0,
            };
            let values = plain
                .saturating_add(count.saturating_mul(32))
                .saturating_add(initial_offset);
            retained = retained
                .saturating_add(chunk.range.len())
                .saturating_add(values.saturating_mul(2));
            scratch = scratch.max(
                plain
                    .saturating_mul(2)
                    .saturating_add(count.saturating_mul(4)),
            );
        }
        retained.saturating_add(scratch)
    }

    /// Reserve [`Self::memory_estimate`] bytes from `pool`. Use [`crate::Unbounded`] to skip
    /// admission control.
    pub fn admit(self, pool: &dyn MemoryPool) -> Result<AdmittedRowGroup<'f>, ParquetError> {
        let reservation = Reservation::reserve(pool, self.memory_estimate())?;
        Ok(AdmittedRowGroup {
            plan: self,
            reservation,
        })
    }
}

/// A [`RowGroupPlan`] holding its memory reservation, ready to fetch and decode.
///
/// Dropping it (including when [`Self::decode`] fails) releases the reservation.
#[derive(Debug)]
pub struct AdmittedRowGroup<'f> {
    plan: RowGroupPlan<'f>,
    reservation: Reservation,
}

impl AdmittedRowGroup<'_> {
    /// Column-chunk byte ranges to fetch, as in [`RowGroupPlan::ranges`].
    pub fn ranges(&self) -> impl ExactSizeIterator<Item = ByteRange> + '_ {
        self.plan.ranges()
    }

    /// Planned leaf indices, as in [`RowGroupPlan::leaves`].
    pub fn leaves(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.plan.leaves()
    }

    /// Bytes currently reserved.
    pub fn reserved_bytes(&self) -> u64 {
        self.reservation.bytes()
    }

    /// Decode fetched chunks, one per [`Self::ranges`] entry and exactly that long.
    ///
    /// Grows the reservation when dictionary or delta-prefix expansion exceeds the estimate,
    /// enforces [`DecodeOptions::max_column_bytes`], checks [`DecodeOptions::cancel`] before
    /// every page, and validates each column's row cardinality.
    pub fn decode<B: AsRef<[u8]>>(
        mut self,
        chunks: &[B],
        opts: &DecodeOptions<'_>,
    ) -> Result<DecodedRowGroup, ParquetError> {
        check_cancel(opts.cancel)?;
        let plan = &self.plan;
        if chunks.len() != plan.chunks.len() {
            return Err(ParquetError::invalid(format!(
                "row group chunk count mismatch: planned {} vs fetched {}",
                plan.chunks.len(),
                chunks.len()
            )));
        }
        let mut columns = Vec::with_capacity(chunks.len());
        let mut pages = encoding::PageDecompressor::default();
        for (planned, raw) in plan.chunks.iter().zip(chunks) {
            let raw = raw.as_ref();
            if raw.len() as u64 != planned.range.len() {
                return Err(ParquetError::invalid(format!(
                    "fetched {} bytes for {}, expected exactly {}",
                    raw.len(),
                    planned.range,
                    planned.range.len()
                )));
            }
            let (leaf, cm) = plan.file.leaf_and_meta(plan.rg, planned.leaf);
            let dc = encoding::decode_column_chunk(
                leaf,
                cm,
                raw,
                opts,
                &mut self.reservation,
                plan.file.meta.created_by(),
                &mut pages,
            )?;
            encoding::validate_row_cardinality(leaf, &dc, plan.rg.num_rows)?;
            columns.push((planned.leaf, Some(dc)));
        }
        Ok(DecodedRowGroup {
            row_group: plan.row_group,
            num_rows: plan.rg.num_rows,
            columns,
            reservation: self.reservation,
        })
    }

    /// [`Self::decode`], slicing each chunk out of the complete file bytes.
    pub fn decode_file_bytes(
        self,
        file: &[u8],
        opts: &DecodeOptions<'_>,
    ) -> Result<DecodedRowGroup, ParquetError> {
        if file.len() as u64 != self.plan.file.file_len {
            return Err(ParquetError::invalid(format!(
                "file buffer is {} bytes, but the file was opened with length {}",
                file.len(),
                self.plan.file.file_len
            )));
        }
        let chunks = self
            .ranges()
            .map(|r| r.slice(file).unwrap_or_default())
            .collect::<Vec<_>>();
        self.decode(&chunks, opts)
    }
}

/// Decoded columns of one row group, holding the memory reservation until dropped.
#[derive(Debug)]
pub struct DecodedRowGroup {
    row_group: usize,
    num_rows: u64,
    columns: Vec<(usize, Option<DecodedColumn>)>,
    reservation: Reservation,
}

impl DecodedRowGroup {
    /// Zero-based row group index.
    pub fn row_group(&self) -> usize {
        self.row_group
    }

    /// Number of rows in the row group.
    pub fn num_rows(&self) -> u64 {
        self.num_rows
    }

    /// Bytes reserved on behalf of these columns.
    pub fn reserved_bytes(&self) -> u64 {
        self.reservation.bytes()
    }

    fn slot(&self, leaf: usize) -> Option<usize> {
        self.columns.binary_search_by_key(&leaf, |(l, _)| *l).ok()
    }

    /// The decoded column for `leaf`, unless it was not planned or was taken.
    pub fn column(&self, leaf: usize) -> Option<&DecodedColumn> {
        self.columns[self.slot(leaf)?].1.as_ref()
    }

    /// Move the decoded column for `leaf` out.
    pub fn take(&mut self, leaf: usize) -> Option<DecodedColumn> {
        let i = self.slot(leaf)?;
        self.columns[i].1.take()
    }

    /// The remaining `(leaf, column)` pairs in plan order, and the reservation that accounts
    /// for them.
    pub fn into_parts(self) -> (Vec<(usize, DecodedColumn)>, Reservation) {
        let cols = self
            .columns
            .into_iter()
            .filter_map(|(l, c)| Some((l, c?)))
            .collect();
        (cols, self.reservation)
    }
}

/// Options for [`AdmittedRowGroup::decode`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct DecodeOptions<'a> {
    /// Verify any page checksum over its serialized payload before decoding (default true).
    pub verify_crc: bool,
    /// Cap on cumulative decoded value bytes per column chunk; `None` means the default of
    /// 512 MiB. Always enforced.
    pub max_column_bytes: Option<usize>,
    /// Polled before each column and each page; return `true` to stop with
    /// [`ParquetError::Cancelled`].
    pub cancel: Option<&'a (dyn Fn() -> bool + Sync)>,
}

impl Default for DecodeOptions<'_> {
    fn default() -> Self {
        Self {
            verify_crc: true,
            max_column_bytes: None,
            cancel: None,
        }
    }
}

impl<'a> DecodeOptions<'a> {
    /// Default options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::verify_crc`].
    pub fn with_verify_crc(mut self, verify: bool) -> Self {
        self.verify_crc = verify;
        self
    }

    /// Set [`Self::max_column_bytes`].
    pub fn with_max_column_bytes(mut self, bytes: usize) -> Self {
        self.max_column_bytes = Some(bytes);
        self
    }

    /// Set [`Self::cancel`].
    pub fn with_cancel(mut self, cancel: &'a (dyn Fn() -> bool + Sync)) -> Self {
        self.cancel = Some(cancel);
        self
    }
}

impl fmt::Debug for DecodeOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodeOptions")
            .field("max_column_bytes", &self.max_column_bytes)
            .field("verify_crc", &self.verify_crc)
            .field("cancel", &self.cancel.map(|_| ".."))
            .finish()
    }
}

#[cfg(test)]
pub(crate) mod tests;
