//! Opened Parquet file and the `plan -> admit -> decode` row-group chain.
//!
//! ```no_run
//! use parqour::{DecodeOptions, ParquetFile};
//!
//! let bytes = std::fs::read("example.parquet").unwrap();
//! let file = ParquetFile::from_slice(&bytes)?;
//! let id = file.leaf_index(&["id"])?;
//! let mut rg = file.decode_slice(0, &[id], &bytes, &DecodeOptions::default())?;
//! let ids = rg.read::<Vec<Option<i64>>>(id)?;
//! println!("read {} rows", ids.len());
//! # Ok::<(), parqour::ParquetError>(())
//! ```

use std::fmt;
use std::future::Future;
use std::ops::Range;

use crate::encoding::{self, DecodedColumn, FromDecodedColumn, check_cancel};
use crate::memory::{MemoryPool, Reservation, Unbounded};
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
    #[inline]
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

    /// [`Self::open`], calling the wave closure `fetch` once (with a one-element
    /// `Vec<Range<u64>>` holding the footer range) when `tail` is too short.
    ///
    /// The closure shape is `FnOnce(Vec<Range<u64>>) -> Fut` with
    /// `Fut: Future<Output = Result<Vec<B>, E>>`, so `object_store`'s
    /// `get_ranges(&path, &ranges)` plugs in directly.
    ///
    /// Parses `tail` eagerly before returning the future so `tail` does not remain borrowed
    /// across `.await`. `fetch` must return exactly one buffer of exactly the requested length.
    pub fn open_with<B, E, F, Fut>(
        tail: &[u8],
        file_len: u64,
        fetch: F,
    ) -> impl Future<Output = Result<Self, ReadError<E>>> + use<B, E, F, Fut>
    where
        B: AsRef<[u8]>,
        F: FnOnce(Vec<Range<u64>>) -> Fut,
        Fut: Future<Output = Result<Vec<B>, E>>,
    {
        let opened = Self::open(tail, file_len);
        async move {
            match opened? {
                Open::Ready(file) => Ok(file),
                Open::NeedFooter(req) => {
                    let range = req.range();
                    let bufs = fetch(vec![range.into()]).await.map_err(ReadError::Fetch)?;
                    let [bytes] = bufs.as_slice() else {
                        return Err(wave_count_error(1, bufs.len()).into());
                    };
                    check_fetched_len(bytes.as_ref().len(), range)?;
                    Ok(req.finish(bytes.as_ref())?)
                }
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

    /// Enclosing `(min, max)` statistics of `leaf` in `row_group`, decoded as `T`.
    ///
    /// The leaf's physical/logical type and effective [`ColumnOrder`](crate::ColumnOrder) come
    /// from this file's own schema, so they cannot be mismatched with the statistics. Returns
    /// `None` when the row group or leaf does not exist, statistics are missing, legacy or
    /// unordered, the column order is not `TypeDefinedOrder`, or the column is not of a type
    /// `T` can represent (`i64`: `INT32`/`INT64`-backed non-decimal columns; `f64`: finite
    /// `FLOAT`/`DOUBLE` bounds; `bool`: `BOOLEAN`; `String`: UTF-8 strings).
    /// `i32` and `f32` require INT32 and FLOAT respectively. `Vec<u8>` reads unannotated
    /// binary bounds in unsigned byte order. Bounds may enclose the actual extrema.
    ///
    /// ```no_run
    /// use parqour::ParquetFile;
    ///
    /// let bytes = std::fs::read("example.parquet").unwrap();
    /// let file = ParquetFile::from_slice(&bytes)?;
    /// let id = file.leaf_index(&["id"])?;
    /// if let Some((lo, hi)) = file.min_max::<i64>(0, id) {
    ///     println!("row group 0 ids span {lo}..={hi}");
    /// }
    /// # Ok::<(), parqour::ParquetError>(())
    /// ```
    pub fn min_max<T: StatsValue>(&self, row_group: usize, leaf: usize) -> Option<(T, T)> {
        T::min_max(self, row_group, leaf)
    }

    /// [`Self::min_max::<i64>`](Self::min_max).
    #[inline]
    pub fn min_max_i64(&self, row_group: usize, leaf: usize) -> Option<(i64, i64)> {
        self.min_max(row_group, leaf)
    }

    /// [`Self::plan`] with columns given by name instead of leaf index.
    ///
    /// Each name is a dotted schema path (`"bbox.xmin"`) or a top-level column name; a name
    /// that does not resolve as a dotted path is also tried verbatim as a single path segment,
    /// so columns whose names contain `.` still work. Unknown names return
    /// [`ParquetError::UnknownColumn`]. Ordering and deduplication follow [`Self::plan`].
    ///
    /// ```no_run
    /// use parqour::ParquetFile;
    ///
    /// let bytes = std::fs::read("example.parquet").unwrap();
    /// let file = ParquetFile::from_slice(&bytes)?;
    /// let plan = file.plan_by_name(0, &["id", "bbox.xmin"])?;
    /// println!("{} ranges", plan.ranges().count());
    /// # Ok::<(), parqour::ParquetError>(())
    /// ```
    pub fn plan_by_name(
        &self,
        row_group: usize,
        columns: &[&str],
    ) -> Result<RowGroupPlan<'_>, ParquetError> {
        let leaves = columns
            .iter()
            .map(|name| {
                let path: Vec<&str> = name.split('.').collect();
                self.leaf_index(&path)
                    .or_else(|e| self.leaf_index(&[name]).map_err(|_| e))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.plan(row_group, &leaves)
    }

    /// Plan reading `leaves` of `row_group`: check each column chunk's value count against the
    /// row count and compute byte ranges within the file.
    ///
    /// **Ordering note:** `leaves` are sorted in ascending leaf-index order and deduplicated,
    /// so [`RowGroupPlan::leaves`], [`RowGroupPlan::ranges`], and [`DecodedRowGroup::into_parts`]
    /// are always in ascending leaf-index order rather than the caller's input order. Prefer
    /// [`DecodedRowGroup::take`], [`DecodedRowGroup::take_required`], or
    /// [`DecodedRowGroup::column`] by leaf index instead of indexing positionally.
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

    /// One-call sync decode of `leaves` in `row_group` from the complete file bytes (under
    /// [`Unbounded`] admission).
    ///
    /// Equivalent to `self.plan(row_group, leaves)?.admit(&Unbounded)?.decode_slice(file, opts)`.
    /// Use [`Self::plan`] + [`RowGroupPlan::admit`] directly when enforcing a bounded [`MemoryPool`].
    pub fn decode_slice(
        &self,
        row_group: usize,
        leaves: &[usize],
        file: &[u8],
        opts: &DecodeOptions<'_>,
    ) -> Result<DecodedRowGroup, ParquetError> {
        self.plan(row_group, leaves)?
            .admit(&Unbounded)?
            .decode_slice(file, opts)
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
        if !leaf.has_valid_cardinality(cm.num_values, rg.num_rows) {
            return Err(if leaf.is_repeated() {
                ParquetError::plan(format!(
                    "Parquet repeated column '{}' num_values {} is less than row group num_rows {}",
                    label(),
                    cm.num_values,
                    rg.num_rows
                ))
            } else {
                ParquetError::plan(format!(
                    "Parquet scalar column '{}' num_values {} does not match row group num_rows {}",
                    label(),
                    cm.num_values,
                    rg.num_rows
                ))
            });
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
    #[inline]
    pub fn row_group(&self) -> usize {
        self.row_group
    }

    /// Number of rows in the row group.
    #[inline]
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
    #[inline]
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
            check_fetched_len(raw.len(), planned.range)?;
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
    pub fn decode_slice(
        self,
        file: &[u8],
        opts: &DecodeOptions<'_>,
    ) -> Result<DecodedRowGroup, ParquetError> {
        if file.len() as u64 != self.plan.file.file_len {
            return Err(ParquetError::invalid(format!(
                "file buffer length mismatch (truncated or wrong file): got {} bytes, but the file was opened with length {}",
                file.len(),
                self.plan.file.file_len
            )));
        }
        let chunks = self
            .ranges()
            .map(|r| {
                r.slice(file).ok_or_else(|| {
                    ParquetError::invalid(format!(
                        "column chunk range {}..{} is out of bounds for a {}-byte file (truncated or corrupt footer)",
                        r.start(),
                        r.end(),
                        file.len()
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.decode(&chunks, opts)
    }

    /// Fetch **all** planned column-chunk ranges in ONE wave and decode them.
    ///
    /// `fetch` is called at most once (not at all for an empty plan) with every range from
    /// [`Self::ranges`] in a single `Vec<Range<u64>>`, and must return one buffer per range, in
    /// order, each exactly [`ByteRange::len`] long. The backend is free to coalesce or issue the
    /// requests concurrently. Matches [`ParquetFile::open_with`].
    ///
    /// The closure shape is `FnOnce(Vec<Range<u64>>) -> Fut` with
    /// `Fut: Future<Output = Result<Vec<B>, E>>`; e.g. `|rs| store.get_ranges(&path, &rs)`
    /// with `object_store`.
    pub async fn decode_with<B, E, F, Fut>(
        self,
        fetch: F,
        opts: &DecodeOptions<'_>,
    ) -> Result<DecodedRowGroup, ReadError<E>>
    where
        B: AsRef<[u8]>,
        F: FnOnce(Vec<Range<u64>>) -> Fut,
        Fut: Future<Output = Result<Vec<B>, E>>,
    {
        check_cancel(opts.cancel)?;
        let ranges: Vec<ByteRange> = self.ranges().collect();
        let chunks = if ranges.is_empty() {
            Vec::new()
        } else {
            let wave = ranges.iter().map(|r| Range::from(*r)).collect();
            let chunks = fetch(wave).await.map_err(ReadError::Fetch)?;
            if chunks.len() != ranges.len() {
                return Err(wave_count_error(ranges.len(), chunks.len()).into());
            }
            for (bytes, range) in chunks.iter().zip(&ranges) {
                check_fetched_len(bytes.as_ref().len(), *range)?;
            }
            chunks
        };
        check_cancel(opts.cancel)?;
        Ok(self.decode(&chunks, opts)?)
    }
}

fn wave_count_error(expected: usize, got: usize) -> ParquetError {
    ParquetError::invalid(format!(
        "fetch returned {got} buffers for a wave of {expected} ranges"
    ))
}

#[inline]
fn check_fetched_len(actual: usize, range: ByteRange) -> Result<(), ParquetError> {
    if actual as u64 != range.len() {
        return Err(ParquetError::invalid(format!(
            "fetched {actual} bytes for {range}, expected exactly {}",
            range.len()
        )));
    }
    Ok(())
}

mod sealed {
    pub trait Sealed {}
}

/// Supported statistics targets are `i32`, `i64`, `f32`, `f64`, `bool`, `String` and `Vec<u8>`.
/// See [`ParquetFile::min_max`] for the ordering and type checks.
pub trait StatsValue: sealed::Sealed + Sized {
    #[doc(hidden)]
    fn min_max(file: &ParquetFile, row_group: usize, leaf: usize) -> Option<(Self, Self)>;
}

macro_rules! impl_stats_value {
    ($($t:ty => |$s:ident, $l:ident, $o:ident| $e:expr),* $(,)?) => {$(
        impl sealed::Sealed for $t {}
        impl StatsValue for $t {
            fn min_max(file: &ParquetFile, row_group: usize, leaf: usize) -> Option<(Self, Self)> {
                let meta = file.metadata();
                let $l = meta.leaves.get(leaf)?;
                let $s = meta.row_groups.get(row_group)?.column(leaf)?.statistics()?;
                let $o = meta.column_order(leaf);
                $e
            }
        }
    )*};
}

impl_stats_value! {
    i32 => |s, l, o| {
        if l.physical_type != crate::PhysicalType::Int32 { return None; }
        let (lo, hi) = s.min_max_i64(l, o)?;
        Some((lo.try_into().ok()?, hi.try_into().ok()?))
    },
    f32 => |s, l, o| {
        if l.physical_type != crate::PhysicalType::Float { return None; }
        let (lo, hi) = s.min_max_f64(l, o)?;
        Some((lo as f32, hi as f32))
    },
    Vec<u8> => |s, l, o| s.min_max_bytes(l, o),
    i64 => |s, l, o| s.min_max_i64(l, o),
    f64 => |s, l, o| s.min_max_f64(l, o),
    bool => |s, l, o| s.min_max_bool(l, o),
    String => |s, l, o| s.min_max_str(l, o).map(|(a, b)| (a.to_owned(), b.to_owned())),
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
    #[inline]
    pub fn row_group(&self) -> usize {
        self.row_group
    }

    /// Number of rows in the row group.
    #[inline]
    pub fn num_rows(&self) -> u64 {
        self.num_rows
    }

    /// Bytes reserved on behalf of these columns.
    #[inline]
    pub fn reserved_bytes(&self) -> u64 {
        self.reservation.bytes()
    }

    /// Number of decoded columns still present (not yet taken).
    #[inline]
    pub fn len(&self) -> usize {
        self.columns.iter().filter(|(_, c)| c.is_some()).count()
    }

    /// Whether no decoded columns remain.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.columns.iter().all(|(_, c)| c.is_none())
    }

    #[inline]
    fn slot(&self, leaf: usize) -> Option<usize> {
        self.columns.binary_search_by_key(&leaf, |(l, _)| *l).ok()
    }

    /// The decoded column for `leaf`, unless it was not planned or was taken.
    #[inline]
    pub fn column(&self, leaf: usize) -> Option<&DecodedColumn> {
        self.columns[self.slot(leaf)?].1.as_ref()
    }

    /// Move the decoded column for `leaf` out.
    #[inline]
    pub fn take(&mut self, leaf: usize) -> Option<DecodedColumn> {
        let i = self.slot(leaf)?;
        self.columns[i].1.take()
    }

    /// Move the decoded column for `leaf` out, returning [`ParquetError::InvalidInput`] if
    /// `leaf` was not planned or was already taken.
    pub fn take_required(&mut self, leaf: usize) -> Result<DecodedColumn, ParquetError> {
        self.take(leaf).ok_or_else(|| {
            ParquetError::invalid(format!(
                "decoded column for leaf {leaf} is missing (not planned or already taken)"
            ))
        })
    }

    /// Move the column for `leaf` out and convert it into owned, row-aligned values of type `T`
    /// (see [`FromDecodedColumn`] for every supported target and its null behaviour).
    ///
    /// Errors with [`ParquetError::InvalidInput`] when `leaf` was not planned or was already
    /// taken, the column's type does not match `T`, or the target requires non-null values and the
    /// column contains a null. The column is consumed even when conversion fails.
    ///
    /// ```no_run
    /// use parqour::{DecodeOptions, ParquetFile};
    ///
    /// let bytes = std::fs::read("example.parquet").unwrap();
    /// let file = ParquetFile::from_slice(&bytes)?;
    /// let id = file.leaf_index(&["id"])?;
    /// let tag = file.leaf_index(&["tag"])?;
    /// let mut rg = file.decode_slice(0, &[id, tag], &bytes, &DecodeOptions::default())?;
    /// let ids: Vec<i64> = rg.read(id)?; // errors if `id` holds a null
    /// let tags = rg.read::<Vec<Option<String>>>(tag)?; // nulls preserved
    /// # Ok::<(), parqour::ParquetError>(())
    /// ```
    pub fn read<T: FromDecodedColumn>(&mut self, leaf: usize) -> Result<T, ParquetError> {
        T::from_decoded(self.take_required(leaf)?)
    }

    /// Borrow remaining `(leaf_index, &DecodedColumn)` pairs in ascending leaf-index order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (usize, &DecodedColumn)> + '_ {
        self.columns
            .iter()
            .filter_map(|(l, c)| Some((*l, c.as_ref()?)))
    }

    /// The remaining `(leaf, column)` pairs in ascending leaf-index order, and the reservation
    /// that accounts for them.
    pub fn into_parts(self) -> (Vec<(usize, DecodedColumn)>, Reservation) {
        let cols = self
            .columns
            .into_iter()
            .filter_map(|(l, c)| Some((l, c?)))
            .collect();
        (cols, self.reservation)
    }
}

/// Owning iterator over remaining `(leaf_index, DecodedColumn)` pairs from a [`DecodedRowGroup`],
/// keeping the memory [`Reservation`] alive until dropped.
#[derive(Debug)]
pub struct DecodedRowGroupIter {
    inner: std::vec::IntoIter<(usize, DecodedColumn)>,
    _reservation: Reservation,
}

impl Iterator for DecodedRowGroupIter {
    type Item = (usize, DecodedColumn);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl DoubleEndedIterator for DecodedRowGroupIter {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back()
    }
}

impl ExactSizeIterator for DecodedRowGroupIter {}
impl std::iter::FusedIterator for DecodedRowGroupIter {}

impl IntoIterator for DecodedRowGroup {
    type Item = (usize, DecodedColumn);
    type IntoIter = DecodedRowGroupIter;

    fn into_iter(self) -> Self::IntoIter {
        let (cols, reservation) = self.into_parts();
        DecodedRowGroupIter {
            inner: cols.into_iter(),
            _reservation: reservation,
        }
    }
}

impl<'a> IntoIterator for &'a DecodedRowGroup {
    type Item = (usize, &'a DecodedColumn);
    type IntoIter = std::iter::FilterMap<
        std::slice::Iter<'a, (usize, Option<DecodedColumn>)>,
        fn(&'a (usize, Option<DecodedColumn>)) -> Option<(usize, &'a DecodedColumn)>,
    >;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        fn unwrap_present(
            (leaf, col): &(usize, Option<DecodedColumn>),
        ) -> Option<(usize, &DecodedColumn)> {
            Some((*leaf, col.as_ref()?))
        }
        self.columns.iter().filter_map(unwrap_present)
    }
}

/// Options for [`AdmittedRowGroup::decode`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct DecodeOptions<'a> {
    /// Verify any page checksum over its serialized payload before decoding (default true).
    pub verify_crc: bool,
    /// Cap on cumulative decoded value bytes per column chunk (default 512 MiB).
    pub max_column_bytes: usize,
    /// Polled before each column and each page; return `true` to stop with
    /// [`ParquetError::Cancelled`].
    pub cancel: Option<&'a (dyn Fn() -> bool + Sync)>,
}

impl Default for DecodeOptions<'_> {
    fn default() -> Self {
        Self {
            verify_crc: true,
            max_column_bytes: crate::limits::DEFAULT_MAX_COLUMN_BYTES,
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
        self.max_column_bytes = bytes;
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

mod waves;
pub use waves::{RowGroupWave, WaveBudget};
