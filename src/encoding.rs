//! Parquet page decompression and value decoders (`PLAIN`, `RLE_DICTIONARY`, `RLE`,
//! `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`).

use crate::compact::CompactReader;
use crate::memory::{MemoryError, Reservation};
use crate::metadata::{
    ColumnMetaData, CompressionCodec, Encoding, LeafColumn, PageHeaderKind, PhysicalType,
    read_page_header,
};
use crate::{ParquetError, Unsupported};

mod rle;
use rle::{RleRuns, Run};

/// Maximum uncompressed size of a single Parquet page.
pub const MAX_UNCOMPRESSED_PAGE_BYTES: usize = 64 * 1024 * 1024;
/// Default cap on cumulative decoded value bytes across all pages of one column chunk.
pub const DEFAULT_MAX_COLUMN_BYTES: usize = 512 * 1024 * 1024;
/// Maximum number of values allowed in a single Parquet data or dictionary page.
pub const MAX_PAGE_VALUES: usize = 4 * 1024 * 1024;
/// Maximum number of values allowed in a single Parquet column chunk.
pub const MAX_COLUMN_CHUNK_VALUES: usize = 16 * 1024 * 1024;
/// Most values' worth of storage reserved from a page header's (unverified) value count before
/// any of them is decoded or charged; larger pages grow as they decode.
const EAGER_RESERVE_VALUES: usize = 1 << 16;

/// Cancellation callback: returns `true` once the work should stop.
pub(crate) type CancelFn<'a> = Option<&'a (dyn Fn() -> bool + Sync)>;

pub(crate) fn check_cancel(cancel: CancelFn<'_>) -> Result<(), ParquetError> {
    match cancel {
        Some(f) if f() => Err(ParquetError::Cancelled),
        _ => Ok(()),
    }
}

/// Per-column working-memory admission. `reserved` is the expansion headroom the up-front
/// estimate already covers for this column, `observed` the expansion seen so far, and `grown`
/// how much the reservation has been grown on this column's behalf.
struct Admission<'r> {
    reservation: &'r mut Reservation,
    reserved: u64,
    observed: u64,
    grown: u64,
}

impl Admission<'_> {
    // Compact dictionaries and repeated delta prefixes can produce much more WKB/string data
    // than the uncompressed column size. Admit the actual expansion before copying, but only
    // the part not already covered by the estimate. Growth is idempotent per column: the
    // reservation is grown only to the column's cumulative uncovered expansion. On `Err` the
    // whole admitted row group (and its reservation) is dropped, which releases everything.
    fn charge_expansion(&mut self, decoded: usize, encoded: usize) -> Result<(), ParquetError> {
        let extra = (decoded.saturating_sub(encoded) as u64).saturating_mul(2);
        self.charge_extra(extra)
    }

    /// Admit `extra` bytes of retained storage beyond the up-front estimate, with the same
    /// per-column idempotent growth as [`Self::charge_expansion`].
    fn charge_extra(&mut self, extra: u64) -> Result<(), ParquetError> {
        self.observed = self.observed.saturating_add(extra);
        let needed = self.observed.saturating_sub(self.reserved);
        if needed > self.grown {
            self.reservation.try_grow(needed - self.grown)?;
            self.grown = needed;
        }
        Ok(())
    }
}

/// Count the top-level rows implied by a repeated column's repetition levels.
///
/// Every row begins with a `rep_level == 0` entry, so a non-empty column whose first
/// entry is non-zero is corrupt.
pub(crate) fn repeated_row_count(rep_levels: &[u16]) -> Result<usize, ParquetError> {
    if rep_levels.first().is_some_and(|&r| r != 0) {
        return Err(ParquetError::encoding(
            "repeated column does not start a row (first repetition level != 0)".into(),
        ));
    }
    Ok(rep_levels.iter().filter(|&&r| r == 0).count())
}

/// Validate that a decoded column produced exact row-group cardinality.
///
/// Scalar leaves must have one slot per row. Repeated leaves must start exactly
/// `row_group_num_rows` rows (entries with `rep_level == 0`).
pub(crate) fn validate_row_cardinality(
    leaf: &LeafColumn,
    decoded: &DecodedColumn,
    row_group_num_rows: u64,
) -> Result<(), ParquetError> {
    let (label, rows) = match &decoded.levels {
        Levels::Repeated { rep, .. } => ("repeated", repeated_row_count(rep)?),
        Levels::Required | Levels::Optional { .. } => ("scalar", decoded.num_slots()),
    };
    if rows as u64 != row_group_num_rows {
        return Err(ParquetError::encoding(format!(
            "Parquet {label} column '{}' decoded {rows} rows, expected {row_group_num_rows}",
            leaf.path.join("."),
        )));
    }
    Ok(())
}

/// Bit width needed to RLE/bit-pack levels in `0..=max_val` (0 when `max_val == 0`).
#[inline]
pub(crate) fn bits_required(max_val: u16) -> u8 {
    if max_val == 0 {
        0
    } else {
        (16 - max_val.leading_zeros()) as u8
    }
}

/// Packed binary values with one more offset than values, starting at zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteArrayBuffer {
    data: Vec<u8>,
    offsets: Vec<u32>,
}

impl Default for ByteArrayBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteArrayBuffer {
    /// Creates an empty buffer.
    pub fn new() -> Self {
        Self::with_capacity(0, 0)
    }
    /// Reserves space for values and their concatenated payload.
    pub fn with_capacity(values: usize, data_bytes: usize) -> Self {
        let mut offsets = Vec::with_capacity(values.saturating_add(1));
        offsets.push(0);
        Self {
            data: Vec::with_capacity(data_bytes),
            offsets,
        }
    }
    /// Number of values, including empty slices.
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }
    /// Whether there are no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Concatenated payload.
    pub fn data(&self) -> &[u8] {
        &self.data
    }
    /// Boundaries of each value within the payload.
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }
    fn end_after(&self, bytes: usize) -> Result<u32, ParquetError> {
        self.data
            .len()
            .checked_add(bytes)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                ParquetError::LimitExceeded("byte array exceeds u32 offset range".into())
            })
    }
    /// Appends one value, returning an error if the payload exceeds the offset range.
    pub fn push(&mut self, bytes: &[u8]) -> Result<(), ParquetError> {
        let end = self.end_after(bytes.len())?;
        self.data.extend_from_slice(bytes);
        self.offsets.push(end);
        Ok(())
    }
    /// Appends `count` copies of `value`, doubling the copied run so a long repeat costs
    /// O(log count) copies instead of `count`. The caller checks the offset range first.
    fn push_repeated(&mut self, value: &[u8], count: usize) {
        let start = self.data.len();
        let total = value.len() * count;
        if total > 0 {
            self.data.extend_from_slice(value);
            while self.data.len() - start < total {
                let have = self.data.len() - start;
                self.data
                    .extend_from_within(start..start + have.min(total - have));
            }
        }
        self.offsets
            .extend((1..=count).map(|k| (start + k * value.len()) as u32));
    }
    /// Length of one value by index.
    fn value_len(&self, index: usize) -> Option<usize> {
        match self.offsets.get(index..)?.get(..2)? {
            [start, end] => Some((end - start) as usize),
            _ => None,
        }
    }
    /// Borrows one value by index.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&[u8]> {
        let bounds = self.offsets.get(index..)?.get(..2)?;
        Some(&self.data[bounds[0] as usize..bounds[1] as usize])
    }
    /// Iterates over borrowed values.
    pub fn iter(&self) -> ByteArrayIter<'_> {
        ByteArrayIter {
            data: &self.data,
            bounds: self.offsets.windows(2),
        }
    }
    /// Copies the values into independently owned byte vectors.
    pub fn to_vecs(&self) -> Vec<Vec<u8>> {
        self.iter().map(<[u8]>::to_vec).collect()
    }
    /// Packs slices into one buffer, checking that every offset fits.
    pub fn from_slices<I: IntoIterator<Item = B>, B: AsRef<[u8]>>(
        values: I,
    ) -> Result<Self, ParquetError> {
        let mut out = Self::new();
        for value in values {
            out.push(value.as_ref())?;
        }
        Ok(out)
    }
}

impl std::ops::Index<usize> for ByteArrayBuffer {
    type Output = [u8];
    fn index(&self, index: usize) -> &[u8] {
        let bounds = &self.offsets[index..][..2];
        &self.data[bounds[0] as usize..bounds[1] as usize]
    }
}

/// Iterator over slices in a packed byte array.
#[derive(Clone, Debug)]
pub struct ByteArrayIter<'a> {
    data: &'a [u8],
    bounds: std::slice::Windows<'a, u32>,
}
impl<'a> Iterator for ByteArrayIter<'a> {
    type Item = &'a [u8];
    fn next(&mut self) -> Option<Self::Item> {
        self.bounds
            .next()
            .map(|b| &self.data[b[0] as usize..b[1] as usize])
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.bounds.size_hint()
    }
}
impl DoubleEndedIterator for ByteArrayIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.bounds
            .next_back()
            .map(|b| &self.data[b[0] as usize..b[1] as usize])
    }
}
impl ExactSizeIterator for ByteArrayIter<'_> {}

/// Decoded typed value sequence across all non-null entries of a column chunk.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TypedValues {
    /// `BOOLEAN` values.
    Boolean(Vec<bool>),
    /// `INT32` values.
    Int32(Vec<i32>),
    /// `INT64` values.
    Int64(Vec<i64>),
    /// Raw little-endian `INT96` values in Parquet wire order.
    Int96(Vec<[u8; 12]>),
    /// `FLOAT` values.
    Float(Vec<f32>),
    /// `DOUBLE` values.
    Double(Vec<f64>),
    /// `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY` values, packed into contiguous storage.
    ByteArray(ByteArrayBuffer),
}

fn charge_decoded_bytes(
    decoded_bytes: &mut usize,
    delta: usize,
    max_column_bytes: usize,
) -> Result<(), ParquetError> {
    let next = decoded_bytes.saturating_add(delta);
    if next > max_column_bytes {
        return Err(MemoryError::too_large(next as u64, max_column_bytes as u64).into());
    }
    *decoded_bytes = next;
    Ok(())
}

/// Appends the dictionary entries selected by an `RLE_DICTIONARY` index stream.
fn extend_from_dict(
    dict: &TypedValues,
    indices: RleRuns<'_>,
    encoded_len: usize,
    page: &mut PageOut<'_, '_>,
) -> Result<(), ParquetError> {
    let (decoded_bytes, max) = (&mut *page.decoded_bytes, page.max_column_bytes);
    match (&mut *page.values, dict) {
        (TypedValues::Boolean(dst), TypedValues::Boolean(d)) => {
            extend_dict_fixed(dst, d, indices, decoded_bytes, max)
        }
        (TypedValues::Int32(dst), TypedValues::Int32(d)) => {
            extend_dict_fixed(dst, d, indices, decoded_bytes, max)
        }
        (TypedValues::Int64(dst), TypedValues::Int64(d)) => {
            extend_dict_fixed(dst, d, indices, decoded_bytes, max)
        }
        (TypedValues::Int96(dst), TypedValues::Int96(d)) => {
            extend_dict_fixed(dst, d, indices, decoded_bytes, max)
        }
        (TypedValues::Float(dst), TypedValues::Float(d)) => {
            extend_dict_fixed(dst, d, indices, decoded_bytes, max)
        }
        (TypedValues::Double(dst), TypedValues::Double(d)) => {
            extend_dict_fixed(dst, d, indices, decoded_bytes, max)
        }
        (TypedValues::ByteArray(dst), TypedValues::ByteArray(d)) => {
            let admission = &mut *page.admission;
            extend_dict_bytes(dst, d, indices, admission, decoded_bytes, max, encoded_len)
        }
        _ => Err(ParquetError::encoding("dictionary type mismatch".into())),
    }
}

/// Appends the fixed-width dictionary entries selected by `indices`, charging the column
/// budget before anything is copied.
fn extend_dict_fixed<T: Copy>(
    dst: &mut Vec<T>,
    dict: &[T],
    indices: RleRuns<'_>,
    decoded_bytes: &mut usize,
    max_column_bytes: usize,
) -> Result<(), ParquetError> {
    charge_decoded_bytes(
        decoded_bytes,
        indices.len().saturating_mul(std::mem::size_of::<T>()),
        max_column_bytes,
    )?;
    dst.reserve(indices.len());
    // Bit-packed indices are below `1 << bit_width`; when the dictionary covers that whole
    // range no literal batch can be out of bounds, so the per-batch scan is skipped.
    let literals_in_range = 1u64 << indices.bit_width() <= dict.len() as u64;
    indices.for_each(|run| {
        match run {
            // Like `main`, a zero-length run selects nothing and is not looked up.
            Run::Repeat { count: 0, .. } => {}
            Run::Repeat { value, count } => {
                let entry = *dict
                    .get(value as usize)
                    .ok_or_else(|| dict_oob(value, dict.len()))?;
                dst.extend(std::iter::repeat_n(entry, count));
            }
            Run::Literal(batch) => {
                if !literals_in_range {
                    // One bounds check per batch keeps the gather loop tight.
                    let highest = batch.iter().copied().max().unwrap_or(0);
                    if highest as usize >= dict.len() {
                        return Err(dict_oob(highest, dict.len()));
                    }
                }
                dst.extend(batch.iter().map(|&i| dict[i as usize]));
            }
        }
        Ok(())
    })
}

/// Per-page charging for dictionary-expanded binary values. Every run of output is charged
/// before it is copied, in a fixed order: the page cap on the running page total, then the
/// column budget, then pool admission. The run that takes a page past the cap is therefore
/// reported as [`ParquetError::LimitExceeded`] before the column budget or the pool is charged
/// for it.
struct ByteExpansion<'p, 'r> {
    admission: &'p mut Admission<'r>,
    decoded_bytes: &'p mut usize,
    max_column_bytes: usize,
    /// Encoded page bytes credited against admission (they are already accounted for).
    encoded_len: usize,
    /// Value bytes charged so far for this page.
    page_bytes: usize,
}

impl ByteExpansion<'_, '_> {
    /// Charges `bytes` of values and `count` offsets. Admission grows by the same total as one
    /// `charge_expansion(page_bytes, encoded_len)` for the whole page.
    fn charge(&mut self, bytes: usize, count: usize) -> Result<(), ParquetError> {
        let before = self.page_bytes;
        let after = before.saturating_add(bytes);
        if after > MAX_UNCOMPRESSED_PAGE_BYTES {
            return Err(dict_page_too_large());
        }
        charge_decoded_bytes(
            self.decoded_bytes,
            bytes.saturating_add(count.saturating_mul(4)),
            self.max_column_bytes,
        )?;
        let uncovered = |n: usize| n.saturating_sub(self.encoded_len) as u64;
        self.admission
            .charge_extra((uncovered(after) - uncovered(before)).saturating_mul(2))?;
        self.page_bytes = after;
        Ok(())
    }
}

fn dict_page_too_large() -> ParquetError {
    ParquetError::LimitExceeded(format!(
        "Parquet dictionary-decoded BYTE_ARRAY page exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}"
    ))
}

/// Dictionary entries up to this long are copied as one fixed-size window.
const SHORT_ENTRY: usize = 16;

/// Appends the binary dictionary entries selected by `indices` in one pass. Each run (a repeat,
/// or a literal batch of at most 256 indices) is validated and measured, then charged through
/// [`ByteExpansion::charge`], then copied.
fn extend_dict_bytes(
    dst: &mut ByteArrayBuffer,
    dict: &ByteArrayBuffer,
    indices: RleRuns<'_>,
    admission: &mut Admission<'_>,
    decoded_bytes: &mut usize,
    max_column_bytes: usize,
    encoded_len: usize,
) -> Result<(), ParquetError> {
    let oob = |i: u32| dict_oob(i, dict.len());
    let mut charges = ByteExpansion {
        admission,
        decoded_bytes,
        max_column_bytes,
        encoded_len,
        page_bytes: 0,
    };
    // Low-cardinality string dictionaries often hold entries of one length.
    macro_rules! uniform {
        ($($n:literal)*) => {
            match uniform_entry_len(dict, indices.len()) {
                $(Some($n) => return extend_dict_uniform::<$n>(dst, dict, indices, charges),)*
                _ => {}
            }
        };
    }
    uniform!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16);
    // For a dictionary of short entries, a zero-padded copy lets every entry be read as one
    // `SHORT_ENTRY`-byte window. It is only made when it is no larger than the page's
    // short-entry output, so its cost is amortized.
    let padded = (dict.data.len() <= SHORT_ENTRY.saturating_mul(dict.len())
        && dict.data.len() <= SHORT_ENTRY.saturating_mul(indices.len()))
    .then(|| {
        let mut padded = Vec::with_capacity(dict.data.len() + SHORT_ENTRY);
        padded.extend_from_slice(&dict.data);
        padded.resize(dict.data.len() + SHORT_ENTRY, 0);
        padded
    });
    // Offsets are charged per run, so only a bounded number is reserved up front.
    dst.offsets.reserve(indices.len().min(EAGER_RESERVE_VALUES));
    indices.for_each(|run| {
        match run {
            Run::Repeat { count: 0, .. } => {}
            Run::Repeat { value, count } => {
                let entry = dict.get(value as usize).ok_or_else(|| oob(value))?;
                let bytes = entry.len().saturating_mul(count);
                charges.charge(bytes, count)?;
                dst.end_after(bytes)?;
                match &padded {
                    // Short runs of short values: fixed-size stores beat doubling copies.
                    Some(padded)
                        if entry.len() <= SHORT_ENTRY
                            && bytes <= 1024
                            && dst.end_after(bytes + SHORT_ENTRY).is_ok() =>
                    {
                        let entries = std::iter::repeat_n(value as usize, count);
                        push_short_entries(dst, padded, &dict.offsets, entries, bytes);
                    }
                    _ => dst.push_repeated(entry, count),
                }
            }
            Run::Literal(batch) => {
                let (bytes, longest) =
                    batch.iter().try_fold((0usize, 0usize), |(sum, hi), &i| {
                        let len = dict.value_len(i as usize).ok_or_else(|| oob(i))?;
                        Ok::<_, ParquetError>((sum.saturating_add(len), hi.max(len)))
                    })?;
                charges.charge(bytes, batch.len())?;
                // The final offset bounds every intermediate one.
                dst.end_after(bytes)?;
                match &padded {
                    Some(padded)
                        if longest <= SHORT_ENTRY
                            && bytes
                                .checked_add(SHORT_ENTRY)
                                .is_some_and(|n| dst.end_after(n).is_ok()) =>
                    {
                        let entries = batch.iter().map(|&i| i as usize);
                        push_short_entries(dst, padded, &dict.offsets, entries, bytes);
                    }
                    _ => {
                        dst.data.reserve(bytes);
                        let (data, offsets) = (&dict.data, &dict.offsets);
                        for &i in batch {
                            let i = i as usize;
                            let entry = &data[offsets[i] as usize..offsets[i + 1] as usize];
                            dst.data.extend_from_slice(entry);
                            dst.offsets.push(dst.data.len() as u32);
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

/// The length shared by every entry of a non-empty `dict`, if any. Only checked when the page
/// selects at least as many values as the dictionary holds, so the scan is amortized.
fn uniform_entry_len(dict: &ByteArrayBuffer, page_values: usize) -> Option<usize> {
    let first = dict.value_len(0)?;
    (dict.len() <= page_values
        && dict
            .offsets
            .windows(2)
            .all(|w| (w[1] - w[0]) as usize == first))
    .then_some(first)
}

/// [`extend_dict_bytes`] for a dictionary whose entries are all `L` bytes: no lengths to
/// measure, arithmetic offsets, and constant-size copies.
fn extend_dict_uniform<const L: usize>(
    dst: &mut ByteArrayBuffer,
    dict: &ByteArrayBuffer,
    indices: RleRuns<'_>,
    mut charges: ByteExpansion<'_, '_>,
) -> Result<(), ParquetError> {
    let table = dict.data.as_chunks::<L>().0;
    let oob = |i: u32| dict_oob(i, table.len());
    dst.offsets.reserve(indices.len().min(EAGER_RESERVE_VALUES));
    // Grows the column by `count` entries, returning their (zeroed) storage to fill.
    fn append<const L: usize>(dst: &mut ByteArrayBuffer, count: usize) -> &mut [[u8; L]] {
        let base = dst.data.len();
        dst.offsets
            .extend((1..=count).map(|k| (base + k * L) as u32));
        dst.data.resize(base + L * count, 0);
        dst.data[base..].as_chunks_mut::<L>().0
    }
    indices.for_each(|run| {
        match run {
            Run::Repeat { count: 0, .. } => {}
            Run::Repeat { value, count } => {
                let entry = table.get(value as usize).ok_or_else(|| oob(value))?;
                let bytes = L * count;
                charges.charge(bytes, count)?;
                dst.end_after(bytes)?;
                if bytes <= 1024 {
                    append::<L>(dst, count).fill(*entry);
                } else {
                    dst.push_repeated(entry, count);
                }
            }
            Run::Literal(batch) => {
                let highest = batch.iter().copied().max().unwrap_or(0);
                if highest as usize >= table.len() {
                    return Err(oob(highest));
                }
                let bytes = L * batch.len();
                charges.charge(bytes, batch.len())?;
                dst.end_after(bytes)?;
                for (out, &i) in append::<L>(dst, batch.len()).iter_mut().zip(batch) {
                    *out = table[i as usize];
                }
            }
        }
        Ok(())
    })
}

/// Appends dictionary entries (validated indices into `offsets`, each at most `SHORT_ENTRY`
/// bytes, `bytes` in total) by copying a fixed `SHORT_ENTRY`-byte window of `padded` per entry
/// into `SHORT_ENTRY` bytes of slack past the output, which is then truncated away.
fn push_short_entries(
    dst: &mut ByteArrayBuffer,
    padded: &[u8],
    offsets: &[u32],
    entries: impl Iterator<Item = usize>,
    bytes: usize,
) {
    let start = dst.data.len();
    dst.data.resize(start + bytes + SHORT_ENTRY, 0);
    let out = &mut dst.data[start..];
    let mut pos = 0;
    for i in entries {
        let from = offsets[i] as usize;
        out[pos..pos + SHORT_ENTRY].copy_from_slice(&padded[from..from + SHORT_ENTRY]);
        pos += offsets[i + 1] as usize - from;
        dst.offsets.push((start + pos) as u32);
    }
    dst.data.truncate(start + bytes);
}

/// Moves a binary dictionary into an empty column when the final page selects every entry
/// exactly once, in order (writers often dictionary-encode unique strings that way). Returns
/// `Ok(false)` without charging anything when the indices are not the identity.
fn take_identity_dict(
    dst: &mut ByteArrayBuffer,
    dict: &mut ByteArrayBuffer,
    indices: RleRuns<'_>,
    mut charges: ByteExpansion<'_, '_>,
) -> Result<bool, ParquetError> {
    if !dst.is_empty() || indices.len() != dict.len() || !indices.is_identity()? {
        return Ok(false);
    }
    charges.charge(dict.data.len(), dict.len())?;
    std::mem::swap(dst, dict);
    Ok(true)
}

/// Interpret a legacy INT96 timestamp as Unix nanoseconds. Returns `None` for
/// an invalid nanosecond-of-day or a timestamp outside the signed 64-bit range.
pub fn int96_to_unix_nanos(raw: [u8; 12]) -> Option<i64> {
    const DAY: i128 = 86_400_000_000_000;
    let (time, date) = raw.split_at(8);
    let nanos = i128::from(u64::from_le_bytes(time.try_into().ok()?));
    let julian = i128::from(u32::from_le_bytes(date.try_into().ok()?));
    if nanos >= DAY {
        return None;
    }
    i64::try_from((julian - 2_440_588) * DAY + nanos).ok()
}

impl TypedValues {
    /// Number of values.
    pub fn len(&self) -> usize {
        match self {
            Self::Boolean(v) => v.len(),
            Self::Int32(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::Int96(v) => v.len(),
            Self::Float(v) => v.len(),
            Self::Double(v) => v.len(),
            Self::ByteArray(v) => v.len(),
        }
    }

    /// Whether there are no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Consume the dense, non-null values of an INT96 column.
    pub fn into_int96(self) -> Result<Vec<[u8; 12]>, ParquetError> {
        match self {
            Self::Int96(values) => Ok(values),
            _ => Err(bad_input("expected INT96 column".into())),
        }
    }

    fn empty_for(ptype: PhysicalType) -> Result<Self, ParquetError> {
        match ptype {
            PhysicalType::Boolean => Ok(Self::Boolean(Vec::new())),
            PhysicalType::Int32 => Ok(Self::Int32(Vec::new())),
            PhysicalType::Int64 => Ok(Self::Int64(Vec::new())),
            PhysicalType::Float => Ok(Self::Float(Vec::new())),
            PhysicalType::Double => Ok(Self::Double(Vec::new())),
            PhysicalType::ByteArray | PhysicalType::FixedLenByteArray => {
                Ok(Self::ByteArray(ByteArrayBuffer::new()))
            }
            PhysicalType::Int96 => Ok(Self::Int96(Vec::new())),
            PhysicalType::Unknown(id) => {
                Err(Unsupported::Type(format!("physical type id {id}")).into())
            }
        }
    }

    /// Retained bytes per value, or `None` for variable-width byte arrays.
    fn fixed_width(&self) -> Option<usize> {
        match self {
            Self::Boolean(_) => Some(1),
            Self::Int32(_) | Self::Float(_) => Some(4),
            Self::Int64(_) | Self::Double(_) => Some(8),
            Self::Int96(_) => Some(12),
            Self::ByteArray(_) => None,
        }
    }

    fn payload_bytes(&self) -> usize {
        match self {
            Self::ByteArray(v) => v
                .data
                .len()
                .saturating_add(v.offsets.len().saturating_mul(4)),
            _ => self.len().saturating_mul(self.fixed_width().unwrap_or(0)),
        }
    }
}

fn dict_oob(idx: u32, len: usize) -> ParquetError {
    ParquetError::encoding(format!(
        "Parquet dictionary index {idx} out of bounds for dictionary of length {len}"
    ))
}

/// Definition and repetition levels of a decoded column, shaped by the leaf's schema.
///
/// A slot is one level entry. A slot holds a value exactly when its definition level equals
/// `max_def`; [`Levels::Required`] columns hold a value in every slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Levels {
    /// No optional or repeated ancestors (`max_def == 0`, `max_rep == 0`).
    Required,
    /// Nullable, not repeated (`max_def > 0`, `max_rep == 0`).
    Optional {
        /// Schema maximum definition level.
        max_def: u16,
        /// Definition level per slot.
        def: Vec<u16>,
    },
    /// Inside at least one repeated group (`max_rep > 0`).
    Repeated {
        /// Schema maximum definition level.
        max_def: u16,
        /// Schema maximum repetition level.
        max_rep: u16,
        /// Definition level per slot.
        def: Vec<u16>,
        /// Repetition level per slot; `0` starts a new row.
        rep: Vec<u16>,
    },
}

impl Levels {
    /// Schema maximum definition level (`0` for [`Levels::Required`]).
    pub fn max_def_level(&self) -> u16 {
        match self {
            Self::Required => 0,
            Self::Optional { max_def, .. } | Self::Repeated { max_def, .. } => *max_def,
        }
    }

    /// Schema maximum repetition level (`0` unless [`Levels::Repeated`]).
    pub fn max_rep_level(&self) -> u16 {
        match self {
            Self::Repeated { max_rep, .. } => *max_rep,
            Self::Required | Self::Optional { .. } => 0,
        }
    }

    /// Definition level per slot, or `None` for [`Levels::Required`].
    pub fn def_levels(&self) -> Option<&[u16]> {
        match self {
            Self::Required => None,
            Self::Optional { def, .. } | Self::Repeated { def, .. } => Some(def),
        }
    }

    /// Repetition level per slot, or `None` unless [`Levels::Repeated`].
    pub fn rep_levels(&self) -> Option<&[u16]> {
        match self {
            Self::Repeated { rep, .. } => Some(rep),
            Self::Required | Self::Optional { .. } => None,
        }
    }

    fn for_leaf(leaf: &LeafColumn, def: Vec<u16>, rep: Vec<u16>) -> Self {
        let (max_def, max_rep) = (leaf.max_def_level, leaf.max_rep_level);
        if max_rep > 0 {
            Self::Repeated {
                max_def,
                max_rep,
                def,
                rep,
            }
        } else if max_def > 0 {
            Self::Optional { max_def, def }
        } else {
            Self::Required
        }
    }
}

/// A decoded column chunk: non-null values plus the levels that place them in rows.
///
/// The fields are private so the levels always agree with the values: every definition level
/// is at most `max_def`, every repetition level at most `max_rep`, repeated columns carry one
/// repetition level per definition level, and there is exactly one value per defined slot.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedColumn {
    repeated_def_level: Option<u16>,
    values: TypedValues,
    levels: Levels,
}

fn bad_input(msg: String) -> ParquetError {
    ParquetError::InvalidInput(msg)
}

impl DecodedColumn {
    /// Assemble a column from values and levels, validating that they agree.
    ///
    /// Returns [`ParquetError::InvalidInput`] when a level exceeds its maximum, the maximums are
    /// inconsistent with the [`Levels`] variant, repetition and definition levels differ in
    /// length, or the number of defined slots differs from `values.len()`.
    pub fn new(values: TypedValues, levels: Levels) -> Result<Self, ParquetError> {
        Self::assemble(values, levels, None)
    }

    /// [`Self::new`], except that `counted` may supply the number of defined slots when the
    /// page decoders already range-checked every level, skipping the rescan of the levels.
    fn assemble(
        values: TypedValues,
        levels: Levels,
        counted: Option<usize>,
    ) -> Result<Self, ParquetError> {
        let defined = match &levels {
            Levels::Required => values.len(),
            Levels::Optional { max_def, def } => {
                if *max_def == 0 {
                    return Err(bad_input("optional levels need max_def > 0".into()));
                }
                counted.map_or_else(|| count_defined(def, *max_def), Ok)?
            }
            Levels::Repeated {
                max_def,
                max_rep,
                def,
                rep,
            } => {
                if *max_rep == 0 || max_def < max_rep {
                    return Err(bad_input(format!(
                        "repeated levels need 0 < max_rep <= max_def, got max_rep {max_rep}, max_def {max_def}"
                    )));
                }
                if def.len() != rep.len() {
                    return Err(bad_input(format!(
                        "repeated column has {} repetition levels for {} definition levels",
                        rep.len(),
                        def.len()
                    )));
                }
                if counted.is_none() && rep.iter().any(|r| r > max_rep) {
                    return Err(bad_input(format!(
                        "repetition level exceeds max_rep {max_rep}"
                    )));
                }
                counted.map_or_else(|| count_defined(def, *max_def), Ok)?
            }
        };
        if defined != values.len() {
            return Err(bad_input(format!(
                "{defined} defined slots but {} values",
                values.len()
            )));
        }
        Ok(Self {
            values,
            levels,
            repeated_def_level: None,
        })
    }

    /// Non-null values in slot order.
    pub fn values(&self) -> &TypedValues {
        &self.values
    }

    /// Definition and repetition levels.
    pub fn levels(&self) -> &Levels {
        &self.levels
    }

    /// Split into values and levels.
    pub fn into_parts(self) -> (TypedValues, Levels) {
        (self.values, self.levels)
    }

    /// Number of level slots (rows for non-repeated columns).
    pub fn num_slots(&self) -> usize {
        self.levels
            .def_levels()
            .map_or(self.values.len(), <[u16]>::len)
    }

    /// Returns `true` when this column's schema has any repeated ancestor or leaf.
    #[inline]
    pub fn is_repeated(&self) -> bool {
        matches!(self.levels, Levels::Repeated { .. })
    }

    fn ensure_scalar(&self, method: &str) -> Result<(), ParquetError> {
        if self.is_repeated() {
            return Err(bad_input(format!(
                "{method} cannot be used on a repeated column (max_rep_level = {})",
                self.levels.max_rep_level()
            )));
        }
        Ok(())
    }

    #[inline]
    fn scatter_flat<T, U>(
        levels: &Levels,
        vals: impl IntoIterator<Item = T>,
        mut map: impl FnMut(T) -> Result<U, ParquetError>,
    ) -> Result<Vec<Option<U>>, ParquetError> {
        let mut iter = vals.into_iter();
        let Some(def) = levels.def_levels() else {
            return iter.map(|v| map(v).map(Some)).collect();
        };
        let max_def = levels.max_def_level();
        let mut out = Vec::with_capacity(def.len());
        for &d in def {
            if d == max_def {
                let v = iter.next().ok_or_else(cursor_oob)?;
                out.push(Some(map(v)?));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    /// Consume a scalar UTF-8 `BYTE_ARRAY` column into a row-aligned `Vec<Option<String>>`.
    pub fn into_flat_strings(self) -> Result<Vec<Option<String>>, ParquetError> {
        self.ensure_scalar("into_flat_strings")?;
        let TypedValues::ByteArray(raw) = self.values else {
            return Err(bad_input("expected BYTE_ARRAY column for strings".into()));
        };
        Self::scatter_flat(&self.levels, raw.iter(), |b| {
            std::str::from_utf8(b)
                .map(str::to_owned)
                .map_err(|e| ParquetError::encoding(format!("invalid UTF-8 value: {e}")))
        })
    }

    /// Borrows scalar binary values in row order, preserving nulls.
    pub fn iter_flat_bytes(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = Option<&[u8]>> + '_, ParquetError> {
        self.ensure_scalar("iter_flat_bytes")?;
        let TypedValues::ByteArray(raw) = &self.values else {
            return Err(bad_input("expected BYTE_ARRAY column".into()));
        };
        let def = self.levels.def_levels();
        let max = self.levels.max_def_level();
        let mut values = raw.iter();
        Ok((0..def.map_or(raw.len(), <[_]>::len)).map(move |i| {
            if def.is_none_or(|d| d[i] == max) {
                values.next()
            } else {
                None
            }
        }))
    }

    /// Copies scalar binary values into owned, row-aligned buffers.
    pub fn into_flat_bytes(self) -> Result<Vec<Option<Vec<u8>>>, ParquetError> {
        Ok(self
            .iter_flat_bytes()?
            .map(|v| v.map(<[u8]>::to_vec))
            .collect())
    }

    /// Consume a `BOOLEAN` column chunk into a flat row-aligned `Vec<Option<bool>>`.
    pub fn into_flat_bool(self) -> Result<Vec<Option<bool>>, ParquetError> {
        self.ensure_scalar("into_flat_bool")?;
        let TypedValues::Boolean(vals) = self.values else {
            return Err(bad_input("expected BOOLEAN column".into()));
        };
        Self::scatter_flat(&self.levels, vals, Ok)
    }

    /// Consume a scalar INT96 column, preserving raw bytes and null positions.
    pub fn into_flat_int96(self) -> Result<Vec<Option<[u8; 12]>>, ParquetError> {
        self.ensure_scalar("into_flat_int96")?;
        Self::scatter_flat(&self.levels, self.values.into_int96()?, Ok)
    }

    /// Consume a scalar `INT64` or `INT32` column into a row-aligned `Vec<Option<i64>>`.
    pub fn into_flat_i64(self) -> Result<Vec<Option<i64>>, ParquetError> {
        self.ensure_scalar("into_flat_i64")?;
        match self.values {
            TypedValues::Int64(vals) => Self::scatter_flat(&self.levels, vals, Ok),
            TypedValues::Int32(vals) => {
                Self::scatter_flat(&self.levels, vals, |v| Ok(i64::from(v)))
            }
            _ => Err(bad_input("expected integer column".into())),
        }
    }

    /// Consume a scalar `DOUBLE` or `FLOAT` column into a row-aligned `Vec<Option<f64>>`.
    pub fn into_flat_f64(self) -> Result<Vec<Option<f64>>, ParquetError> {
        self.ensure_scalar("into_flat_f64")?;
        match self.values {
            TypedValues::Double(vals) => Self::scatter_flat(&self.levels, vals, Ok),
            TypedValues::Float(vals) => {
                Self::scatter_flat(&self.levels, vals, |v| Ok(f64::from(v)))
            }
            _ => Err(bad_input("expected float/double column".into())),
        }
    }

    /// Group a repeated leaf column (`max_rep_level == 1`, e.g. `MAP` key or value leaf) into
    /// one `Vec<Option<String>>` per top-level row.
    ///
    /// Columns assembled with [`Self::new`] lack schema information. For ambiguous
    /// definition levels, use [`Self::into_row_grouped_strings_at`] with the entry level.
    /// Errors unless the repetition levels encode exactly `num_rows` rows.
    pub fn into_row_grouped_strings(
        self,
        num_rows: usize,
    ) -> Result<Vec<Vec<Option<String>>>, ParquetError> {
        // For manually assembled columns, levels 0 and max_def have the same meaning
        // for every possible entry threshold. Intermediate levels need the schema.
        if self.repeated_def_level.is_none()
            && let Levels::Repeated {
                max_rep: 1,
                max_def,
                def,
                ..
            } = &self.levels
            && def.iter().any(|&d| d > 0 && d < *max_def)
        {
            return Err(bad_input(
                "ambiguous repeated entry level; use into_row_grouped_strings_at".into(),
            ));
        }
        let entry_level = self.repeated_def_level.unwrap_or(1);
        self.into_row_grouped_strings_at(num_rows, entry_level)
    }

    /// Group nested strings, retaining a slot whenever the repeated entry itself is defined
    /// (definition level at least `entry_level`).
    ///
    /// Errors unless the repetition levels encode exactly `num_rows` rows; the check runs
    /// before any row storage is allocated.
    pub fn into_row_grouped_strings_at(
        self,
        num_rows: usize,
        entry_level: u16,
    ) -> Result<Vec<Vec<Option<String>>>, ParquetError> {
        let Levels::Repeated {
            max_def,
            max_rep,
            def,
            rep,
        } = self.levels
        else {
            return Err(bad_input("row grouping needs a repeated column".into()));
        };
        if max_rep != 1 {
            return Err(bad_input(format!(
                "row grouping needs max_rep_level == 1, got {max_rep}"
            )));
        }
        let TypedValues::ByteArray(raw) = self.values else {
            return Err(bad_input("expected BYTE_ARRAY column".into()));
        };
        // Validate the caller's row count against the rows the levels actually encode
        // before allocating, so an untrusted `num_rows` can neither over-allocate nor
        // silently pad or truncate.
        let observed = repeated_row_count(&rep)?;
        if observed != num_rows {
            return Err(bad_input(format!(
                "repeated column encodes {observed} rows, expected {num_rows}"
            )));
        }
        let mut rows: Vec<Vec<Option<String>>> = Vec::with_capacity(observed);
        let mut vi = 0usize;
        for (&d, &r) in def.iter().zip(&rep) {
            if r == 0 {
                rows.push(Vec::new());
            }
            if d == max_def {
                let b = raw.get(vi).ok_or_else(cursor_oob)?;
                let s = std::str::from_utf8(b)
                    .map_err(|e| ParquetError::encoding(format!("invalid UTF-8 value: {e}")))?;
                if let Some(cur) = rows.last_mut() {
                    cur.push(Some(s.to_string()));
                }
                vi += 1;
            } else if d >= entry_level
                && let Some(cur) = rows.last_mut()
            {
                cur.push(None);
            }
        }
        Ok(rows)
    }
}

fn count_defined(def: &[u16], max_def: u16) -> Result<usize, ParquetError> {
    let mut defined = 0;
    for &d in def {
        if d > max_def {
            return Err(bad_input(format!(
                "definition level {d} exceeds max_def {max_def}"
            )));
        }
        defined += usize::from(d == max_def);
    }
    Ok(defined)
}

fn cursor_oob() -> ParquetError {
    ParquetError::encoding("column value cursor overflow".into())
}

// Reflected IEEE polynomial, one table lookup per serialized byte.
fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut crc = i as u32;
            let mut bit = 0;
            while bit < 8 {
                crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
                bit += 1;
            }
            table[i] = crc;
            i += 1;
        }
        table
    };
    !bytes.iter().fold(u32::MAX, |crc, &b| {
        (crc >> 8) ^ TABLE[(crc as u8 ^ b) as usize]
    })
}

fn legacy_delta_writer(created_by: Option<&str>) -> bool {
    let mut words = created_by.unwrap_or_default().split_whitespace();
    if words.next() != Some("parquet-mr") {
        return false;
    }
    if words.next() != Some("version") {
        return true;
    }
    let version = words.next().unwrap_or_default();
    let release = version.split('+').next().unwrap_or_default(); // ignore build metadata
    let mut parts = release.splitn(3, '.');
    let major = parts.next().and_then(|v| v.parse::<u32>().ok());
    let minor = parts.next().and_then(|v| v.parse::<u32>().ok());
    let patch = parts.next().unwrap_or_default();
    let digits = patch.bytes().take_while(u8::is_ascii_digit).count();
    let (number, suffix) = patch.split_at(digits);
    match (major, minor, number.parse::<u32>()) {
        (Some(major), Some(minor), Ok(patch)) => {
            (major, minor, patch) < (1, 8, 0)
                || ((major, minor, patch) == (1, 8, 0) && !suffix.is_empty())
        }
        _ => true, // parquet-mr without a usable version
    }
}

fn column_value_count(num_values: u64) -> Result<usize, ParquetError> {
    usize::try_from(num_values)
        .ok()
        .filter(|&n| n <= MAX_COLUMN_CHUNK_VALUES)
        .ok_or_else(|| {
            ParquetError::LimitExceeded(format!(
                "Parquet column chunk num_values {} exceeds cap {MAX_COLUMN_CHUNK_VALUES}",
                num_values
            ))
        })
}

/// Decode every page of one column chunk (dictionary page + data pages), growing
/// `reservation` for observed expansion beyond the column's share of the up-front estimate.
/// `pages` carries decompression buffers from one column chunk to the next.
pub(crate) fn decode_column_chunk(
    leaf: &LeafColumn,
    col_meta: &ColumnMetaData,
    chunk_bytes: &[u8],
    opts: &crate::DecodeOptions<'_>,
    reservation: &mut Reservation,
    created_by: Option<&str>,
    pages: &mut PageDecompressor,
) -> Result<DecodedColumn, ParquetError> {
    let max_column_bytes = opts.max_column_bytes.unwrap_or(DEFAULT_MAX_COLUMN_BYTES);
    let mut admission = Admission {
        reservation,
        reserved: col_meta.total_uncompressed_size.saturating_mul(2),
        observed: 0,
        grown: 0,
    };
    let mut dict: Option<TypedValues> = None;
    let mut def_levels = Vec::new();
    let mut rep_levels = Vec::new();
    let mut slots = 0usize;
    let mut values = TypedValues::empty_for(leaf.physical_type)?;
    let mut decoded_bytes = 0usize;
    charge_decoded_bytes(&mut decoded_bytes, values.payload_bytes(), max_column_bytes)?;
    let mut remaining_plain = col_meta.total_uncompressed_size;

    let mut pos = 0usize;
    let total_target = column_value_count(col_meta.num_values)?;
    reserve_column(
        leaf,
        total_target,
        [&mut def_levels, &mut rep_levels],
        &mut values,
        admission.reserved.min(max_column_bytes as u64),
    );

    let mut out = PageOut {
        def_levels: &mut def_levels,
        rep_levels: &mut rep_levels,
        slots: &mut slots,
        defined: 0,
        values: &mut values,
        decoded_bytes: &mut decoded_bytes,
        max_column_bytes,
        admission: &mut admission,
        legacy_delta: legacy_delta_writer(created_by),
        carry_delta: false,
    };

    while pos < chunk_bytes.len()
        && (*out.slots < total_target
            || (total_target == 0 && col_meta.dictionary_page_offset.is_some() && dict.is_none()))
    {
        check_cancel(opts.cancel)?;
        let (hdr, hdr_len) = read_page_header(&chunk_bytes[pos..])?;
        pos += hdr_len;
        let payload_end = pos
            .checked_add(hdr.compressed_page_size)
            .filter(|&e| e <= chunk_bytes.len())
            .ok_or_else(|| ParquetError::encoding("truncated Parquet page payload".into()))?;
        let compressed_slice = &chunk_bytes[pos..payload_end];
        pos = payload_end;
        if opts.verify_crc
            && let Some(expected) = hdr.crc
        {
            let actual = crc32(compressed_slice);
            if actual != expected {
                return Err(ParquetError::encoding(format!(
                    "page CRC32 mismatch: expected {expected:08x}, got {actual:08x}"
                )));
            }
        }

        remaining_plain = remaining_plain
            .checked_sub(hdr.uncompressed_page_size as u64)
            .ok_or_else(|| {
                ParquetError::encoding("page sizes exceed declared uncompressed column size".into())
            })?;
        check_page_size(hdr.uncompressed_page_size)?;

        match hdr.kind {
            PageHeaderKind::Dictionary {
                num_values,
                encoding,
            } => {
                if dict.is_some() {
                    return Err(ParquetError::encoding(
                        "multiple dictionary pages in one column chunk".into(),
                    ));
                }
                if num_values > MAX_PAGE_VALUES {
                    return Err(ParquetError::LimitExceeded(format!(
                        "Parquet dictionary page num_values {num_values} exceeds cap {MAX_PAGE_VALUES}"
                    )));
                }
                // Dictionary offsets use the dictionary page count, independent of data rows.
                if matches!(
                    leaf.physical_type,
                    PhysicalType::ByteArray | PhysicalType::FixedLenByteArray
                ) {
                    out.admission.charge_extra((num_values as u64 + 1) * 4)?;
                }
                let raw = pages.decompress(
                    col_meta.codec,
                    compressed_slice,
                    hdr.uncompressed_page_size,
                )?;
                match encoding {
                    Encoding::Plain | Encoding::PlainDictionary => {
                        let parsed = if matches!(
                            leaf.physical_type,
                            PhysicalType::ByteArray | PhysicalType::FixedLenByteArray
                        ) {
                            let budget = out.max_column_bytes - *out.decoded_bytes;
                            check_byte_budget(4, budget)?;
                            let mut dst = ByteArrayBuffer::new();
                            decode_plain_bytes(
                                leaf.physical_type,
                                leaf.type_length,
                                raw,
                                num_values,
                                &mut dst,
                                budget - 4,
                            )?;
                            TypedValues::ByteArray(dst)
                        } else {
                            decode_plain_values(
                                leaf.physical_type,
                                leaf.type_length,
                                raw,
                                num_values,
                            )?
                            .0
                        };
                        charge_decoded_bytes(
                            out.decoded_bytes,
                            parsed.payload_bytes(),
                            out.max_column_bytes,
                        )?;
                        dict = Some(parsed);
                    }
                    other => {
                        return Err(
                            Unsupported::Encoding(format!("{other:?} dictionary page")).into()
                        );
                    }
                }
            }
            PageHeaderKind::Data {
                def_encoding,
                rep_encoding,
                num_values,
                encoding,
            } => {
                validate_data_page_num_values("data page", num_values, total_target, *out.slots)?;
                let final_page = *out.slots + num_values == total_target;
                let mut cur = pages.decompress(
                    col_meta.codec,
                    compressed_slice,
                    hdr.uncompressed_page_size,
                )?;
                let rep_bytes =
                    LevelBytes::take_v1(&mut cur, rep_encoding, leaf.max_rep_level, num_values)?;
                let def_bytes =
                    LevelBytes::take_v1(&mut cur, def_encoding, leaf.max_def_level, num_values)?;
                decode_and_append_data_page(
                    leaf,
                    encoding,
                    num_values,
                    DataPageSlices {
                        rep_bytes,
                        def_bytes,
                        val_bytes: cur,
                    },
                    dict.as_mut(),
                    final_page,
                    &mut out,
                )?;
            }
            PageHeaderKind::DataV2 {
                num_values,
                encoding,
                def_levels_byte_len,
                rep_levels_byte_len,
                is_compressed,
            } => {
                validate_data_page_num_values("DataPageV2", num_values, total_target, *out.slots)?;
                let final_page = *out.slots + num_values == total_target;
                let lvl_end = rep_levels_byte_len
                    .checked_add(def_levels_byte_len)
                    .filter(|&e| e <= compressed_slice.len())
                    .ok_or_else(|| ParquetError::encoding("truncated DataPageV2 levels".into()))?;
                let rep_bytes = (leaf.max_rep_level > 0)
                    .then_some(LevelBytes::Rle(&compressed_slice[..rep_levels_byte_len]));
                let def_bytes = (leaf.max_def_level > 0).then_some(LevelBytes::Rle(
                    &compressed_slice[rep_levels_byte_len..lvl_end],
                ));
                let val_compressed = &compressed_slice[lvl_end..];

                let expected_vals =
                    hdr.uncompressed_page_size
                        .checked_sub(lvl_end)
                        .ok_or_else(|| {
                            ParquetError::encoding(
                                "DataPageV2 level lengths exceed uncompressed_page_size".into(),
                            )
                        })?;
                let val_raw = if expected_vals == 0 && val_compressed.is_empty() {
                    &[]
                } else if is_compressed {
                    pages.decompress(col_meta.codec, val_compressed, expected_vals)?
                } else {
                    if val_compressed.len() != expected_vals {
                        return Err(ParquetError::encoding(format!(
                            "uncompressed DataPageV2 payload length {} does not match declared {}",
                            val_compressed.len(),
                            expected_vals
                        )));
                    }
                    val_compressed
                };
                decode_and_append_data_page(
                    leaf,
                    encoding,
                    num_values,
                    DataPageSlices {
                        rep_bytes,
                        def_bytes,
                        val_bytes: val_raw,
                    },
                    dict.as_mut(),
                    final_page,
                    &mut out,
                )?;
            }
            PageHeaderKind::Index => {}
        }
    }

    let defined = out.defined;
    if slots < total_target {
        return Err(ParquetError::encoding(format!(
            "truncated Parquet column chunk '{}': decoded {slots} values before EOF, expected {total_target}",
            leaf.path.join("."),
        )));
    }

    // Every level was range-checked as its page was decoded.
    let levels = Levels::for_leaf(leaf, def_levels, rep_levels);
    let mut column =
        DecodedColumn::assemble(values, levels, Some(defined)).map_err(|e| match e {
            ParquetError::InvalidInput(msg) => ParquetError::encoding(msg),
            other => other,
        })?;
    column.repeated_def_level = leaf.repeated_def_level;
    Ok(column)
}

/// Sizes the level and fixed-width value vectors for the column's declared `total_target`
/// slots up front, sparing multi-page columns repeated regrowth, but only when that storage is
/// within `limit`: the working memory already admitted for the column (and its byte budget).
/// A footer that over-declares values therefore cannot allocate beyond what was admitted.
fn reserve_column(
    leaf: &LeafColumn,
    total_target: usize,
    [def, rep]: [&mut Vec<u16>; 2],
    values: &mut TypedValues,
    limit: u64,
) {
    let levels = usize::from(leaf.max_def_level > 0) + usize::from(leaf.max_rep_level > 0);
    // Binary columns reserve only their 4-byte offsets.
    let per_slot = 2 * levels + values.fixed_width().unwrap_or(4);
    if total_target.saturating_mul(per_slot) as u64 > limit {
        return;
    }
    if leaf.max_def_level > 0 {
        def.reserve(total_target);
    }
    if leaf.max_rep_level > 0 {
        rep.reserve(total_target);
    }
    match values {
        TypedValues::Boolean(v) => v.reserve(total_target),
        TypedValues::Int32(v) => v.reserve(total_target),
        TypedValues::Int64(v) => v.reserve(total_target),
        TypedValues::Int96(v) => v.reserve(total_target),
        TypedValues::Float(v) => v.reserve(total_target),
        TypedValues::Double(v) => v.reserve(total_target),
        TypedValues::ByteArray(v) => v.offsets.reserve(total_target),
    }
}

fn check_page_size(uncompressed_len: usize) -> Result<(), ParquetError> {
    if uncompressed_len > MAX_UNCOMPRESSED_PAGE_BYTES {
        return Err(ParquetError::LimitExceeded(format!(
            "page length {uncompressed_len} exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}"
        )));
    }
    Ok(())
}

/// Page decompression state reused across the pages and column chunks of a row group: an
/// output buffer that grows to the largest page seen (covered by the plan's per-column scratch
/// estimate) and the Zstandard decoder's window and entropy tables.
#[derive(Default)]
pub(crate) struct PageDecompressor {
    scratch: Vec<u8>,
    zstd: crate::codec::ZstdDecoder,
}

impl PageDecompressor {
    /// Decompress one page payload into exactly `uncompressed_len` bytes. Uncompressed pages
    /// are borrowed from `src`; anything else stays valid until the next call.
    pub(crate) fn decompress<'a>(
        &'a mut self,
        codec: CompressionCodec,
        src: &'a [u8],
        uncompressed_len: usize,
    ) -> Result<&'a [u8], ParquetError> {
        check_page_size(uncompressed_len)?;
        match codec {
            CompressionCodec::Uncompressed => {
                if src.len() != uncompressed_len {
                    return Err(ParquetError::codec(format!(
                        "uncompressed Parquet page length {} does not match declared {}",
                        src.len(),
                        uncompressed_len
                    )));
                }
                Ok(src)
            }
            CompressionCodec::Snappy => {
                let out = page_buffer(&mut self.scratch, uncompressed_len);
                crate::codec::snappy_decompress_into(src, out)?;
                Ok(out)
            }
            CompressionCodec::Zstd => {
                let out = page_buffer(&mut self.scratch, uncompressed_len);
                crate::codec::zstd_decompress_into(&mut self.zstd, src, out)?;
                Ok(out)
            }
            _ => {
                self.scratch = decompress_owned(codec, src, uncompressed_len)?;
                Ok(&self.scratch)
            }
        }
    }
}

/// The first `len` bytes of `scratch`, growing (never shrinking) it as needed. Decoders must
/// fill the whole slice, so bytes left over from an earlier, larger page are never exposed.
fn page_buffer(scratch: &mut Vec<u8>, len: usize) -> &mut [u8] {
    if scratch.capacity() < len {
        // Growing past capacity: a fresh zeroed allocation can take demand-zero pages from the
        // OS instead of eagerly writing zeros the decoder is about to overwrite anyway, and the
        // old contents need not be copied.
        *scratch = vec![0; len];
    } else if scratch.len() < len {
        scratch.resize(len, 0);
    }
    &mut scratch[..len]
}

/// Codecs whose decoders allocate their own output.
fn decompress_owned(
    codec: CompressionCodec,
    src: &[u8],
    uncompressed_len: usize,
) -> Result<Vec<u8>, ParquetError> {
    let max = MAX_UNCOMPRESSED_PAGE_BYTES;
    let decoded = match codec {
        CompressionCodec::Gzip => crate::codec::gzip_decompress(src, uncompressed_len, max),
        CompressionCodec::Brotli => crate::codec::brotli_decompress(src, uncompressed_len, max),
        CompressionCodec::Lz4Raw => crate::codec::lz4_raw_decompress(src, uncompressed_len, max),
        CompressionCodec::Lzo => crate::codec::lzo_hadoop_decompress(src, uncompressed_len, max),
        CompressionCodec::Lz4 => crate::codec::lz4_hadoop_decompress(src, uncompressed_len, max),
        _ => Err(Unsupported::Codec(codec.to_string()).into()),
    }?;
    if decoded.len() != uncompressed_len {
        return Err(ParquetError::codec(format!(
            "decoded {} bytes, expected {uncompressed_len}",
            decoded.len()
        )));
    }
    Ok(decoded)
}

/// One-shot [`PageDecompressor::decompress`] into an owned buffer.
#[cfg(test)]
fn decompress_page(
    codec: CompressionCodec,
    src: &[u8],
    uncompressed_len: usize,
) -> Result<Vec<u8>, ParquetError> {
    PageDecompressor::default()
        .decompress(codec, src, uncompressed_len)
        .map(<[u8]>::to_vec)
}

fn decode_page_values(
    leaf: &LeafColumn,
    encoding: Encoding,
    src: &[u8],
    non_null: usize,
    dict: Option<&mut TypedValues>,
    page: &mut PageOut<'_, '_>,
    final_page: bool,
) -> Result<(), ParquetError> {
    let out = &mut *page.values;
    let decoded_bytes = &mut *page.decoded_bytes;
    let max_column_bytes = page.max_column_bytes;
    if encoding == Encoding::ByteStreamSplit {
        return decode_byte_stream_split(leaf, src, non_null, out, decoded_bytes, max_column_bytes);
    }
    if encoding == Encoding::DeltaLengthByteArray && leaf.physical_type != PhysicalType::ByteArray {
        return Err(Unsupported::Encoding(format!(
            "DELTA_LENGTH_BYTE_ARRAY for {:?}",
            leaf.physical_type
        ))
        .into());
    }
    if non_null == 0 && (src.is_empty() || encoding != Encoding::DeltaBinaryPacked) {
        return Ok(());
    }
    match encoding {
        Encoding::Plain => {
            if let TypedValues::ByteArray(dst) = out {
                let before = dst.data.len();
                decode_plain_bytes(
                    leaf.physical_type,
                    leaf.type_length,
                    src,
                    non_null,
                    dst,
                    max_column_bytes - *decoded_bytes,
                )?;
                *decoded_bytes += dst.data.len() - before + 4 * non_null;
                return Ok(());
            }
            let width = out.fixed_width().unwrap_or(0);
            charge_decoded_bytes(
                decoded_bytes,
                non_null.saturating_mul(width),
                max_column_bytes,
            )?;
            extend_plain_values(out, leaf.physical_type, leaf.type_length, src, non_null)?;
            Ok(())
        }
        Encoding::RleDictionary | Encoding::PlainDictionary => {
            let dict_vals = dict.ok_or_else(|| {
                ParquetError::encoding("dictionary-encoded page without dictionary page".into())
            })?;
            let (&bit_width, indices) = src
                .split_first()
                .ok_or_else(|| ParquetError::encoding("empty RLE dictionary page".into()))?;
            let indices = RleRuns::new(indices, bit_width, non_null)?;
            // Nothing reads the dictionary after the column's last page, so it can be moved.
            if final_page
                && let (TypedValues::ByteArray(dst), TypedValues::ByteArray(entries)) =
                    (&mut *page.values, &mut *dict_vals)
            {
                let charges = ByteExpansion {
                    admission: page.admission,
                    decoded_bytes: page.decoded_bytes,
                    max_column_bytes: page.max_column_bytes,
                    encoded_len: src.len(),
                    page_bytes: 0,
                };
                if take_identity_dict(dst, entries, indices, charges)? {
                    return Ok(());
                }
            }
            extend_from_dict(dict_vals, indices, src.len(), page)
        }
        Encoding::Rle => {
            if leaf.physical_type != PhysicalType::Boolean {
                return Err(ParquetError::from(Unsupported::Encoding(format!(
                    "RLE values for non-boolean {:?}",
                    leaf.physical_type
                ))));
            }
            let (bits, _) = slice_v1_level_bytes(src)?;
            let bits = RleRuns::new(bits, 1, non_null)?;
            charge_decoded_bytes(decoded_bytes, non_null, max_column_bytes)?;
            let TypedValues::Boolean(dst) = out else {
                unreachable!();
            };
            bits.for_each(|run| {
                match run {
                    Run::Repeat { value, count } => {
                        dst.extend(std::iter::repeat_n(value != 0, count));
                    }
                    Run::Literal(batch) => dst.extend(batch.iter().map(|&v| v != 0)),
                }
                Ok(())
            })
        }
        Encoding::DeltaBinaryPacked => match leaf.physical_type {
            PhysicalType::Int32 => {
                let (vals, _) = decode_delta_binary_packed(src, non_null)?;
                charge_decoded_bytes(
                    decoded_bytes,
                    vals.len().saturating_mul(4),
                    max_column_bytes,
                )?;
                let TypedValues::Int32(dst) = out else {
                    unreachable!();
                };
                dst.extend(vals.into_iter().map(|v| v as i32));
                Ok(())
            }
            PhysicalType::Int64 => {
                let (vals, _) = decode_delta_binary_packed(src, non_null)?;
                charge_decoded_bytes(
                    decoded_bytes,
                    vals.len().saturating_mul(8),
                    max_column_bytes,
                )?;
                let TypedValues::Int64(dst) = out else {
                    unreachable!();
                };
                dst.extend(vals);
                Ok(())
            }
            other => Err(ParquetError::from(Unsupported::Encoding(format!(
                "DELTA_BINARY_PACKED for {other:?}"
            )))),
        },
        Encoding::DeltaLengthByteArray => {
            let TypedValues::ByteArray(dst) = out else {
                unreachable!()
            };
            let (lengths, data) = delta_lengths(src, non_null)?;
            charge_decoded_bytes(decoded_bytes, data.len() + 4 * non_null, max_column_bytes)?;
            dst.end_after(data.len())?;
            let mut end = dst.data.len() as u32;
            dst.data.extend_from_slice(data);
            dst.offsets.extend(lengths.into_iter().map(|len| {
                end += len as u32;
                end
            }));
            Ok(())
        }
        Encoding::DeltaByteArray => {
            let width = match leaf.physical_type {
                PhysicalType::FixedLenByteArray => Some(fixed_width(leaf.type_length)?),
                PhysicalType::ByteArray => None,
                other => {
                    return Err(
                        Unsupported::Encoding(format!("DELTA_BYTE_ARRAY for {other:?}")).into(),
                    );
                }
            };
            let TypedValues::ByteArray(dst) = out else {
                unreachable!()
            };
            let bytes = decode_delta_byte_array(
                src,
                non_null,
                width,
                dst,
                page.carry_delta,
                max_column_bytes - *decoded_bytes,
                page.admission,
            )?;
            *decoded_bytes += bytes;
            Ok(())
        }
        other => Err(ParquetError::from(Unsupported::Encoding(format!(
            "value encoding {other:?}"
        )))),
    }
}

enum LevelBytes<'a> {
    Rle(&'a [u8]),
    BitPacked(&'a [u8]),
}

impl<'a> LevelBytes<'a> {
    fn take_v1(
        cur: &mut &'a [u8],
        encoding: Encoding,
        max: u16,
        count: usize,
    ) -> Result<Option<Self>, ParquetError> {
        if max == 0 {
            return Ok(None);
        }
        let (levels, rest) = match encoding {
            Encoding::Rle => {
                let (data, rest) = slice_v1_level_bytes(cur)?;
                (Self::Rle(data), rest)
            }
            Encoding::BitPacked => {
                let len = (count * usize::from(bits_required(max))).div_ceil(8);
                let (data, rest) = cur
                    .split_at_checked(len)
                    .ok_or_else(|| ParquetError::encoding("truncated BIT_PACKED levels".into()))?;
                (Self::BitPacked(data), rest)
            }
            _ => {
                return Err(ParquetError::from(Unsupported::Encoding(format!(
                    "V1 level encoding {encoding:?}"
                ))));
            }
        };
        *cur = rest;
        Ok(Some(levels))
    }

    /// Appends `count` levels in `0..=max` to `out`, returning how many equal `max`.
    fn decode_into(
        self,
        max: u16,
        count: usize,
        capacity: Option<usize>,
        out: &mut Vec<u16>,
    ) -> Result<usize, ParquetError> {
        let width = bits_required(max);
        let data = match self {
            Self::Rle(data) => {
                let runs = RleRuns::new(data, width, count)?;
                return rle::decode_levels_into(runs, max, capacity, out);
            }
            Self::BitPacked(data) => data,
        };
        // Deprecated BIT_PACKED levels start at the most significant bit of each byte.
        let mut bit = 0;
        let mut present = 0;
        out.reserve(count);
        for _ in 0..count {
            let mut level = 0;
            for _ in 0..width {
                level = (level << 1) | u16::from((data[bit / 8] >> (7 - bit % 8)) & 1u8);
                bit += 1;
            }
            if level > max {
                return Err(ParquetError::encoding(
                    "BIT_PACKED level exceeds schema maximum".into(),
                ));
            }
            present += usize::from(level == max);
            out.push(level);
        }
        Ok(present)
    }
}

struct DataPageSlices<'a> {
    rep_bytes: Option<LevelBytes<'a>>,
    def_bytes: Option<LevelBytes<'a>>,
    val_bytes: &'a [u8],
}

struct PageOut<'a, 'r> {
    legacy_delta: bool,
    carry_delta: bool,
    admission: &'a mut Admission<'r>,
    def_levels: &'a mut Vec<u16>,
    rep_levels: &'a mut Vec<u16>,
    slots: &'a mut usize,
    /// Slots holding a value so far (definition level at the maximum).
    defined: usize,
    values: &'a mut TypedValues,
    decoded_bytes: &'a mut usize,
    max_column_bytes: usize,
}

fn slice_v1_level_bytes(src: &[u8]) -> Result<(&[u8], &[u8]), ParquetError> {
    let Some(len_bytes) = src.get(..4).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
        return Err(ParquetError::encoding("truncated RLE level length".into()));
    };
    let byte_len = u32::from_le_bytes(len_bytes) as usize;
    let end = 4usize
        .checked_add(byte_len)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| ParquetError::encoding("truncated RLE level payload".into()))?;
    Ok((&src[4..end], &src[end..]))
}

/// Upper bound on how many non-null values `val_len` payload bytes can encode for `encoding`.
/// Returns `None` for encodings whose wire size depends on data-dependent runs/deltas.
fn max_encodable_values(
    ptype: PhysicalType,
    type_length: Option<i32>,
    encoding: Encoding,
    val_len: usize,
) -> Result<Option<usize>, ParquetError> {
    if !matches!(encoding, Encoding::Plain | Encoding::ByteStreamSplit) {
        return Ok(None);
    }
    let cap = match ptype {
        PhysicalType::Boolean => val_len.saturating_mul(8),
        PhysicalType::Int32 | PhysicalType::Float | PhysicalType::ByteArray => val_len / 4,
        PhysicalType::Int64 | PhysicalType::Double => val_len / 8,
        PhysicalType::FixedLenByteArray => {
            let flen = usize::try_from(type_length.unwrap_or(0))
                .map_err(|_| ParquetError::encoding("negative type_length".into()))?;
            val_len.checked_div(flen).unwrap_or(0)
        }
        PhysicalType::Int96 => val_len / 12,
        PhysicalType::Unknown(id) => {
            return Err(Unsupported::Type(format!("physical type id {id}")).into());
        }
    };
    Ok(Some(cap))
}

fn validate_data_page_num_values(
    label: &str,
    num_values: usize,
    total_target: usize,
    decoded: usize,
) -> Result<(), ParquetError> {
    let remaining = total_target.saturating_sub(decoded);
    if num_values > remaining {
        return Err(ParquetError::encoding(format!(
            "Parquet {label} num_values {num_values} exceeds remaining column chunk values {remaining}"
        )));
    }
    if num_values > MAX_PAGE_VALUES {
        return Err(ParquetError::LimitExceeded(format!(
            "Parquet {label} num_values {num_values} exceeds cap {MAX_PAGE_VALUES}"
        )));
    }
    Ok(())
}

fn decode_and_append_data_page(
    leaf: &LeafColumn,
    encoding: Encoding,
    num_values: usize,
    slices: DataPageSlices<'_>,
    dict: Option<&mut TypedValues>,
    final_page: bool,
    out: &mut PageOut<'_, '_>,
) -> Result<(), ParquetError> {
    let max_non_null = max_encodable_values(
        leaf.physical_type,
        leaf.type_length,
        encoding,
        slices.val_bytes.len(),
    )?;
    let non_null = match slices.def_bytes {
        Some(levels) => {
            levels.decode_into(leaf.max_def_level, num_values, max_non_null, out.def_levels)?
        }
        None => num_values,
    };
    if let Some(cap) = max_non_null
        && non_null > cap
    {
        return Err(ParquetError::encoding(format!(
            "Parquet page declares {non_null} non-null values, exceeding payload capacity {cap}"
        )));
    }
    if let Some(levels) = slices.rep_bytes {
        levels.decode_into(leaf.max_rep_level, num_values, None, out.rep_levels)?;
    }
    decode_page_values(
        leaf,
        encoding,
        slices.val_bytes,
        non_null,
        dict,
        out,
        final_page,
    )?;
    // All-null delta pages preserve the preceding delta history, if any.
    out.carry_delta = out.legacy_delta
        && encoding == Encoding::DeltaByteArray
        && (non_null > 0 || out.carry_delta);
    *out.slots += num_values;
    out.defined += non_null;
    Ok(())
}

/// Appends `count` little-endian `N`-byte values, returning the unread rest of `src`.
#[inline]
fn extend_plain_fixed<'a, T, const N: usize>(
    dst: &mut Vec<T>,
    src: &'a [u8],
    count: usize,
    label: &str,
    from_le: impl Fn([u8; N]) -> T,
) -> Result<&'a [u8], ParquetError> {
    let need = count
        .checked_mul(N)
        .ok_or_else(|| ParquetError::encoding(format!("PLAIN {label} count overflow")))?;
    let (values, rest) = src
        .split_at_checked(need)
        .ok_or_else(|| ParquetError::encoding(format!("truncated PLAIN {label}")))?;
    dst.extend(values.as_chunks::<N>().0.iter().map(|&c| from_le(c)));
    Ok(rest)
}

fn check_byte_budget(cost: usize, budget: usize) -> Result<(), ParquetError> {
    if cost > budget {
        return Err(MemoryError::too_large(cost as u64, budget as u64).into());
    }
    Ok(())
}

fn decode_plain_bytes<'a>(
    ptype: PhysicalType,
    type_length: Option<i32>,
    mut src: &'a [u8],
    count: usize,
    out: &mut ByteArrayBuffer,
    budget: usize,
) -> Result<&'a [u8], ParquetError> {
    match ptype {
        PhysicalType::ByteArray => {
            // Every PLAIN BYTE_ARRAY entry carries a 4-byte length prefix.
            let min_need = count
                .checked_mul(4)
                .ok_or_else(|| ParquetError::encoding("PLAIN BYTE_ARRAY count overflow".into()))?;
            if src.len() < min_need {
                return Err(ParquetError::encoding(
                    "truncated PLAIN BYTE_ARRAY len".into(),
                ));
            }
            let mut cost = min_need;
            check_byte_budget(cost, budget)?;
            // Every value's bytes come from `src`, so `count` offsets and at most
            // `src.len() - 4 * count` payload bytes cover the whole page.
            let payload = (src.len() - min_need).min(budget - cost);
            out.offsets.reserve(count);
            out.data.reserve(payload);
            // When all of `src` fits the budget and the offset range, no prefix of it can
            // exceed either, so the per-value checks reduce to bounds checks.
            if src.len() <= budget && out.end_after(src.len()).is_ok() {
                for _ in 0..count {
                    let (len_bytes, rest) = src.split_first_chunk::<4>().ok_or_else(|| {
                        ParquetError::encoding("truncated PLAIN BYTE_ARRAY len".into())
                    })?;
                    let (value, rest) = rest
                        .split_at_checked(u32::from_le_bytes(*len_bytes) as usize)
                        .ok_or_else(|| {
                            ParquetError::encoding("truncated PLAIN BYTE_ARRAY body".into())
                        })?;
                    out.data.extend_from_slice(value);
                    out.offsets.push(out.data.len() as u32);
                    src = rest;
                }
                return Ok(src);
            }
            for _ in 0..count {
                let Some(len_bytes) = src.get(..4).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
                    return Err(ParquetError::encoding(
                        "truncated PLAIN BYTE_ARRAY len".into(),
                    ));
                };
                let len = u32::from_le_bytes(len_bytes) as usize;
                src = &src[4..];
                if src.len() < len {
                    return Err(ParquetError::encoding(
                        "truncated PLAIN BYTE_ARRAY body".into(),
                    ));
                }
                cost = cost.saturating_add(len);
                check_byte_budget(cost, budget)?;
                out.push(&src[..len])?;
                src = &src[len..];
            }
            Ok(src)
        }
        PhysicalType::FixedLenByteArray => {
            let flen = usize::try_from(type_length.unwrap_or(0))
                .map_err(|_| ParquetError::encoding("negative type_length".into()))?;
            if flen == 0 {
                if count == 0 {
                    return Ok(src);
                }
                return Err(ParquetError::encoding(
                    "FIXED_LEN_BYTE_ARRAY requires positive type_length".into(),
                ));
            }
            let need = count.checked_mul(flen).ok_or_else(|| {
                ParquetError::encoding("FIXED_LEN_BYTE_ARRAY count overflow".into())
            })?;
            if src.len() < need {
                return Err(ParquetError::encoding(
                    "truncated FIXED_LEN_BYTE_ARRAY".into(),
                ));
            }
            check_byte_budget(need.saturating_add(count.saturating_mul(4)), budget)?;
            let base = out.data.len();
            out.end_after(need)?;
            out.data.extend_from_slice(&src[..need]);
            out.offsets
                .extend((1..=count).map(|i| (base + i * flen) as u32));
            Ok(&src[need..])
        }
        _ => unreachable!(),
    }
}

fn decode_plain_values(
    ptype: PhysicalType,
    type_length: Option<i32>,
    src: &[u8],
    count: usize,
) -> Result<(TypedValues, &[u8]), ParquetError> {
    let mut out = TypedValues::empty_for(ptype)?;
    let rest = extend_plain_values(&mut out, ptype, type_length, src, count)?;
    Ok((out, rest))
}

/// Appends `count` PLAIN values of `out`'s type (`ptype` tells `BYTE_ARRAY` from
/// `FIXED_LEN_BYTE_ARRAY`), returning the unread rest of `src`.
fn extend_plain_values<'a>(
    out: &mut TypedValues,
    ptype: PhysicalType,
    type_length: Option<i32>,
    src: &'a [u8],
    count: usize,
) -> Result<&'a [u8], ParquetError> {
    match out {
        TypedValues::Boolean(v) => {
            let need = count.div_ceil(8);
            if src.len() < need {
                return Err(ParquetError::encoding("truncated PLAIN booleans".into()));
            }
            v.extend((0..count).map(|i| ((src[i / 8] >> (i % 8)) & 1) != 0));
            Ok(&src[need..])
        }
        TypedValues::Int32(v) => extend_plain_fixed(v, src, count, "INT32", i32::from_le_bytes),
        TypedValues::Int64(v) => extend_plain_fixed(v, src, count, "INT64", i64::from_le_bytes),
        TypedValues::Float(v) => extend_plain_fixed(v, src, count, "FLOAT", f32::from_le_bytes),
        TypedValues::Double(v) => extend_plain_fixed(v, src, count, "DOUBLE", f64::from_le_bytes),
        TypedValues::Int96(v) => extend_plain_fixed(v, src, count, "INT96", std::convert::identity),
        TypedValues::ByteArray(v) => {
            decode_plain_bytes(ptype, type_length, src, count, v, usize::MAX)
        }
    }
}

fn fixed_width(type_length: Option<i32>) -> Result<usize, ParquetError> {
    type_length
        .filter(|&n| n > 0)
        .map(|n| n as usize)
        .ok_or_else(|| {
            ParquetError::encoding("FIXED_LEN_BYTE_ARRAY requires positive type_length".into())
        })
}

fn decode_byte_stream_split(
    leaf: &LeafColumn,
    src: &[u8],
    count: usize,
    out: &mut TypedValues,
    decoded_bytes: &mut usize,
    max_column_bytes: usize,
) -> Result<(), ParquetError> {
    let width = match leaf.physical_type {
        PhysicalType::Int32 | PhysicalType::Float => 4,
        PhysicalType::Int64 | PhysicalType::Double => 8,
        PhysicalType::FixedLenByteArray => fixed_width(leaf.type_length)?,
        other => {
            return Err(Unsupported::Encoding(format!("BYTE_STREAM_SPLIT for {other:?}")).into());
        }
    };
    if count.checked_mul(width) != Some(src.len()) {
        return Err(ParquetError::encoding(format!(
            "BYTE_STREAM_SPLIT length {} disagrees with {count} values of width {width}",
            src.len()
        )));
    }
    let descriptors = if leaf.physical_type == PhysicalType::FixedLenByteArray {
        count.saturating_mul(4)
    } else {
        0
    };
    charge_decoded_bytes(
        decoded_bytes,
        src.len().saturating_add(descriptors),
        max_column_bytes,
    )?;

    // Gather directly into the output so transposition needs no page-sized scratch.
    fn gather<const N: usize>(src: &[u8], count: usize) -> impl Iterator<Item = [u8; N]> + '_ {
        (0..count).map(move |i| std::array::from_fn(|lane| src[lane * count + i]))
    }
    match out {
        TypedValues::Int32(v) => v.extend(gather(src, count).map(i32::from_le_bytes)),
        TypedValues::Int64(v) => v.extend(gather(src, count).map(i64::from_le_bytes)),
        TypedValues::Float(v) => v.extend(gather(src, count).map(f32::from_le_bytes)),
        TypedValues::Double(v) => v.extend(gather(src, count).map(f64::from_le_bytes)),
        TypedValues::ByteArray(v) => {
            v.end_after(src.len())?;
            v.data.reserve(src.len());
            v.offsets.reserve(count);
            for i in 0..count {
                v.data.extend((0..width).map(|lane| src[lane * count + i]));
                v.offsets.push(v.data.len() as u32);
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn decode_delta_binary_packed(
    src: &[u8],
    expected_count: usize,
) -> Result<(Vec<i64>, usize), ParquetError> {
    let mut r = CompactReader::new(src);
    let block_size = r.read_varint_u32()? as usize;
    let miniblocks_per_block = r.read_varint_u32()? as usize;
    let total_count = r.read_varint_u32()? as usize;
    let first_value = r.read_i64()?;
    if block_size == 0
        || miniblocks_per_block == 0
        || !block_size.is_multiple_of(128)
        || !block_size.is_multiple_of(miniblocks_per_block)
        || !(block_size / miniblocks_per_block).is_multiple_of(32)
    {
        return Err(ParquetError::encoding(
            "invalid DELTA_BINARY_PACKED block".into(),
        ));
    }
    if total_count != expected_count {
        return Err(ParquetError::encoding(format!(
            "DELTA_BINARY_PACKED total_count {total_count} does not match expected {expected_count}"
        )));
    }
    if total_count == 0 {
        return Ok((Vec::new(), r.pos()));
    }
    let vals_per_mini = block_size / miniblocks_per_block;

    let mut out = Vec::with_capacity(total_count.min(65536));
    out.push(first_value);
    let mut prev = first_value;

    while out.len() < total_count {
        let min_delta = r.read_i64()?;
        let bws = r.read_bytes(miniblocks_per_block)?;
        for &bw in bws {
            if out.len() >= total_count {
                break;
            }
            if bw > 64 {
                return Err(ParquetError::encoding(format!(
                    "invalid DELTA_BINARY_PACKED bit width {bw}"
                )));
            }
            let total_bits = vals_per_mini.checked_mul(bw as usize).ok_or_else(|| {
                ParquetError::encoding("DELTA_BINARY_PACKED bit count overflow".into())
            })?;
            let byte_len = total_bits.div_ceil(8);
            let packed = r.read_bytes(byte_len)?;
            let mask = if bw == 64 { u64::MAX } else { (1u64 << bw) - 1 };
            let take = vals_per_mini.min(total_count - out.len());
            let mut bit_pos = 0usize;
            for _ in 0..take {
                let mut delta = 0u64;
                if bw > 0 {
                    let byte_idx = bit_pos / 8;
                    let bit_off = bit_pos % 8;
                    let n_bytes = ((bit_off + bw as usize).div_ceil(8)).min(9);
                    let mut acc = 0u128;
                    for k in 0..n_bytes {
                        if let Some(&b) = packed.get(byte_idx + k) {
                            acc |= (b as u128) << (k * 8);
                        }
                    }
                    delta = ((acc >> bit_off) as u64) & mask;
                }
                bit_pos += bw as usize;
                prev = prev.wrapping_add(min_delta).wrapping_add(delta as i64);
                out.push(prev);
            }
        }
    }
    Ok((out, r.pos()))
}

// Validate all lengths before using them as slice boundaries or allocating payload storage.
fn delta_lengths(src: &[u8], count: usize) -> Result<(Vec<i64>, &[u8]), ParquetError> {
    let (lengths, used) = decode_delta_binary_packed(src, count)?;
    let data = &src[used..];
    let mut total = 0usize;
    for &len in &lengths {
        let len = usize::try_from(len)
            .map_err(|_| ParquetError::encoding("invalid DELTA_LENGTH_BYTE_ARRAY len".into()))?;
        total = total
            .checked_add(len)
            .filter(|&n| n <= data.len())
            .ok_or_else(|| {
                ParquetError::encoding("truncated DELTA_LENGTH_BYTE_ARRAY payload".into())
            })?;
    }
    Ok((lengths, &data[..total]))
}

fn decode_delta_byte_array(
    src: &[u8],
    count: usize,
    width: Option<usize>,
    out: &mut ByteArrayBuffer,
    carry: bool,
    remaining_column_bytes: usize,
    admission: &mut Admission<'_>,
) -> Result<usize, ParquetError> {
    let (prefixes, used) = decode_delta_binary_packed(src, count)?;
    let (lengths, mut suffixes) = delta_lengths(&src[used..], count)?;
    let mut prev = if carry {
        out.iter().next_back().map_or(0, <[_]>::len)
    } else {
        0
    };
    let mut bytes = 0usize;
    for (&p, &len) in prefixes.iter().zip(&lengths) {
        let prefix = usize::try_from(p)
            .ok()
            .filter(|&n| n <= prev)
            .ok_or_else(|| ParquetError::encoding("DELTA_BYTE_ARRAY prefix overflow".into()))?;
        prev = prefix.saturating_add(len as usize);
        if width.is_some_and(|w| w != prev) {
            return Err(ParquetError::encoding(
                "DELTA_BYTE_ARRAY value length disagrees with type_length".into(),
            ));
        }
        bytes = bytes.saturating_add(prev);
        if bytes > MAX_UNCOMPRESSED_PAGE_BYTES {
            return Err(ParquetError::LimitExceeded(format!(
                "DELTA_BYTE_ARRAY decoded size exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}"
            )));
        }
    }
    let cost = bytes + count * 4;
    check_byte_budget(cost, remaining_column_bytes)?;
    out.end_after(bytes)?;
    admission.charge_expansion(bytes, src.len())?;
    out.data.reserve(bytes);
    out.offsets.reserve(count);
    for (prefix, len) in prefixes.into_iter().zip(lengths) {
        if prefix != 0 {
            let start = out.offsets[out.len() - 1] as usize;
            out.data.extend_from_within(start..start + prefix as usize);
        }
        let (value, rest) = suffixes.split_at(len as usize);
        out.data.extend_from_slice(value);
        out.offsets.push(out.data.len() as u32);
        suffixes = rest;
    }
    Ok(cost)
}

#[cfg(test)]
mod tests;
