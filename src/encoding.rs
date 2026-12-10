//! Parquet page decompression and value decoders (`PLAIN`, `RLE_DICTIONARY`, `RLE`,
//! `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`).

use std::borrow::Cow;
use std::iter::FusedIterator;

use crate::compact::CompactReader;
use crate::memory::{MemoryError, Reservation};
use crate::metadata::{
    ColumnMetaData, CompressionCodec, Encoding, LeafColumn, PageHeaderKind, PhysicalType,
    read_page_header,
};
use crate::{ParquetError, Unsupported};

/// Maximum uncompressed size of a single Parquet page.
pub const MAX_UNCOMPRESSED_PAGE_BYTES: usize = 64 * 1024 * 1024;
/// Default cap on cumulative decoded value bytes across all pages of one column chunk.
pub const DEFAULT_MAX_COLUMN_BYTES: usize = 512 * 1024 * 1024;
/// Maximum number of values allowed in a single Parquet data or dictionary page.
pub const MAX_PAGE_VALUES: usize = 4 * 1024 * 1024;
/// Maximum number of values allowed in a single Parquet column chunk.
pub const MAX_COLUMN_CHUNK_VALUES: usize = 16 * 1024 * 1024;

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
    #[inline]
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
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }
    /// Whether there are no values.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Concatenated payload.
    #[inline]
    pub fn data(&self) -> &[u8] {
        &self.data
    }
    /// Boundaries of each value within the payload.
    #[inline]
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
    /// Moves all values from `other` into `self`, returning an error if the combined payload
    /// exceeds the `u32` offset range.
    pub fn append(&mut self, other: &mut Self) -> Result<(), ParquetError> {
        if other.is_empty() {
            return Ok(());
        }
        let base = self.data.len() as u32;
        self.end_after(other.data.len())?;
        self.data.extend_from_slice(&other.data);
        self.offsets
            .extend(other.offsets[1..].iter().map(|&o| base + o));
        other.data.clear();
        other.offsets.truncate(1);
        Ok(())
    }
    /// Borrows one value by index.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&[u8]> {
        let bounds = self.offsets.get(index..)?.get(..2)?;
        Some(&self.data[bounds[0] as usize..bounds[1] as usize])
    }
    /// Iterates over borrowed values.
    #[inline]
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

impl<'a> IntoIterator for &'a ByteArrayBuffer {
    type Item = &'a [u8];
    type IntoIter = ByteArrayIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl std::ops::Index<usize> for ByteArrayBuffer {
    type Output = [u8];
    #[inline]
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
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.bounds
            .next()
            .map(|b| &self.data[b[0] as usize..b[1] as usize])
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.bounds.size_hint()
    }
}
impl DoubleEndedIterator for ByteArrayIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.bounds
            .next_back()
            .map(|b| &self.data[b[0] as usize..b[1] as usize])
    }
}
impl ExactSizeIterator for ByteArrayIter<'_> {}
impl FusedIterator for ByteArrayIter<'_> {}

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

#[inline]
fn extend_dict_copy<T: Copy>(
    dst: &mut Vec<T>,
    d: &[T],
    indices: &[u32],
    decoded_bytes: &mut usize,
    max_column_bytes: usize,
) -> Result<(), ParquetError> {
    charge_decoded_bytes(
        decoded_bytes,
        indices.len().saturating_mul(std::mem::size_of::<T>()),
        max_column_bytes,
    )?;
    for &i in indices {
        dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
    }
    Ok(())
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
    #[inline]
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
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        match self {
            Self::Boolean(_) => "BOOLEAN",
            Self::Int32(_) => "INT32",
            Self::Int64(_) => "INT64",
            Self::Int96(_) => "INT96",
            Self::Float(_) => "FLOAT",
            Self::Double(_) => "DOUBLE",
            Self::ByteArray(_) => "BYTE_ARRAY",
        }
    }

    /// Consume the dense, non-null values of an INT96 column.
    pub fn into_int96(self) -> Result<Vec<[u8; 12]>, ParquetError> {
        match self {
            Self::Int96(values) => Ok(values),
            other => Err(bad_input(format!(
                "expected INT96 column, got {}",
                other.type_name()
            ))),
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

    fn extend_from_dict(
        &mut self,
        dict: &TypedValues,
        indices: &[u32],
        decoded_bytes: &mut usize,
        max_column_bytes: usize,
    ) -> Result<(), ParquetError> {
        match (self, dict) {
            (Self::Boolean(dst), Self::Boolean(d)) => {
                extend_dict_copy(dst, d, indices, decoded_bytes, max_column_bytes)?
            }
            (Self::Int32(dst), Self::Int32(d)) => {
                extend_dict_copy(dst, d, indices, decoded_bytes, max_column_bytes)?
            }
            (Self::Int64(dst), Self::Int64(d)) => {
                extend_dict_copy(dst, d, indices, decoded_bytes, max_column_bytes)?
            }
            (Self::Int96(dst), Self::Int96(d)) => {
                extend_dict_copy(dst, d, indices, decoded_bytes, max_column_bytes)?
            }
            (Self::Float(dst), Self::Float(d)) => {
                extend_dict_copy(dst, d, indices, decoded_bytes, max_column_bytes)?
            }
            (Self::Double(dst), Self::Double(d)) => {
                extend_dict_copy(dst, d, indices, decoded_bytes, max_column_bytes)?
            }
            (Self::ByteArray(dst), Self::ByteArray(d)) => {
                let mut page_bytes = 0usize;
                for &i in indices {
                    let entry = d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?;
                    page_bytes = page_bytes
                        .checked_add(entry.len())
                        .filter(|&n| n <= MAX_UNCOMPRESSED_PAGE_BYTES)
                        .ok_or_else(|| {
                            ParquetError::LimitExceeded(format!(
                                "Parquet dictionary-decoded BYTE_ARRAY page exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}"
                            ))
                        })?;
                    charge_decoded_bytes(
                        decoded_bytes,
                        entry.len().saturating_add(4),
                        max_column_bytes,
                    )?;
                    dst.push(entry)?;
                }
            }
            _ => return Err(ParquetError::encoding("dictionary type mismatch".into())),
        }
        Ok(())
    }

    fn payload_bytes(&self) -> usize {
        match self {
            Self::Boolean(v) => v.len(),
            Self::Int32(v) => v.len().saturating_mul(4),
            Self::Int64(v) => v.len().saturating_mul(8),
            Self::Int96(v) => v.len().saturating_mul(12),
            Self::Float(v) => v.len().saturating_mul(4),
            Self::Double(v) => v.len().saturating_mul(8),
            Self::ByteArray(v) => v
                .data
                .len()
                .saturating_add(v.offsets.len().saturating_mul(4)),
        }
    }

    #[cfg(test)]
    fn append(
        &mut self,
        other: TypedValues,
        decoded_bytes: &mut usize,
        max_column_bytes: usize,
    ) -> Result<(), ParquetError> {
        let added = match &other {
            Self::ByteArray(v) => v.data.len().saturating_add(v.len().saturating_mul(4)),
            _ => other.payload_bytes(),
        };
        charge_decoded_bytes(decoded_bytes, added, max_column_bytes)?;
        match (self, other) {
            (Self::Boolean(a), Self::Boolean(mut b)) => a.append(&mut b),
            (Self::Int32(a), Self::Int32(mut b)) => a.append(&mut b),
            (Self::Int64(a), Self::Int64(mut b)) => a.append(&mut b),
            (Self::Int96(a), Self::Int96(mut b)) => a.append(&mut b),
            (Self::Float(a), Self::Float(mut b)) => a.append(&mut b),
            (Self::Double(a), Self::Double(mut b)) => a.append(&mut b),
            (Self::ByteArray(a), Self::ByteArray(mut b)) => a.append(&mut b)?,
            (dst, src) => {
                return Err(ParquetError::encoding(format!(
                    "column page type mismatch: expected {}, got {}",
                    dst.type_name(),
                    src.type_name()
                )));
            }
        }
        Ok(())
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
    #[inline]
    pub fn max_def_level(&self) -> u16 {
        match self {
            Self::Required => 0,
            Self::Optional { max_def, .. } | Self::Repeated { max_def, .. } => *max_def,
        }
    }

    /// Schema maximum repetition level (`0` unless [`Levels::Repeated`]).
    #[inline]
    pub fn max_rep_level(&self) -> u16 {
        match self {
            Self::Repeated { max_rep, .. } => *max_rep,
            Self::Required | Self::Optional { .. } => 0,
        }
    }

    /// Definition level per slot, or `None` for [`Levels::Required`].
    #[inline]
    pub fn def_levels(&self) -> Option<&[u16]> {
        match self {
            Self::Required => None,
            Self::Optional { def, .. } | Self::Repeated { def, .. } => Some(def),
        }
    }

    /// Repetition level per slot, or `None` unless [`Levels::Repeated`].
    #[inline]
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

struct FlatIter<'a, I> {
    def: Option<std::slice::Iter<'a, u16>>,
    max_def: u16,
    values: I,
}

impl<I: ExactSizeIterator> Iterator for FlatIter<'_, I> {
    type Item = Option<I::Item>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.def {
            None => self.values.next().map(Some),
            Some(def) => {
                let &d = def.next()?;
                Some(if d == self.max_def {
                    self.values.next()
                } else {
                    None
                })
            }
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = match &self.def {
            Some(def) => def.len(),
            None => self.values.len(),
        };
        (n, Some(n))
    }
}

impl<I: ExactSizeIterator> ExactSizeIterator for FlatIter<'_, I> {}
impl<I: ExactSizeIterator> FusedIterator for FlatIter<'_, I> {}

enum IntIter<'a> {
    I64(std::slice::Iter<'a, i64>),
    I32(std::slice::Iter<'a, i32>),
}

impl Iterator for IntIter<'_> {
    type Item = i64;

    #[inline]
    fn next(&mut self) -> Option<i64> {
        match self {
            Self::I64(it) => it.next().copied(),
            Self::I32(it) => it.next().map(|&v| i64::from(v)),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::I64(it) => it.size_hint(),
            Self::I32(it) => it.size_hint(),
        }
    }
}

impl ExactSizeIterator for IntIter<'_> {}
impl FusedIterator for IntIter<'_> {}

enum FloatIter<'a> {
    F64(std::slice::Iter<'a, f64>),
    F32(std::slice::Iter<'a, f32>),
}

impl Iterator for FloatIter<'_> {
    type Item = f64;

    #[inline]
    fn next(&mut self) -> Option<f64> {
        match self {
            Self::F64(it) => it.next().copied(),
            Self::F32(it) => it.next().map(|&v| f64::from(v)),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::F64(it) => it.size_hint(),
            Self::F32(it) => it.size_hint(),
        }
    }
}

impl ExactSizeIterator for FloatIter<'_> {}
impl FusedIterator for FloatIter<'_> {}

impl DecodedColumn {
    /// Assemble a column from values and levels, validating that they agree.
    ///
    /// Returns [`ParquetError::InvalidInput`] when a level exceeds its maximum, the maximums are
    /// inconsistent with the [`Levels`] variant, repetition and definition levels differ in
    /// length, or the number of defined slots differs from `values.len()`.
    pub fn new(values: TypedValues, levels: Levels) -> Result<Self, ParquetError> {
        let defined = match &levels {
            Levels::Required => values.len(),
            Levels::Optional { max_def, def } => {
                if *max_def == 0 {
                    return Err(bad_input("optional levels need max_def > 0".into()));
                }
                count_defined(def, *max_def)?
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
                if rep.iter().any(|r| r > max_rep) {
                    return Err(bad_input(format!(
                        "repetition level exceeds max_rep {max_rep}"
                    )));
                }
                count_defined(def, *max_def)?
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
    #[inline]
    pub fn values(&self) -> &TypedValues {
        &self.values
    }

    /// Definition and repetition levels.
    #[inline]
    pub fn levels(&self) -> &Levels {
        &self.levels
    }

    /// Split into values and levels.
    #[inline]
    pub fn into_parts(self) -> (TypedValues, Levels) {
        (self.values, self.levels)
    }

    /// Number of level slots (rows for non-repeated columns).
    #[inline]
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
    fn flat_iter<I>(&self, values: I) -> FlatIter<'_, I> {
        FlatIter {
            def: self.levels.def_levels().map(<[u16]>::iter),
            max_def: self.levels.max_def_level(),
            values,
        }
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

    /// Borrows scalar UTF-8 strings in row order without allocating per row, preserving nulls.
    ///
    /// Yields `Err` (including the failing row index) if a non-null entry is not valid UTF-8.
    pub fn iter_flat_str(
        &self,
    ) -> Result<
        impl ExactSizeIterator<Item = Result<Option<&str>, ParquetError>> + FusedIterator + '_,
        ParquetError,
    > {
        self.ensure_scalar("iter_flat_str")?;
        let TypedValues::ByteArray(raw) = &self.values else {
            return Err(bad_input(format!(
                "expected BYTE_ARRAY column for strings, got {}",
                self.values.type_name()
            )));
        };
        Ok(self.flat_iter(raw.iter()).enumerate().map(|(row, opt)| {
            opt.map(|b| {
                std::str::from_utf8(b).map_err(|e| {
                    ParquetError::encoding(format!("invalid UTF-8 value at row {row}: {e}"))
                })
            })
            .transpose()
        }))
    }

    /// Consume a scalar UTF-8 `BYTE_ARRAY` column into a row-aligned `Vec<Option<String>>`.
    pub fn into_flat_strings(self) -> Result<Vec<Option<String>>, ParquetError> {
        self.ensure_scalar("into_flat_strings")?;
        let TypedValues::ByteArray(raw) = &self.values else {
            return Err(bad_input(format!(
                "expected BYTE_ARRAY column for strings, got {}",
                self.values.type_name()
            )));
        };
        self.flat_iter(raw.iter())
            .enumerate()
            .map(|(row, opt)| {
                opt.map(|b| {
                    std::str::from_utf8(b).map(str::to_owned).map_err(|e| {
                        ParquetError::encoding(format!("invalid UTF-8 value at row {row}: {e}"))
                    })
                })
                .transpose()
            })
            .collect()
    }

    /// Borrows scalar binary values in row order, preserving nulls.
    pub fn iter_flat_bytes(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = Option<&[u8]>> + FusedIterator + '_, ParquetError>
    {
        self.ensure_scalar("iter_flat_bytes")?;
        let TypedValues::ByteArray(raw) = &self.values else {
            return Err(bad_input(format!(
                "expected BYTE_ARRAY column, got {}",
                self.values.type_name()
            )));
        };
        Ok(self.flat_iter(raw.iter()))
    }

    /// Copies scalar binary values into owned, row-aligned buffers.
    pub fn into_flat_bytes(self) -> Result<Vec<Option<Vec<u8>>>, ParquetError> {
        Ok(self
            .iter_flat_bytes()?
            .map(|v| v.map(<[u8]>::to_vec))
            .collect())
    }

    /// Iterates scalar `BOOLEAN` values in row order without allocating, preserving nulls.
    pub fn iter_flat_bool(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = Option<bool>> + FusedIterator + '_, ParquetError>
    {
        self.ensure_scalar("iter_flat_bool")?;
        let TypedValues::Boolean(vals) = &self.values else {
            return Err(bad_input(format!(
                "expected BOOLEAN column, got {}",
                self.values.type_name()
            )));
        };
        Ok(self.flat_iter(vals.iter().copied()))
    }

    /// Consume a `BOOLEAN` column chunk into a flat row-aligned `Vec<Option<bool>>`.
    pub fn into_flat_bool(self) -> Result<Vec<Option<bool>>, ParquetError> {
        self.ensure_scalar("into_flat_bool")?;
        let TypedValues::Boolean(vals) = self.values else {
            return Err(bad_input(format!(
                "expected BOOLEAN column, got {}",
                self.values.type_name()
            )));
        };
        Self::scatter_flat(&self.levels, vals, Ok)
    }

    /// Consume a scalar INT96 column, preserving raw bytes and null positions.
    pub fn into_flat_int96(self) -> Result<Vec<Option<[u8; 12]>>, ParquetError> {
        self.ensure_scalar("into_flat_int96")?;
        Self::scatter_flat(&self.levels, self.values.into_int96()?, Ok)
    }

    /// Iterates scalar `INT64` or `INT32` values widened to `i64` in row order without allocating.
    pub fn iter_flat_i64(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = Option<i64>> + FusedIterator + '_, ParquetError> {
        self.ensure_scalar("iter_flat_i64")?;
        let iter = match &self.values {
            TypedValues::Int64(vals) => IntIter::I64(vals.iter()),
            TypedValues::Int32(vals) => IntIter::I32(vals.iter()),
            other => {
                return Err(bad_input(format!(
                    "expected INT32 or INT64 column, got {}",
                    other.type_name()
                )));
            }
        };
        Ok(self.flat_iter(iter))
    }

    /// Consume a scalar `INT64` or `INT32` column into a row-aligned `Vec<Option<i64>>`.
    pub fn into_flat_i64(self) -> Result<Vec<Option<i64>>, ParquetError> {
        self.ensure_scalar("into_flat_i64")?;
        match self.values {
            TypedValues::Int64(vals) => Self::scatter_flat(&self.levels, vals, Ok),
            TypedValues::Int32(vals) => {
                Self::scatter_flat(&self.levels, vals, |v| Ok(i64::from(v)))
            }
            other => Err(bad_input(format!(
                "expected INT32 or INT64 column, got {}",
                other.type_name()
            ))),
        }
    }

    /// Consume a scalar `INT32` column into a row-aligned `Vec<Option<i32>>`.
    pub fn into_flat_i32(self) -> Result<Vec<Option<i32>>, ParquetError> {
        self.ensure_scalar("into_flat_i32")?;
        let TypedValues::Int32(vals) = self.values else {
            return Err(bad_input(format!(
                "expected INT32 column, got {}",
                self.values.type_name()
            )));
        };
        Self::scatter_flat(&self.levels, vals, Ok)
    }

    /// Consume a scalar `INT32` column into a row-aligned `Vec<Option<u32>>`, reinterpreting
    /// each 32-bit value's bit pattern as unsigned (Parquet's `UINT_32` physical layout).
    pub fn into_flat_u32(self) -> Result<Vec<Option<u32>>, ParquetError> {
        self.ensure_scalar("into_flat_u32")?;
        let TypedValues::Int32(vals) = self.values else {
            return Err(bad_input(format!(
                "expected INT32 column for u32, got {}",
                self.values.type_name()
            )));
        };
        Self::scatter_flat(&self.levels, vals, |v| Ok(v as u32))
    }

    /// Consume a scalar `INT64` or `INT32` column into a row-aligned `Vec<Option<u64>>`,
    /// reinterpreting each value's bit pattern as unsigned (Parquet's `UINT_64` / `UINT_32`
    /// physical layout).
    pub fn into_flat_u64(self) -> Result<Vec<Option<u64>>, ParquetError> {
        self.ensure_scalar("into_flat_u64")?;
        match self.values {
            TypedValues::Int64(vals) => Self::scatter_flat(&self.levels, vals, |v| Ok(v as u64)),
            TypedValues::Int32(vals) => {
                Self::scatter_flat(&self.levels, vals, |v| Ok(u64::from(v as u32)))
            }
            other => Err(bad_input(format!(
                "expected INT32 or INT64 column for u64, got {}",
                other.type_name()
            ))),
        }
    }

    /// Iterates scalar `DOUBLE` or `FLOAT` values widened to `f64` in row order without allocating.
    pub fn iter_flat_f64(
        &self,
    ) -> Result<impl ExactSizeIterator<Item = Option<f64>> + FusedIterator + '_, ParquetError> {
        self.ensure_scalar("iter_flat_f64")?;
        let iter = match &self.values {
            TypedValues::Double(vals) => FloatIter::F64(vals.iter()),
            TypedValues::Float(vals) => FloatIter::F32(vals.iter()),
            other => {
                return Err(bad_input(format!(
                    "expected FLOAT or DOUBLE column, got {}",
                    other.type_name()
                )));
            }
        };
        Ok(self.flat_iter(iter))
    }

    /// Consume a scalar `DOUBLE` or `FLOAT` column into a row-aligned `Vec<Option<f64>>`.
    pub fn into_flat_f64(self) -> Result<Vec<Option<f64>>, ParquetError> {
        self.ensure_scalar("into_flat_f64")?;
        match self.values {
            TypedValues::Double(vals) => Self::scatter_flat(&self.levels, vals, Ok),
            TypedValues::Float(vals) => {
                Self::scatter_flat(&self.levels, vals, |v| Ok(f64::from(v)))
            }
            other => Err(bad_input(format!(
                "expected FLOAT or DOUBLE column, got {}",
                other.type_name()
            ))),
        }
    }

    /// Consume a scalar `FLOAT` column into a row-aligned `Vec<Option<f32>>`.
    pub fn into_flat_f32(self) -> Result<Vec<Option<f32>>, ParquetError> {
        self.ensure_scalar("into_flat_f32")?;
        let TypedValues::Float(vals) = self.values else {
            return Err(bad_input(format!(
                "expected FLOAT column, got {}",
                self.values.type_name()
            )));
        };
        Self::scatter_flat(&self.levels, vals, Ok)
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
            return Err(bad_input(format!(
                "expected BYTE_ARRAY column, got {}",
                self.values.type_name()
            )));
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
                let row_idx = rows.len().saturating_sub(1);
                let s = std::str::from_utf8(b).map_err(|e| {
                    ParquetError::encoding(format!("invalid UTF-8 value at row {row_idx}: {e}"))
                })?;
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
pub(crate) fn decode_column_chunk(
    leaf: &LeafColumn,
    col_meta: &ColumnMetaData,
    chunk_bytes: &[u8],
    opts: &crate::DecodeOptions<'_>,
    reservation: &mut Reservation,
    created_by: Option<&str>,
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
    let mut rle_scratch = Vec::new();
    let mut delta_scratch = Vec::new();
    let mut delta_len_scratch = Vec::new();

    let mut out = PageOut {
        def_levels: &mut def_levels,
        rep_levels: &mut rep_levels,
        slots: &mut slots,
        values: &mut values,
        decoded_bytes: &mut decoded_bytes,
        max_column_bytes,
        admission: &mut admission,
        legacy_delta: legacy_delta_writer(created_by),
        carry_delta: false,
        rle_scratch: &mut rle_scratch,
        delta_scratch: &mut delta_scratch,
        delta_len_scratch: &mut delta_len_scratch,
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
                let raw =
                    decompress_page(col_meta.codec, compressed_slice, hdr.uncompressed_page_size)?;
                match encoding {
                    Encoding::Plain | Encoding::PlainDictionary => {
                        let mut parsed = TypedValues::empty_for(leaf.physical_type)?;
                        if matches!(
                            leaf.physical_type,
                            PhysicalType::ByteArray | PhysicalType::FixedLenByteArray
                        ) {
                            charge_decoded_bytes(out.decoded_bytes, 4, out.max_column_bytes)?;
                        }
                        decode_plain_into(
                            leaf.physical_type,
                            leaf.type_length,
                            &raw,
                            num_values,
                            &mut parsed,
                            out.decoded_bytes,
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
                let raw =
                    decompress_page(col_meta.codec, compressed_slice, hdr.uncompressed_page_size)?;
                let mut cur = raw.as_ref();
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
                    dict.as_ref(),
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
                let val_raw: Cow<'_, [u8]> = if expected_vals == 0 && val_compressed.is_empty() {
                    Cow::Borrowed(&[])
                } else if is_compressed {
                    decompress_page(col_meta.codec, val_compressed, expected_vals)?
                } else {
                    if val_compressed.len() != expected_vals {
                        return Err(ParquetError::encoding(format!(
                            "uncompressed DataPageV2 payload length {} does not match declared {}",
                            val_compressed.len(),
                            expected_vals
                        )));
                    }
                    Cow::Borrowed(val_compressed)
                };
                decode_and_append_data_page(
                    leaf,
                    encoding,
                    num_values,
                    DataPageSlices {
                        rep_bytes,
                        def_bytes,
                        val_bytes: &val_raw,
                    },
                    dict.as_ref(),
                    &mut out,
                )?;
            }
            PageHeaderKind::Index => {}
        }
    }

    if slots < total_target {
        return Err(ParquetError::encoding(format!(
            "truncated Parquet column chunk '{}': decoded {slots} values before EOF, expected {total_target}",
            leaf.path.join("."),
        )));
    }

    let mut column = DecodedColumn::new(values, Levels::for_leaf(leaf, def_levels, rep_levels))
        .map_err(|e| match e {
            ParquetError::InvalidInput(msg) => ParquetError::encoding(msg),
            other => other,
        })?;
    column.repeated_def_level = leaf.repeated_def_level;
    Ok(column)
}

fn check_page_size(uncompressed_len: usize) -> Result<(), ParquetError> {
    if uncompressed_len > MAX_UNCOMPRESSED_PAGE_BYTES {
        return Err(ParquetError::LimitExceeded(format!(
            "page length {uncompressed_len} exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}"
        )));
    }
    Ok(())
}

fn decompress_page<'a>(
    codec: CompressionCodec,
    src: &'a [u8],
    uncompressed_len: usize,
) -> Result<Cow<'a, [u8]>, ParquetError> {
    check_page_size(uncompressed_len)?;
    let decoded: Cow<'a, [u8]> = match codec {
        CompressionCodec::Unknown(_) => Err(Unsupported::Codec(codec.to_string()).into()),
        CompressionCodec::Uncompressed => {
            if src.len() != uncompressed_len {
                return Err(ParquetError::codec(format!(
                    "uncompressed Parquet page length {} does not match declared {}",
                    src.len(),
                    uncompressed_len
                )));
            }
            Ok(Cow::Borrowed(src))
        }
        CompressionCodec::Snappy => {
            crate::codec::snappy_decompress(src, uncompressed_len, MAX_UNCOMPRESSED_PAGE_BYTES)
                .map(Cow::Owned)
        }
        CompressionCodec::Gzip => {
            crate::codec::gzip_decompress(src, uncompressed_len, MAX_UNCOMPRESSED_PAGE_BYTES)
                .map(Cow::Owned)
        }
        CompressionCodec::Zstd => {
            crate::codec::zstd_decompress(src, uncompressed_len, MAX_UNCOMPRESSED_PAGE_BYTES)
                .map(Cow::Owned)
        }
        CompressionCodec::Brotli => {
            crate::codec::brotli_decompress(src, uncompressed_len, MAX_UNCOMPRESSED_PAGE_BYTES)
                .map(Cow::Owned)
        }
        CompressionCodec::Lz4Raw => {
            crate::codec::lz4_raw_decompress(src, uncompressed_len, MAX_UNCOMPRESSED_PAGE_BYTES)
                .map(Cow::Owned)
        }
        CompressionCodec::Lzo => {
            crate::codec::lzo_hadoop_decompress(src, uncompressed_len, MAX_UNCOMPRESSED_PAGE_BYTES)
                .map(Cow::Owned)
        }
        CompressionCodec::Lz4 => {
            crate::codec::lz4_hadoop_decompress(src, uncompressed_len, MAX_UNCOMPRESSED_PAGE_BYTES)
                .map(Cow::Owned)
        }
    }?;
    if decoded.len() != uncompressed_len {
        return Err(ParquetError::codec(format!(
            "decoded {} bytes, expected {uncompressed_len}",
            decoded.len()
        )));
    }
    Ok(decoded)
}

fn decode_page_values(
    leaf: &LeafColumn,
    encoding: Encoding,
    src: &[u8],
    non_null: usize,
    dict: Option<&TypedValues>,
    page: &mut PageOut<'_, '_>,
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
        Encoding::Plain => decode_plain_into(
            leaf.physical_type,
            leaf.type_length,
            src,
            non_null,
            out,
            decoded_bytes,
            max_column_bytes,
        ),
        Encoding::RleDictionary | Encoding::PlainDictionary => {
            let dict_vals = dict.ok_or_else(|| {
                ParquetError::encoding("dictionary-encoded page without dictionary page".into())
            })?;
            let bit_width = *src
                .first()
                .ok_or_else(|| ParquetError::encoding("empty RLE dictionary page".into()))?;
            let indices = &mut *page.rle_scratch;
            indices.clear();
            decode_rle_hybrid_into(&src[1..], bit_width, non_null, indices)?;
            if let TypedValues::ByteArray(entries) = dict_vals {
                let bytes = indices.iter().try_fold(0usize, |sum, &idx| {
                    let value = entries
                        .get(idx as usize)
                        .ok_or_else(|| dict_oob(idx, entries.len()))?;
                    Ok::<_, ParquetError>(sum.saturating_add(value.len()))
                })?;
                page.admission.charge_expansion(bytes, src.len())?;
            }
            out.extend_from_dict(dict_vals, indices, decoded_bytes, max_column_bytes)
        }
        Encoding::Rle => {
            if leaf.physical_type != PhysicalType::Boolean {
                return Err(ParquetError::from(Unsupported::Encoding(format!(
                    "RLE values for non-boolean {:?}",
                    leaf.physical_type
                ))));
            }
            if non_null > MAX_PAGE_VALUES {
                return Err(ParquetError::LimitExceeded(format!(
                    "RLE level count {non_null} exceeds cap {MAX_PAGE_VALUES}"
                )));
            }
            let (lvl_bytes, _) = slice_v1_level_bytes(src)?;
            charge_decoded_bytes(decoded_bytes, non_null, max_column_bytes)?;
            let TypedValues::Boolean(dst) = out else {
                unreachable!();
            };
            dst.reserve(non_null.min(65536));
            decode_rle_runs(lvl_bytes, 1, non_null, |v, take| {
                let b = v != 0;
                if take == 1 {
                    dst.push(b);
                } else {
                    dst.extend(std::iter::repeat_n(b, take));
                }
                Ok(())
            })
        }
        Encoding::DeltaBinaryPacked => match leaf.physical_type {
            PhysicalType::Int32 => {
                charge_decoded_bytes(decoded_bytes, non_null.saturating_mul(4), max_column_bytes)?;
                let TypedValues::Int32(dst) = out else {
                    unreachable!();
                };
                decode_delta_binary_packed_into(src, non_null, dst, |v| v as i32)?;
                Ok(())
            }
            PhysicalType::Int64 => {
                charge_decoded_bytes(decoded_bytes, non_null.saturating_mul(8), max_column_bytes)?;
                let TypedValues::Int64(dst) = out else {
                    unreachable!();
                };
                decode_delta_binary_packed_into(src, non_null, dst, |v| v)?;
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
            let lengths = &mut *page.delta_len_scratch;
            let data = delta_lengths_into(src, non_null, lengths)?;
            charge_decoded_bytes(decoded_bytes, data.len() + 4 * non_null, max_column_bytes)?;
            dst.end_after(data.len())?;
            let mut end = dst.data.len() as u32;
            dst.data.extend_from_slice(data);
            dst.offsets.extend(lengths.iter().map(|&len| {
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
            let bytes = decode_delta_byte_array_with_scratch(
                src,
                non_null,
                width,
                dst,
                page.carry_delta,
                max_column_bytes - *decoded_bytes,
                page.admission,
                page.delta_scratch,
                page.delta_len_scratch,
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
                return decode_rle_levels_u16_into(data, width, count, Some((max, capacity)), out);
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

    #[cfg(test)]
    fn decode(
        self,
        max: u16,
        count: usize,
        capacity: Option<usize>,
    ) -> Result<(Vec<u16>, usize), ParquetError> {
        let mut out = Vec::new();
        let present = self.decode_into(max, count, capacity, &mut out)?;
        Ok((out, present))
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
    values: &'a mut TypedValues,
    decoded_bytes: &'a mut usize,
    max_column_bytes: usize,
    rle_scratch: &'a mut Vec<u32>,
    delta_scratch: &'a mut Vec<i64>,
    delta_len_scratch: &'a mut Vec<i64>,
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
    dict: Option<&TypedValues>,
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
    decode_page_values(leaf, encoding, slices.val_bytes, non_null, dict, out)?;
    // All-null delta pages preserve the preceding delta history, if any.
    out.carry_delta = out.legacy_delta
        && encoding == Encoding::DeltaByteArray
        && (non_null > 0 || out.carry_delta);
    *out.slots += num_values;
    Ok(())
}

#[inline(always)]
fn decode_rle_runs(
    mut src: &[u8],
    bit_width: u8,
    num_values: usize,
    mut on_run: impl FnMut(u32, usize) -> Result<(), ParquetError>,
) -> Result<(), ParquetError> {
    let bw = bit_width as usize;
    let byte_width = bw.div_ceil(8);
    let mask = if bit_width == 32 {
        u32::MAX
    } else {
        (1u32 << bit_width) - 1
    };
    let mut emitted = 0usize;

    while emitted < num_values {
        let header = read_uleb128_u32(&mut src)?;
        if (header & 1) == 1 {
            // Bit-packed run: `(header >> 1)` groups of 8 values.
            let num_groups = (header >> 1) as usize;
            let total_bytes = num_groups
                .checked_mul(bw)
                .filter(|&b| b <= src.len())
                .ok_or_else(|| ParquetError::encoding("truncated bit-packed RLE run".into()))?;
            let packed = &src[..total_bytes];
            src = &src[total_bytes..];

            let mut bit_pos = 0usize;
            let take = num_groups.saturating_mul(8).min(num_values - emitted);
            for _ in 0..take {
                let byte_idx = bit_pos / 8;
                let bit_off = bit_pos % 8;
                let mut acc = 0u64;
                for k in 0..byte_width.saturating_add(1) {
                    if let Some(&b) = packed.get(byte_idx + k) {
                        acc |= (b as u64) << (k * 8);
                    }
                }
                on_run(((acc >> bit_off) as u32) & mask, 1)?;
                bit_pos += bw;
            }
            emitted += take;
        } else {
            // Repeat run: `header >> 1` repetitions of `byte_width` LE bytes.
            let count = (header >> 1) as usize;
            if src.len() < byte_width {
                return Err(ParquetError::encoding("truncated RLE repeat value".into()));
            }
            let mut v = 0u32;
            for (k, &b) in src[..byte_width].iter().enumerate() {
                v |= (b as u32) << (k * 8);
            }
            src = &src[byte_width..];
            let take = count.min(num_values - emitted);
            on_run(v, take)?;
            emitted += take;
        }
    }
    Ok(())
}

/// Decode RLE/Bit-Packed hybrid levels directly into `out`, optionally tracking and bounding
/// how many elements equal `max_def_level` before expanding repeat runs.
fn decode_rle_levels_u16_into(
    src: &[u8],
    bit_width: u8,
    num_values: usize,
    non_null_check: Option<(u16, Option<usize>)>,
    out: &mut Vec<u16>,
) -> Result<usize, ParquetError> {
    if num_values > MAX_PAGE_VALUES {
        return Err(ParquetError::LimitExceeded(format!(
            "RLE level count {num_values} exceeds cap {MAX_PAGE_VALUES}"
        )));
    }
    if bit_width == 0 {
        let non_null = match non_null_check {
            Some((0, max_nn)) => {
                if let Some(cap) = max_nn
                    && num_values > cap
                {
                    return Err(ParquetError::encoding(format!(
                        "Parquet page declares {num_values} non-null values, exceeding payload capacity {cap}"
                    )));
                }
                num_values
            }
            _ => 0,
        };
        out.resize(out.len().saturating_add(num_values), 0);
        return Ok(non_null);
    }
    if bit_width > 16 {
        return Err(ParquetError::encoding(format!(
            "invalid RLE level bit_width {bit_width}"
        )));
    }
    out.reserve(num_values.min(65536));
    let mut non_null = 0usize;
    decode_rle_runs(src, bit_width, num_values, |v, take| {
        if let Some((max_level, max_nn)) = non_null_check {
            if v > u32::from(max_level) {
                return Err(ParquetError::encoding(format!(
                    "RLE level {v} exceeds schema maximum {max_level}"
                )));
            }
            if v as u16 == max_level {
                non_null += take;
                if let Some(cap) = max_nn
                    && non_null > cap
                {
                    return Err(ParquetError::encoding(format!(
                        "Parquet page non-null count {non_null} exceeds payload capacity {cap}"
                    )));
                }
            }
        }
        let v16 = v as u16;
        if take == 1 {
            out.push(v16);
        } else {
            out.extend(std::iter::repeat_n(v16, take));
        }
        Ok(())
    })?;
    Ok(non_null)
}

/// Parquet RLE/Bit-Packed hybrid decoder writing directly into `out`.
fn decode_rle_hybrid_into(
    src: &[u8],
    bit_width: u8,
    num_values: usize,
    out: &mut Vec<u32>,
) -> Result<(), ParquetError> {
    if num_values > MAX_PAGE_VALUES {
        return Err(ParquetError::LimitExceeded(format!(
            "RLE value count {num_values} exceeds cap {MAX_PAGE_VALUES}"
        )));
    }
    if bit_width == 0 {
        out.resize(out.len().saturating_add(num_values), 0);
        return Ok(());
    }
    if bit_width > 32 {
        return Err(ParquetError::encoding(format!(
            "invalid RLE bit_width {bit_width}"
        )));
    }
    out.reserve(num_values.min(65536));
    decode_rle_runs(src, bit_width, num_values, |v, take| {
        if take == 1 {
            out.push(v);
        } else {
            out.extend(std::iter::repeat_n(v, take));
        }
        Ok(())
    })
}

#[cfg(test)]
pub(crate) fn decode_rle_hybrid(
    src: &[u8],
    bit_width: u8,
    num_values: usize,
) -> Result<Vec<u32>, ParquetError> {
    let mut out = Vec::new();
    decode_rle_hybrid_into(src, bit_width, num_values, &mut out)?;
    Ok(out)
}

fn read_uleb128_u32(src: &mut &[u8]) -> Result<u32, ParquetError> {
    let mut pos = 0usize;
    let out = crate::varint::decode_varint_u32(src, &mut pos).map_err(|e| match e {
        crate::varint::VarintError::UnexpectedEof => {
            ParquetError::encoding("unexpected EOF reading RLE varint".into())
        }
        crate::varint::VarintError::Overflow => {
            ParquetError::encoding("RLE varint overflows u32".into())
        }
    })?;
    *src = &src[pos..];
    Ok(out)
}

#[inline]
fn decode_plain_fixed_into<T, const N: usize>(
    src: &[u8],
    count: usize,
    label: &str,
    dst: &mut Vec<T>,
    decoded_bytes: &mut usize,
    max_column_bytes: usize,
    from_le: impl Fn([u8; N]) -> T,
) -> Result<(), ParquetError> {
    let need = count
        .checked_mul(N)
        .ok_or_else(|| ParquetError::encoding(format!("PLAIN {label} count overflow")))?;
    if src.len() < need {
        return Err(ParquetError::encoding(format!("truncated PLAIN {label}")));
    }
    charge_decoded_bytes(decoded_bytes, need, max_column_bytes)?;
    dst.reserve(count);
    dst.extend(src[..need].as_chunks::<N>().0.iter().map(|&c| from_le(c)));
    Ok(())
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

fn decode_plain_into(
    ptype: PhysicalType,
    type_length: Option<i32>,
    src: &[u8],
    count: usize,
    out: &mut TypedValues,
    decoded_bytes: &mut usize,
    max_column_bytes: usize,
) -> Result<(), ParquetError> {
    match (ptype, out) {
        (PhysicalType::Boolean, TypedValues::Boolean(dst)) => {
            let need = count.div_ceil(8);
            if src.len() < need {
                return Err(ParquetError::encoding("truncated PLAIN booleans".into()));
            }
            charge_decoded_bytes(decoded_bytes, count, max_column_bytes)?;
            dst.reserve(count);
            for i in 0..count {
                dst.push(((src[i / 8] >> (i % 8)) & 1) != 0);
            }
            Ok(())
        }
        (PhysicalType::Int32, TypedValues::Int32(dst)) => decode_plain_fixed_into(
            src,
            count,
            "INT32",
            dst,
            decoded_bytes,
            max_column_bytes,
            i32::from_le_bytes,
        ),
        (PhysicalType::Int64, TypedValues::Int64(dst)) => decode_plain_fixed_into(
            src,
            count,
            "INT64",
            dst,
            decoded_bytes,
            max_column_bytes,
            i64::from_le_bytes,
        ),
        (PhysicalType::Float, TypedValues::Float(dst)) => decode_plain_fixed_into(
            src,
            count,
            "FLOAT",
            dst,
            decoded_bytes,
            max_column_bytes,
            f32::from_le_bytes,
        ),
        (PhysicalType::Double, TypedValues::Double(dst)) => decode_plain_fixed_into(
            src,
            count,
            "DOUBLE",
            dst,
            decoded_bytes,
            max_column_bytes,
            f64::from_le_bytes,
        ),
        (
            PhysicalType::ByteArray | PhysicalType::FixedLenByteArray,
            TypedValues::ByteArray(dst),
        ) => {
            let before = dst.data.len();
            decode_plain_bytes(
                ptype,
                type_length,
                src,
                count,
                dst,
                max_column_bytes - *decoded_bytes,
            )?;
            *decoded_bytes += dst.data.len() - before + 4 * count;
            Ok(())
        }
        (PhysicalType::Int96, TypedValues::Int96(dst)) => decode_plain_fixed_into(
            src,
            count,
            "INT96",
            dst,
            decoded_bytes,
            max_column_bytes,
            std::convert::identity,
        ),
        (PhysicalType::Unknown(id), _) => {
            Err(Unsupported::Type(format!("physical type id {id}")).into())
        }
        _ => Err(ParquetError::encoding("column page type mismatch".into())),
    }
}

#[cfg(test)]
fn decode_plain_values(
    ptype: PhysicalType,
    type_length: Option<i32>,
    src: &[u8],
    count: usize,
) -> Result<(TypedValues, &[u8]), ParquetError> {
    let mut out = TypedValues::empty_for(ptype)?;
    let mut decoded_bytes = 0usize;
    decode_plain_into(
        ptype,
        type_length,
        src,
        count,
        &mut out,
        &mut decoded_bytes,
        usize::MAX,
    )?;
    Ok((out, &[]))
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

fn decode_delta_binary_packed_into<T>(
    src: &[u8],
    expected_count: usize,
    out: &mut Vec<T>,
    mut convert: impl FnMut(i64) -> T,
) -> Result<usize, ParquetError> {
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
        return Ok(r.pos());
    }
    let vals_per_mini = block_size / miniblocks_per_block;

    out.reserve(total_count.min(65536));
    out.push(convert(first_value));
    let mut emitted = 1usize;
    let mut prev = first_value;

    while emitted < total_count {
        let min_delta = r.read_i64()?;
        let bws = r.read_bytes(miniblocks_per_block)?;
        for &bw in bws {
            if emitted >= total_count {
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
            let take = vals_per_mini.min(total_count - emitted);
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
                out.push(convert(prev));
            }
            emitted += take;
        }
    }
    Ok(r.pos())
}

#[cfg(test)]
fn decode_delta_binary_packed(
    src: &[u8],
    expected_count: usize,
) -> Result<(Vec<i64>, usize), ParquetError> {
    let mut out = Vec::new();
    let used = decode_delta_binary_packed_into(src, expected_count, &mut out, |v| v)?;
    Ok((out, used))
}

// Validate all lengths before using them as slice boundaries or allocating payload storage.
fn delta_lengths_into<'a>(
    src: &'a [u8],
    count: usize,
    lengths: &mut Vec<i64>,
) -> Result<&'a [u8], ParquetError> {
    lengths.clear();
    let used = decode_delta_binary_packed_into(src, count, lengths, |v| v)?;
    let data = &src[used..];
    let mut total = 0usize;
    for &len in lengths.iter() {
        let len = usize::try_from(len)
            .map_err(|_| ParquetError::encoding("invalid DELTA_LENGTH_BYTE_ARRAY len".into()))?;
        total = total
            .checked_add(len)
            .filter(|&n| n <= data.len())
            .ok_or_else(|| {
                ParquetError::encoding("truncated DELTA_LENGTH_BYTE_ARRAY payload".into())
            })?;
    }
    Ok(&data[..total])
}

#[allow(clippy::too_many_arguments)]
fn decode_delta_byte_array_with_scratch(
    src: &[u8],
    count: usize,
    width: Option<usize>,
    out: &mut ByteArrayBuffer,
    carry: bool,
    remaining_column_bytes: usize,
    admission: &mut Admission<'_>,
    prefixes: &mut Vec<i64>,
    lengths: &mut Vec<i64>,
) -> Result<usize, ParquetError> {
    prefixes.clear();
    let used = decode_delta_binary_packed_into(src, count, prefixes, |v| v)?;
    let mut suffixes = delta_lengths_into(&src[used..], count, lengths)?;
    let mut prev = if carry {
        out.iter().next_back().map_or(0, <[_]>::len)
    } else {
        0
    };
    let mut bytes = 0usize;
    for (&p, &len) in prefixes.iter().zip(lengths.iter()) {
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
    for (&prefix, &len) in prefixes.iter().zip(lengths.iter()) {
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
fn decode_delta_byte_array(
    src: &[u8],
    count: usize,
    width: Option<usize>,
    out: &mut ByteArrayBuffer,
    carry: bool,
    remaining_column_bytes: usize,
    admission: &mut Admission<'_>,
) -> Result<usize, ParquetError> {
    let mut prefixes = Vec::new();
    let mut lengths = Vec::new();
    decode_delta_byte_array_with_scratch(
        src,
        count,
        width,
        out,
        carry,
        remaining_column_bytes,
        admission,
        &mut prefixes,
        &mut lengths,
    )
}

#[cfg(test)]
mod tests;
