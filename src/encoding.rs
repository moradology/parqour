//! Parquet page decompression and value decoders (`PLAIN`, `RLE_DICTIONARY`, `RLE`,
//! `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`).

use crate::ParquetError;
use crate::compact::CompactReader;
use crate::metadata::{
    ColumnMetaData, CompressionCodec, Encoding, LeafColumn, PageHeaderKind, PhysicalType,
    read_page_header,
};

/// Maximum uncompressed size of a single Parquet page.
pub const MAX_UNCOMPRESSED_PAGE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum cumulative decoded value bytes allowed across all pages of one Parquet column chunk (#1688).
pub const MAX_DECODED_COLUMN_BYTES: usize = 512 * 1024 * 1024;

/// Per-column working-memory admission state. `base` is the lease size when the column started
/// and `reserved` the headroom the up-front reservation already covers for this column.
struct Admission<'a> {
    lease: &'a mut crate::work::WorkingMemoryLease,
    base: u64,
    reserved: u64,
    decoded: u64,
}

// Compact dictionaries and repeated delta prefixes can produce much more WKB/string
// data than the uncompressed column size. Admit the actual expansion before copying, but
// only the part not already covered by the reservation, and idempotently: the lease is grown
// to a target derived from the column's cumulative decoded bytes rather than incremented.
fn charge_expansion(
    admission: Option<&mut Admission<'_>>,
    decoded: usize,
    encoded: usize,
) -> Result<(), ParquetError> {
    if let Some(a) = admission {
        let extra = (decoded.saturating_sub(encoded) as u64).saturating_mul(2);
        a.decoded = a.decoded.saturating_add(extra);
        let needed = a.decoded.saturating_sub(a.reserved);
        a.lease.try_grow_to(a.base.saturating_add(needed))?;
    }
    Ok(())
}

/// Maximum number of values allowed in a single Parquet data or dictionary page.
pub const MAX_PAGE_VALUES: usize = 4 * 1024 * 1024;
/// Maximum number of values allowed in a single Parquet column chunk.
pub const MAX_COLUMN_CHUNK_VALUES: usize = 16 * 1024 * 1024;

/// Count the top-level rows implied by a repeated column's repetition levels.
///
/// Every row begins with a `rep_level == 0` entry, so a non-empty column whose first
/// entry is non-zero is corrupt.
pub(crate) fn repeated_row_count(rep_levels: &[u16]) -> Result<usize, ParquetError> {
    if rep_levels.first().is_some_and(|&r| r != 0) {
        return Err(ParquetError::Format(
            "repeated column does not start a row (first repetition level != 0)".into(),
        ));
    }
    Ok(rep_levels.iter().filter(|&&r| r == 0).count())
}

/// Validate that a decoded column produced exact row-group cardinality (#1688).
///
/// Scalar leaves must have one slot per row. Repeated leaves must start exactly
/// `row_group_num_rows` rows (entries with `rep_level == 0`) and carry one repetition
/// level per definition level.
pub(crate) fn validate_scalar_cardinality(
    leaf: &LeafColumn,
    decoded: &DecodedColumn,
    row_group_num_rows: i64,
) -> Result<(), ParquetError> {
    if leaf.max_rep_level == 0 {
        if decoded.def_levels.len() as i64 != row_group_num_rows {
            return Err(ParquetError::Format(format!(
                "Parquet scalar column '{}' decoded {} slots, expected {} rows",
                leaf.path.join("."),
                decoded.def_levels.len(),
                row_group_num_rows
            )));
        }
        return Ok(());
    }
    if decoded.rep_levels.len() != decoded.def_levels.len() {
        return Err(ParquetError::Format(format!(
            "Parquet repeated column '{}' has {} repetition levels for {} definition levels",
            leaf.path.join("."),
            decoded.rep_levels.len(),
            decoded.def_levels.len()
        )));
    }
    let rows = repeated_row_count(&decoded.rep_levels)?;
    if rows as i64 != row_group_num_rows {
        return Err(ParquetError::Format(format!(
            "Parquet repeated column '{}' decoded {rows} rows, expected {row_group_num_rows}",
            leaf.path.join("."),
        )));
    }
    Ok(())
}

/// Bit width needed to RLE/bit-pack levels in `0..=max_val` (0 when `max_val == 0`).
#[inline]
pub fn bits_required(max_val: u16) -> u8 {
    if max_val == 0 {
        0
    } else {
        (16 - max_val.leading_zeros()) as u8
    }
}

/// Decoded typed value sequence across all non-null entries of a column chunk.
#[derive(Debug, Clone)]
pub enum TypedValues {
    /// `BOOLEAN` values.
    Boolean(Vec<bool>),
    /// `INT32` values.
    Int32(Vec<i32>),
    /// `INT64` values.
    Int64(Vec<i64>),
    /// `FLOAT` values.
    Float(Vec<f32>),
    /// `DOUBLE` values.
    Double(Vec<f64>),
    /// `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY` values, one buffer per value.
    ByteArray(Vec<Vec<u8>>),
}

fn charge_decoded_bytes(
    decoded_bytes: &mut usize,
    delta: usize,
    max_column_bytes: usize,
) -> Result<(), ParquetError> {
    let next = decoded_bytes
        .checked_add(delta)
        .filter(|&n| n <= max_column_bytes)
        .ok_or_else(|| {
            ParquetError::Format(format!(
                "Parquet decoded column bytes exceed cap {max_column_bytes}"
            ))
        })?;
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

impl TypedValues {
    fn new_empty(ptype: PhysicalType) -> Result<Self, ParquetError> {
        match ptype {
            PhysicalType::Boolean => Ok(Self::Boolean(Vec::new())),
            PhysicalType::Int32 => Ok(Self::Int32(Vec::new())),
            PhysicalType::Int64 => Ok(Self::Int64(Vec::new())),
            PhysicalType::Float => Ok(Self::Float(Vec::new())),
            PhysicalType::Double => Ok(Self::Double(Vec::new())),
            PhysicalType::ByteArray | PhysicalType::FixedLenByteArray => {
                Ok(Self::ByteArray(Vec::new()))
            }
            PhysicalType::Int96 => Err(ParquetError::Unsupported("Parquet INT96".into())),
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
                            ParquetError::Format(format!(
                                "Parquet dictionary-decoded BYTE_ARRAY page exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}"
                            ))
                        })?;
                    charge_decoded_bytes(
                        decoded_bytes,
                        entry.len().saturating_add(std::mem::size_of::<Vec<u8>>()),
                        max_column_bytes,
                    )?;
                    dst.push(entry.clone());
                }
            }
            _ => return Err(ParquetError::Format("dictionary type mismatch".into())),
        }
        Ok(())
    }

    fn payload_bytes(&self) -> usize {
        match self {
            Self::Boolean(v) => v.len(),
            Self::Int32(v) => v.len().saturating_mul(4),
            Self::Int64(v) => v.len().saturating_mul(8),
            Self::Float(v) => v.len().saturating_mul(4),
            Self::Double(v) => v.len().saturating_mul(8),
            Self::ByteArray(v) => v.iter().fold(0usize, |acc, b| {
                acc.saturating_add(b.len().saturating_add(std::mem::size_of::<Vec<u8>>()))
            }),
        }
    }

    fn append(
        &mut self,
        other: TypedValues,
        decoded_bytes: &mut usize,
        max_column_bytes: usize,
    ) -> Result<(), ParquetError> {
        charge_decoded_bytes(decoded_bytes, other.payload_bytes(), max_column_bytes)?;
        match (self, other) {
            (Self::Boolean(a), Self::Boolean(mut b)) => a.append(&mut b),
            (Self::Int32(a), Self::Int32(mut b)) => a.append(&mut b),
            (Self::Int64(a), Self::Int64(mut b)) => a.append(&mut b),
            (Self::Float(a), Self::Float(mut b)) => a.append(&mut b),
            (Self::Double(a), Self::Double(mut b)) => a.append(&mut b),
            (Self::ByteArray(a), Self::ByteArray(mut b)) => a.append(&mut b),
            _ => return Err(ParquetError::Format("column page type mismatch".into())),
        }
        Ok(())
    }
}

fn dict_oob(idx: u32, len: usize) -> ParquetError {
    ParquetError::Format(format!(
        "Parquet dictionary index {idx} out of bounds for dictionary of length {len}"
    ))
}

/// Decoded column chunk with exact definition/repetition levels aligned per slot.
#[derive(Debug, Clone)]
pub struct DecodedColumn {
    /// Schema maximum definition level; slots at this level carry a value.
    pub max_def_level: u16,
    /// Schema maximum repetition level; non-zero for repeated (list/map) leaves.
    pub max_rep_level: u16,
    /// Definition level per slot.
    pub def_levels: Vec<u16>,
    /// Repetition level per slot (empty for non-repeated leaves).
    pub rep_levels: Vec<u16>,
    /// Non-null values in slot order.
    pub values: TypedValues,
}

impl DecodedColumn {
    /// Returns `true` when this column's schema has any repeated ancestor or leaf
    /// (`max_rep_level > 0`).
    #[inline]
    pub const fn is_repeated(&self) -> bool {
        self.max_rep_level > 0
    }

    fn ensure_scalar(&self, method: &str) -> Result<(), ParquetError> {
        if self.max_rep_level > 0 {
            return Err(ParquetError::Format(format!(
                "{method} cannot be used on a repeated column (max_rep_level = {})",
                self.max_rep_level
            )));
        }
        Ok(())
    }

    #[inline]
    fn scatter_flat<T, U>(
        def_levels: &[u16],
        max_def_level: u16,
        vals: impl IntoIterator<Item = T>,
        mut map: impl FnMut(T) -> Result<U, ParquetError>,
    ) -> Result<Vec<Option<U>>, ParquetError> {
        let mut out = Vec::with_capacity(def_levels.len());
        let mut iter = vals.into_iter();
        for &d in def_levels {
            if d == max_def_level {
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
            return Err(ParquetError::Format(
                "expected BYTE_ARRAY column for strings".into(),
            ));
        };
        Self::scatter_flat(&self.def_levels, self.max_def_level, raw, |b| {
            String::from_utf8(b)
                .map_err(|e| ParquetError::Format(format!("invalid UTF-8 value: {e}")))
        })
    }

    /// Consume a `BYTE_ARRAY` / `FIXED_LEN_BYTE_ARRAY` column chunk, moving each value buffer out
    /// without cloning.
    pub fn take_flat_bytes(self) -> Result<Vec<Option<Vec<u8>>>, ParquetError> {
        self.ensure_scalar("take_flat_bytes")?;
        let TypedValues::ByteArray(raw) = self.values else {
            return Err(ParquetError::Format("expected BYTE_ARRAY column".into()));
        };
        Self::scatter_flat(&self.def_levels, self.max_def_level, raw, Ok)
    }

    /// Consume a `BOOLEAN` column chunk into a flat row-aligned `Vec<Option<bool>>`.
    pub fn into_flat_bool(self) -> Result<Vec<Option<bool>>, ParquetError> {
        self.ensure_scalar("into_flat_bool")?;
        let TypedValues::Boolean(vals) = self.values else {
            return Err(ParquetError::Format("expected BOOLEAN column".into()));
        };
        Self::scatter_flat(&self.def_levels, self.max_def_level, vals, Ok)
    }

    /// Consume a scalar `INT64` or `INT32` column into a row-aligned `Vec<Option<i64>>`.
    pub fn into_flat_i64(self) -> Result<Vec<Option<i64>>, ParquetError> {
        self.ensure_scalar("into_flat_i64")?;
        match self.values {
            TypedValues::Int64(vals) => {
                Self::scatter_flat(&self.def_levels, self.max_def_level, vals, Ok)
            }
            TypedValues::Int32(vals) => {
                Self::scatter_flat(&self.def_levels, self.max_def_level, vals, |v| Ok(v as i64))
            }
            _ => Err(ParquetError::Format("expected integer column".into())),
        }
    }

    /// Consume a scalar `DOUBLE` or `FLOAT` column into a row-aligned `Vec<Option<f64>>`.
    pub fn into_flat_f64(self) -> Result<Vec<Option<f64>>, ParquetError> {
        self.ensure_scalar("into_flat_f64")?;
        match self.values {
            TypedValues::Double(vals) => {
                Self::scatter_flat(&self.def_levels, self.max_def_level, vals, Ok)
            }
            TypedValues::Float(vals) => {
                Self::scatter_flat(&self.def_levels, self.max_def_level, vals, |v| Ok(v as f64))
            }
            _ => Err(ParquetError::Format("expected float/double column".into())),
        }
    }

    /// Group a repeated leaf column (`max_rep_level == 1`, e.g. `MAP` key or value leaf) into
    /// one `Vec<Option<String>>` per top-level row.
    ///
    /// Returns [`ParquetError::Format`] unless the repetition levels encode exactly
    /// `num_rows` rows.
    pub fn into_row_grouped_strings(
        self,
        num_rows: usize,
    ) -> Result<Vec<Vec<Option<String>>>, ParquetError> {
        let entry_level = self.max_def_level.saturating_sub(1).max(1);
        self.into_row_grouped_strings_at(num_rows, entry_level)
    }

    /// Group nested strings, retaining a slot whenever the repeated entry itself is defined.
    ///
    /// Returns [`ParquetError::Format`] unless the repetition levels encode exactly
    /// `num_rows` rows; the check runs before any row storage is allocated.
    pub fn into_row_grouped_strings_at(
        self,
        num_rows: usize,
        entry_level: u16,
    ) -> Result<Vec<Vec<Option<String>>>, ParquetError> {
        let TypedValues::ByteArray(raw) = self.values else {
            return Err(ParquetError::Format("expected BYTE_ARRAY column".into()));
        };
        if self.rep_levels.len() != self.def_levels.len() {
            return Err(ParquetError::Format(format!(
                "repeated column has {} repetition levels for {} definition levels",
                self.rep_levels.len(),
                self.def_levels.len()
            )));
        }
        // Validate the caller's row count against the rows the levels actually encode
        // before allocating, so an untrusted `num_rows` can neither over-allocate nor
        // silently pad or truncate.
        let observed = repeated_row_count(&self.rep_levels)?;
        if observed != num_rows {
            return Err(ParquetError::Format(format!(
                "repeated column encodes {observed} rows, expected {num_rows}"
            )));
        }
        let mut rows: Vec<Vec<Option<String>>> = Vec::with_capacity(observed);
        let mut vi = 0usize;
        for (i, (&d, &rep)) in self.def_levels.iter().zip(&self.rep_levels).enumerate() {
            if i == 0 || rep == 0 {
                rows.push(Vec::new());
            }
            if d == self.max_def_level {
                let b = raw.get(vi).ok_or_else(cursor_oob)?;
                let s = std::str::from_utf8(b)
                    .map_err(|e| ParquetError::Format(format!("invalid UTF-8 value: {e}")))?;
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

fn cursor_oob() -> ParquetError {
    ParquetError::Format("column value cursor overflow".into())
}

/// Decode all pages inside one column chunk's contiguous byte slice (dictionary page + data pages).
pub fn decode_column_chunk(
    leaf: &LeafColumn,
    col_meta: &ColumnMetaData,
    chunk_bytes: &[u8],
) -> Result<DecodedColumn, ParquetError> {
    decode_column_chunk_with_cap(leaf, col_meta, chunk_bytes, MAX_DECODED_COLUMN_BYTES)
}

pub(crate) fn decode_column_chunk_with_cap(
    leaf: &LeafColumn,
    col_meta: &ColumnMetaData,
    chunk_bytes: &[u8],
    max_column_bytes: usize,
) -> Result<DecodedColumn, ParquetError> {
    decode_column_chunk_admitted(
        leaf,
        col_meta,
        chunk_bytes,
        max_column_bytes,
        None,
        &Default::default(),
    )
}

pub(crate) fn decode_column_chunk_admitted(
    leaf: &LeafColumn,
    col_meta: &ColumnMetaData,
    chunk_bytes: &[u8],
    max_column_bytes: usize,
    lease: Option<&mut crate::work::WorkingMemoryLease>,
    probe: &crate::work::CancelProbe,
) -> Result<DecodedColumn, ParquetError> {
    let mut admission = lease.map(|lease| Admission {
        base: lease.bytes(),
        reserved: u64::try_from(col_meta.total_uncompressed_size)
            .unwrap_or(0)
            .saturating_mul(2),
        decoded: 0,
        lease,
    });
    let mut dict: Option<TypedValues> = None;
    let mut def_levels = Vec::new();
    let mut rep_levels = Vec::new();
    let mut values = TypedValues::new_empty(leaf.physical_type)?;
    let mut decoded_bytes = 0usize;
    let mut remaining_plain = u64::try_from(col_meta.total_uncompressed_size)
        .map_err(|_| ParquetError::Format("negative uncompressed column size".into()))?;

    let mut pos = 0usize;
    let total_target = usize::try_from(col_meta.num_values).map_err(|_| {
        ParquetError::Format(format!(
            "negative Parquet column chunk num_values: {}",
            col_meta.num_values
        ))
    })?;
    if total_target > MAX_COLUMN_CHUNK_VALUES {
        return Err(ParquetError::Format(format!(
            "Parquet column chunk num_values {total_target} exceeds cap {MAX_COLUMN_CHUNK_VALUES}"
        )));
    }

    let mut out = PageOut {
        def_levels: &mut def_levels,
        rep_levels: &mut rep_levels,
        values: &mut values,
        decoded_bytes: &mut decoded_bytes,
        max_column_bytes,
        admission: admission.as_mut(),
    };

    while pos < chunk_bytes.len()
        && (out.def_levels.len() < total_target
            || (total_target == 0 && col_meta.dictionary_page_offset.is_some() && dict.is_none()))
    {
        probe.check()?;
        let (hdr, hdr_len) = read_page_header(&chunk_bytes[pos..])?;
        pos += hdr_len;
        let payload_end = pos
            .checked_add(hdr.compressed_page_size)
            .filter(|&e| e <= chunk_bytes.len())
            .ok_or_else(|| ParquetError::Format("truncated Parquet page payload".into()))?;
        let compressed_slice = &chunk_bytes[pos..payload_end];
        pos = payload_end;

        remaining_plain = remaining_plain
            .checked_sub(hdr.uncompressed_page_size as u64)
            .ok_or_else(|| {
                ParquetError::Format("page sizes exceed declared uncompressed column size".into())
            })?;
        if hdr.uncompressed_page_size > MAX_UNCOMPRESSED_PAGE_BYTES {
            return Err(ParquetError::Format(format!(
                "Parquet page uncompressed size {} exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}",
                hdr.uncompressed_page_size
            )));
        }

        match hdr.kind {
            PageHeaderKind::Dictionary {
                num_values,
                encoding,
            } => {
                if dict.is_some() {
                    return Err(ParquetError::Format(
                        "multiple dictionary pages in one column chunk".into(),
                    ));
                }
                if num_values > MAX_PAGE_VALUES {
                    return Err(ParquetError::Format(format!(
                        "Parquet dictionary page num_values {num_values} exceeds cap {MAX_PAGE_VALUES}"
                    )));
                }
                let raw =
                    decompress_page(col_meta.codec, compressed_slice, hdr.uncompressed_page_size)?;
                match encoding {
                    Encoding::Plain | Encoding::PlainDictionary => {
                        let (parsed, _) = decode_plain_values(
                            leaf.physical_type,
                            leaf.type_length,
                            &raw,
                            num_values,
                        )?;
                        charge_decoded_bytes(
                            out.decoded_bytes,
                            parsed.payload_bytes(),
                            out.max_column_bytes,
                        )?;
                        dict = Some(parsed);
                    }
                    other => {
                        return Err(ParquetError::Unsupported(format!(
                            "dictionary encoding {other:?}"
                        )));
                    }
                }
            }
            PageHeaderKind::Data {
                def_encoding,
                rep_encoding,
                num_values,
                encoding,
            } => {
                validate_data_page_num_values(
                    "data page",
                    num_values,
                    total_target,
                    out.def_levels.len(),
                )?;
                let raw =
                    decompress_page(col_meta.codec, compressed_slice, hdr.uncompressed_page_size)?;
                let mut cur = raw.as_slice();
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
                validate_data_page_num_values(
                    "DataPageV2",
                    num_values,
                    total_target,
                    out.def_levels.len(),
                )?;
                let lvl_end = rep_levels_byte_len
                    .checked_add(def_levels_byte_len)
                    .filter(|&e| e <= compressed_slice.len())
                    .ok_or_else(|| ParquetError::Format("truncated DataPageV2 levels".into()))?;
                let rep_bytes = (leaf.max_rep_level > 0)
                    .then_some(LevelBytes::Rle(&compressed_slice[..rep_levels_byte_len]));
                let def_bytes = (leaf.max_def_level > 0).then_some(LevelBytes::Rle(
                    &compressed_slice[rep_levels_byte_len..lvl_end],
                ));
                let val_compressed = &compressed_slice[lvl_end..];

                let expected_vals = hdr
                    .uncompressed_page_size
                    .checked_sub(rep_levels_byte_len + def_levels_byte_len)
                    .ok_or_else(|| {
                        ParquetError::Format(
                            "DataPageV2 level lengths exceed uncompressed_page_size".into(),
                        )
                    })?;
                let val_raw = if is_compressed {
                    decompress_page(col_meta.codec, val_compressed, expected_vals)?
                } else {
                    if val_compressed.len() != expected_vals
                        || val_compressed.len() > MAX_UNCOMPRESSED_PAGE_BYTES
                    {
                        return Err(ParquetError::Format(format!(
                            "uncompressed DataPageV2 payload length {} does not match declared {} (cap {MAX_UNCOMPRESSED_PAGE_BYTES})",
                            val_compressed.len(),
                            expected_vals
                        )));
                    }
                    val_compressed.to_vec()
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
            PageHeaderKind::Other => {}
        }
    }

    if def_levels.len() < total_target {
        return Err(ParquetError::Format(format!(
            "truncated Parquet column chunk '{}': decoded {} values before EOF, expected {total_target}",
            leaf.path.join("."),
            def_levels.len()
        )));
    }

    Ok(DecodedColumn {
        max_def_level: leaf.max_def_level,
        max_rep_level: leaf.max_rep_level,
        def_levels,
        rep_levels,
        values,
    })
}

fn decompress_page(
    codec: CompressionCodec,
    src: &[u8],
    uncompressed_len: usize,
) -> Result<Vec<u8>, ParquetError> {
    match codec {
        CompressionCodec::Uncompressed => {
            if src.len() != uncompressed_len || src.len() > MAX_UNCOMPRESSED_PAGE_BYTES {
                return Err(ParquetError::Format(format!(
                    "uncompressed Parquet page length {} does not match declared {} (cap {MAX_UNCOMPRESSED_PAGE_BYTES})",
                    src.len(),
                    uncompressed_len
                )));
            }
            Ok(src.to_vec())
        }
        CompressionCodec::Snappy => {
            let decoded_len = snap::raw::decompress_len(src)
                .map_err(|e| ParquetError::Codec(format!("snappy header error: {e}")))?;
            if decoded_len != uncompressed_len {
                return Err(ParquetError::Format(
                    "Snappy payload length disagrees with page header".into(),
                ));
            }
            if decoded_len > MAX_UNCOMPRESSED_PAGE_BYTES {
                return Err(ParquetError::Codec(format!(
                    "snappy page length {decoded_len} exceeds cap"
                )));
            }
            snap::raw::Decoder::new()
                .decompress_vec(src)
                .map_err(|e| ParquetError::Codec(format!("snappy decompress error: {e}")))
        }
        CompressionCodec::Gzip => crate::codec::gzip_decompress(src, uncompressed_len),
        CompressionCodec::Zstd => crate::codec::zstd_decompress(src, uncompressed_len),
        CompressionCodec::Brotli => crate::codec::brotli_decompress(src, uncompressed_len),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_page_values(
    leaf: &LeafColumn,
    encoding: Encoding,
    src: &[u8],
    non_null: usize,
    dict: Option<&TypedValues>,
    out: &mut TypedValues,
    decoded_bytes: &mut usize,
    max_column_bytes: usize,
    admission: Option<&mut Admission<'_>>,
) -> Result<(), ParquetError> {
    if non_null == 0 && (src.is_empty() || encoding != Encoding::DeltaBinaryPacked) {
        return Ok(());
    }
    match encoding {
        Encoding::Plain => {
            let (vals, _) =
                decode_plain_values(leaf.physical_type, leaf.type_length, src, non_null)?;
            out.append(vals, decoded_bytes, max_column_bytes)
        }
        Encoding::RleDictionary | Encoding::PlainDictionary => {
            let dict_vals = dict.ok_or_else(|| {
                ParquetError::Format("dictionary-encoded page without dictionary page".into())
            })?;
            let bit_width = *src
                .first()
                .ok_or_else(|| ParquetError::Format("empty RLE dictionary page".into()))?;
            let indices = decode_rle_hybrid(&src[1..], bit_width, non_null)?;
            if let (Some(admission), TypedValues::ByteArray(entries)) = (admission, dict_vals) {
                let bytes = indices.iter().try_fold(0usize, |sum, &idx| {
                    let value = entries
                        .get(idx as usize)
                        .ok_or_else(|| dict_oob(idx, entries.len()))?;
                    Ok::<_, ParquetError>(sum.saturating_add(value.len()))
                })?;
                charge_expansion(Some(admission), bytes, src.len())?;
            }
            out.extend_from_dict(dict_vals, &indices, decoded_bytes, max_column_bytes)
        }
        Encoding::Rle => {
            if leaf.physical_type != PhysicalType::Boolean {
                return Err(ParquetError::Unsupported(format!(
                    "RLE encoding for non-boolean {:?}",
                    leaf.physical_type
                )));
            }
            let (raw_bools, _) = read_v1_levels(src, 1, non_null)?;
            charge_decoded_bytes(decoded_bytes, raw_bools.len(), max_column_bytes)?;
            let TypedValues::Boolean(dst) = out else {
                unreachable!();
            };
            dst.extend(raw_bools.into_iter().map(|v| v != 0));
            Ok(())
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
            other => Err(ParquetError::Unsupported(format!(
                "DELTA_BINARY_PACKED for {other:?}"
            ))),
        },
        Encoding::DeltaLengthByteArray => {
            let vals = decode_delta_length_byte_array(src, non_null)?;
            out.append(
                TypedValues::ByteArray(vals),
                decoded_bytes,
                max_column_bytes,
            )
        }
        Encoding::DeltaByteArray => {
            let vals = decode_delta_byte_array(src, non_null, admission)?;
            out.append(
                TypedValues::ByteArray(vals),
                decoded_bytes,
                max_column_bytes,
            )
        }
        other => Err(ParquetError::Unsupported(format!(
            "Parquet value encoding {other:?}"
        ))),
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
                    .ok_or_else(|| ParquetError::Format("truncated BIT_PACKED levels".into()))?;
                (Self::BitPacked(data), rest)
            }
            _ => {
                return Err(ParquetError::Unsupported(format!(
                    "V1 level encoding {encoding:?}"
                )));
            }
        };
        *cur = rest;
        Ok(Some(levels))
    }

    fn decode(
        self,
        max: u16,
        count: usize,
        capacity: Option<usize>,
    ) -> Result<(Vec<u16>, usize), ParquetError> {
        let width = bits_required(max);
        let data = match self {
            Self::Rle(data) => {
                return decode_rle_levels_u16(data, width, count, Some((max, capacity)));
            }
            Self::BitPacked(data) => data,
        };
        // Deprecated BIT_PACKED levels start at the most significant bit of each byte.
        let mut bit = 0;
        let mut present = 0;
        let mut levels = Vec::with_capacity(count);
        for _ in 0..count {
            let mut level = 0;
            for _ in 0..width {
                level = (level << 1) | u16::from((data[bit / 8] >> (7 - bit % 8)) & 1u8);
                bit += 1;
            }
            if level > max {
                return Err(ParquetError::Format(
                    "BIT_PACKED level exceeds schema maximum".into(),
                ));
            }
            present += usize::from(level == max);
            levels.push(level);
        }
        Ok((levels, present))
    }
}

struct DataPageSlices<'a> {
    rep_bytes: Option<LevelBytes<'a>>,
    def_bytes: Option<LevelBytes<'a>>,
    val_bytes: &'a [u8],
}

struct PageOut<'a> {
    admission: Option<&'a mut Admission<'a>>,
    def_levels: &'a mut Vec<u16>,
    rep_levels: &'a mut Vec<u16>,
    values: &'a mut TypedValues,
    decoded_bytes: &'a mut usize,
    max_column_bytes: usize,
}

fn slice_v1_level_bytes(src: &[u8]) -> Result<(&[u8], &[u8]), ParquetError> {
    let Some(len_bytes) = src.get(..4).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
        return Err(ParquetError::Format("truncated RLE level length".into()));
    };
    let byte_len = u32::from_le_bytes(len_bytes) as usize;
    let end = 4usize
        .checked_add(byte_len)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| ParquetError::Format("truncated RLE level payload".into()))?;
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
    if encoding != Encoding::Plain {
        return Ok(None);
    }
    let cap = match ptype {
        PhysicalType::Boolean => val_len.saturating_mul(8),
        PhysicalType::Int32 | PhysicalType::Float | PhysicalType::ByteArray => val_len / 4,
        PhysicalType::Int64 | PhysicalType::Double => val_len / 8,
        PhysicalType::FixedLenByteArray => {
            let flen = usize::try_from(type_length.unwrap_or(0))
                .map_err(|_| ParquetError::Format("negative type_length".into()))?;
            val_len.checked_div(flen).unwrap_or(0)
        }
        PhysicalType::Int96 => return Err(ParquetError::Unsupported("Parquet INT96".into())),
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
        return Err(ParquetError::Format(format!(
            "Parquet {label} num_values {num_values} exceeds remaining column chunk values {remaining}"
        )));
    }
    if num_values > MAX_PAGE_VALUES {
        return Err(ParquetError::Format(format!(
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
    out: &mut PageOut<'_>,
) -> Result<(), ParquetError> {
    let max_non_null = max_encodable_values(
        leaf.physical_type,
        leaf.type_length,
        encoding,
        slices.val_bytes.len(),
    )?;
    let (defs, non_null) = match slices.def_bytes {
        Some(levels) => levels.decode(leaf.max_def_level, num_values, max_non_null)?,
        None => (Vec::new(), num_values),
    };
    if let Some(cap) = max_non_null
        && non_null > cap
    {
        return Err(ParquetError::Format(format!(
            "Parquet page declares {non_null} non-null values, exceeding payload capacity {cap}"
        )));
    }
    let reps = slices
        .rep_bytes
        .map(|levels| levels.decode(leaf.max_rep_level, num_values, None))
        .transpose()?;
    decode_page_values(
        leaf,
        encoding,
        slices.val_bytes,
        non_null,
        dict,
        out.values,
        out.decoded_bytes,
        out.max_column_bytes,
        out.admission.as_deref_mut(),
    )?;
    if leaf.max_def_level == 0 {
        out.def_levels.extend(std::iter::repeat_n(0, num_values));
    } else {
        out.def_levels.extend(defs);
    }
    if let Some((levels, _)) = reps {
        out.rep_levels.extend(levels);
    }
    Ok(())
}

fn read_v1_levels(
    src: &[u8],
    bit_width: u8,
    num_values: usize,
) -> Result<(Vec<u16>, &[u8]), ParquetError> {
    let (lvl_bytes, rest) = slice_v1_level_bytes(src)?;
    let (levels, _) = decode_rle_levels_u16(lvl_bytes, bit_width, num_values, None)?;
    Ok((levels, rest))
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
                .ok_or_else(|| ParquetError::Format("truncated bit-packed RLE run".into()))?;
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
                return Err(ParquetError::Format("truncated RLE repeat value".into()));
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

/// Decode RLE/Bit-Packed hybrid levels directly into `Vec<u16>`, optionally tracking and bounding
/// how many elements equal `max_def_level` before expanding repeat runs.
fn decode_rle_levels_u16(
    src: &[u8],
    bit_width: u8,
    num_values: usize,
    non_null_check: Option<(u16, Option<usize>)>,
) -> Result<(Vec<u16>, usize), ParquetError> {
    if num_values > MAX_PAGE_VALUES {
        return Err(ParquetError::Format(format!(
            "RLE level count {num_values} exceeds cap {MAX_PAGE_VALUES}"
        )));
    }
    if bit_width == 0 {
        let non_null = match non_null_check {
            Some((0, max_nn)) => {
                if let Some(cap) = max_nn
                    && num_values > cap
                {
                    return Err(ParquetError::Format(format!(
                        "Parquet page declares {num_values} non-null values, exceeding payload capacity {cap}"
                    )));
                }
                num_values
            }
            _ => 0,
        };
        return Ok((vec![0u16; num_values], non_null));
    }
    if bit_width > 16 {
        return Err(ParquetError::Format(format!(
            "invalid RLE level bit_width {bit_width}"
        )));
    }
    let mut out = Vec::with_capacity(num_values.min(65536));
    let mut non_null = 0usize;
    decode_rle_runs(src, bit_width, num_values, |v, take| {
        if let Some((max_level, max_nn)) = non_null_check {
            if v > u32::from(max_level) {
                return Err(ParquetError::Format(format!(
                    "RLE level {v} exceeds schema maximum {max_level}"
                )));
            }
            if v as u16 == max_level {
                non_null += take;
                if let Some(cap) = max_nn
                    && non_null > cap
                {
                    return Err(ParquetError::Format(format!(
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
    Ok((out, non_null))
}

/// Parquet RLE/Bit-Packed hybrid decoder.
pub fn decode_rle_hybrid(
    src: &[u8],
    bit_width: u8,
    num_values: usize,
) -> Result<Vec<u32>, ParquetError> {
    if num_values > MAX_PAGE_VALUES {
        return Err(ParquetError::Format(format!(
            "RLE value count {num_values} exceeds cap {MAX_PAGE_VALUES}"
        )));
    }
    if bit_width == 0 {
        return Ok(vec![0u32; num_values]);
    }
    if bit_width > 32 {
        return Err(ParquetError::Format(format!(
            "invalid RLE bit_width {bit_width}"
        )));
    }
    let mut out = Vec::with_capacity(num_values.min(65536));
    decode_rle_runs(src, bit_width, num_values, |v, take| {
        if take == 1 {
            out.push(v);
        } else {
            out.extend(std::iter::repeat_n(v, take));
        }
        Ok(())
    })?;
    Ok(out)
}

fn read_uleb128_u32(src: &mut &[u8]) -> Result<u32, ParquetError> {
    let mut pos = 0usize;
    let out = crate::varint::decode_varint_u32(src, &mut pos).map_err(|e| match e {
        crate::varint::VarintError::UnexpectedEof => {
            ParquetError::Format("unexpected EOF reading RLE varint".into())
        }
        crate::varint::VarintError::Overflow => {
            ParquetError::Format("RLE varint overflows u32".into())
        }
    })?;
    *src = &src[pos..];
    Ok(out)
}

#[inline]
fn decode_plain_fixed<'a, T, const N: usize>(
    src: &'a [u8],
    count: usize,
    label: &str,
    from_le: impl Fn([u8; N]) -> T,
) -> Result<(Vec<T>, &'a [u8]), ParquetError> {
    let need = count
        .checked_mul(N)
        .ok_or_else(|| ParquetError::Format(format!("PLAIN {label} count overflow")))?;
    if src.len() < need {
        return Err(ParquetError::Format(format!("truncated PLAIN {label}")));
    }
    let out = src[..need]
        .as_chunks::<N>()
        .0
        .iter()
        .map(|&c| from_le(c))
        .collect();
    Ok((out, &src[need..]))
}

fn decode_plain_values(
    ptype: PhysicalType,
    type_length: Option<i32>,
    mut src: &[u8],
    count: usize,
) -> Result<(TypedValues, &[u8]), ParquetError> {
    match ptype {
        PhysicalType::Boolean => {
            let need = count.div_ceil(8);
            if src.len() < need {
                return Err(ParquetError::Format("truncated PLAIN booleans".into()));
            }
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                out.push(((src[i / 8] >> (i % 8)) & 1) != 0);
            }
            Ok((TypedValues::Boolean(out), &src[need..]))
        }
        PhysicalType::Int32 => {
            let (out, rest) = decode_plain_fixed(src, count, "INT32", i32::from_le_bytes)?;
            Ok((TypedValues::Int32(out), rest))
        }
        PhysicalType::Int64 => {
            let (out, rest) = decode_plain_fixed(src, count, "INT64", i64::from_le_bytes)?;
            Ok((TypedValues::Int64(out), rest))
        }
        PhysicalType::Float => {
            let (out, rest) = decode_plain_fixed(src, count, "FLOAT", f32::from_le_bytes)?;
            Ok((TypedValues::Float(out), rest))
        }
        PhysicalType::Double => {
            let (out, rest) = decode_plain_fixed(src, count, "DOUBLE", f64::from_le_bytes)?;
            Ok((TypedValues::Double(out), rest))
        }
        PhysicalType::ByteArray => {
            // Every PLAIN BYTE_ARRAY entry carries a 4-byte length prefix.
            let min_need = count
                .checked_mul(4)
                .ok_or_else(|| ParquetError::Format("PLAIN BYTE_ARRAY count overflow".into()))?;
            if src.len() < min_need {
                return Err(ParquetError::Format(
                    "truncated PLAIN BYTE_ARRAY len".into(),
                ));
            }
            let mut out = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                let Some(len_bytes) = src.get(..4).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
                    return Err(ParquetError::Format(
                        "truncated PLAIN BYTE_ARRAY len".into(),
                    ));
                };
                let len = u32::from_le_bytes(len_bytes) as usize;
                src = &src[4..];
                if src.len() < len {
                    return Err(ParquetError::Format(
                        "truncated PLAIN BYTE_ARRAY body".into(),
                    ));
                }
                out.push(src[..len].to_vec());
                src = &src[len..];
            }
            Ok((TypedValues::ByteArray(out), src))
        }
        PhysicalType::FixedLenByteArray => {
            let flen = usize::try_from(type_length.unwrap_or(0))
                .map_err(|_| ParquetError::Format("negative type_length".into()))?;
            if flen == 0 {
                if count == 0 {
                    return Ok((TypedValues::ByteArray(Vec::new()), src));
                }
                return Err(ParquetError::Format(
                    "FIXED_LEN_BYTE_ARRAY requires positive type_length".into(),
                ));
            }
            let need = count.checked_mul(flen).ok_or_else(|| {
                ParquetError::Format("FIXED_LEN_BYTE_ARRAY count overflow".into())
            })?;
            if src.len() < need {
                return Err(ParquetError::Format(
                    "truncated FIXED_LEN_BYTE_ARRAY".into(),
                ));
            }
            let mut out = Vec::with_capacity(count.min(4096));
            for i in 0..count {
                out.push(src[i * flen..(i + 1) * flen].to_vec());
            }
            Ok((TypedValues::ByteArray(out), &src[need..]))
        }
        PhysicalType::Int96 => Err(ParquetError::Unsupported("Parquet INT96".into())),
    }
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
    {
        return Err(ParquetError::Format(
            "invalid DELTA_BINARY_PACKED block".into(),
        ));
    }
    if total_count != expected_count {
        return Err(ParquetError::Format(format!(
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
                return Err(ParquetError::Format(format!(
                    "invalid DELTA_BINARY_PACKED bit width {bw}"
                )));
            }
            let total_bits = vals_per_mini.checked_mul(bw as usize).ok_or_else(|| {
                ParquetError::Format("DELTA_BINARY_PACKED bit count overflow".into())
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

fn decode_delta_length_byte_array(src: &[u8], count: usize) -> Result<Vec<Vec<u8>>, ParquetError> {
    let (lens, used) = decode_delta_binary_packed(src, count)?;
    let mut data = &src[used..];
    let mut out = Vec::with_capacity(count.min(4096));
    for l in lens {
        let u = usize::try_from(l)
            .map_err(|_| ParquetError::Format("negative DELTA_LENGTH_BYTE_ARRAY len".into()))?;
        if data.len() < u {
            return Err(ParquetError::Format(
                "truncated DELTA_LENGTH_BYTE_ARRAY payload".into(),
            ));
        }
        out.push(data[..u].to_vec());
        data = &data[u..];
    }
    Ok(out)
}

fn decode_delta_byte_array(
    src: &[u8],
    count: usize,
    admission: Option<&mut Admission<'_>>,
) -> Result<Vec<Vec<u8>>, ParquetError> {
    let (prefixes, used_p) = decode_delta_binary_packed(src, count)?;
    let suffixes = decode_delta_length_byte_array(&src[used_p..], count)?;
    if let Some(admission) = admission {
        let bytes = prefixes
            .iter()
            .zip(&suffixes)
            .try_fold(0usize, |sum, (&prefix, suffix)| {
                let prefix = usize::try_from(prefix)
                    .map_err(|_| ParquetError::Format("negative DELTA_BYTE_ARRAY prefix".into()))?;
                Ok::<_, ParquetError>(sum.saturating_add(prefix).saturating_add(suffix.len()))
            })?;
        charge_expansion(Some(admission), bytes, src.len())?;
    }
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(suffixes.len());
    let mut total_bytes = 0usize;
    for (p, suf) in prefixes.into_iter().zip(suffixes) {
        let plen = usize::try_from(p)
            .map_err(|_| ParquetError::Format("negative DELTA_BYTE_ARRAY prefix".into()))?;
        let prefix_len = if plen > 0 {
            let prev = out
                .last()
                .ok_or_else(|| ParquetError::Format("DELTA_BYTE_ARRAY missing prev".into()))?;
            if plen > prev.len() {
                return Err(ParquetError::Format(
                    "DELTA_BYTE_ARRAY prefix overflow".into(),
                ));
            }
            plen
        } else {
            0
        };
        let entry_len = prefix_len
            .checked_add(suf.len())
            .ok_or_else(|| ParquetError::Format("DELTA_BYTE_ARRAY length overflow".into()))?;
        total_bytes = total_bytes
            .checked_add(entry_len)
            .filter(|&n| n <= MAX_UNCOMPRESSED_PAGE_BYTES)
            .ok_or_else(|| {
                ParquetError::Format(format!(
                    "DELTA_BYTE_ARRAY decoded size exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}"
                ))
            })?;
        let mut cur = Vec::with_capacity(entry_len);
        if prefix_len > 0
            && let Some(prev) = out.last()
        {
            cur.extend_from_slice(&prev[..prefix_len]);
        }
        cur.extend_from_slice(&suf);
        out.push(cur);
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
