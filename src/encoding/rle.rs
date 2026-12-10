//! RLE / bit-packed hybrid decoding, shared by definition and repetition levels, dictionary
//! indices and `RLE` booleans.
//!
//! Decoding is run-based: a repeat run reaches the consumer as one [`Run::Repeat`], so callers
//! can fill it in bulk, and bit-packed runs are unpacked a group of eight values at a time
//! into small [`Run::Literal`] batches.

use super::MAX_PAGE_VALUES;
use crate::ParquetError;

/// Values unpacked per [`Run::Literal`] batch; a multiple of the 8-value group size.
const BATCH: usize = 256;

/// One run of decoded values.
pub(super) enum Run<'a> {
    /// `count` copies of `value`.
    Repeat { value: u32, count: usize },
    /// Consecutive values from a bit-packed run.
    Literal(&'a [u32]),
}

/// A validated RLE/bit-packed hybrid stream of `len` values of `bit_width` bits.
///
/// It is `Copy`, so a consumer can walk the same stream twice (e.g. measure, then copy).
#[derive(Clone, Copy, Debug)]
pub(super) struct RleRuns<'a> {
    src: &'a [u8],
    bit_width: u8,
    len: usize,
}

impl<'a> RleRuns<'a> {
    /// Checks the value count against [`MAX_PAGE_VALUES`] and the bit width against 32.
    pub(super) fn new(src: &'a [u8], bit_width: u8, len: usize) -> Result<Self, ParquetError> {
        if len > MAX_PAGE_VALUES {
            return Err(ParquetError::LimitExceeded(format!(
                "RLE value count {len} exceeds cap {MAX_PAGE_VALUES}"
            )));
        }
        if bit_width > 32 {
            return Err(ParquetError::encoding(format!(
                "invalid RLE bit_width {bit_width}"
            )));
        }
        Ok(Self {
            src,
            bit_width,
            len,
        })
    }

    /// Number of values the stream decodes to.
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Feeds exactly `len` values to `on_run` in order, as non-empty runs.
    ///
    /// A zero bit width encodes only zeros and reads nothing from the source. Runs that extend
    /// past `len` are truncated; runs whose bytes extend past the source are an error.
    pub(super) fn for_each(
        self,
        mut on_run: impl FnMut(Run<'_>) -> Result<(), ParquetError>,
    ) -> Result<(), ParquetError> {
        if self.bit_width == 0 {
            return match self.len {
                0 => Ok(()),
                count => on_run(Run::Repeat { value: 0, count }),
            };
        }
        let bw = usize::from(self.bit_width);
        let mut src = self.src;
        let mut remaining = self.len;
        let mut batch = [0u32; BATCH];
        while remaining > 0 {
            let header = read_uleb128_u32(&mut src)?;
            let run_len = (header >> 1) as usize;
            if header & 1 == 0 {
                let (bytes, rest) = src
                    .split_at_checked(bw.div_ceil(8))
                    .ok_or_else(|| ParquetError::encoding("truncated RLE repeat value".into()))?;
                src = rest;
                let value = bytes
                    .iter()
                    .rev()
                    .fold(0u32, |v, &b| (v << 8) | u32::from(b));
                let count = run_len.min(remaining);
                remaining -= count;
                if count > 0 {
                    on_run(Run::Repeat { value, count })?;
                }
            } else {
                // `run_len` groups of 8 values; each group spans exactly `bw` bytes.
                let (packed, rest) = run_len
                    .checked_mul(bw)
                    .and_then(|n| src.split_at_checked(n))
                    .ok_or_else(|| ParquetError::encoding("truncated bit-packed RLE run".into()))?;
                src = rest;
                let mut take = run_len.saturating_mul(8).min(remaining);
                remaining -= take;
                for chunk in packed.chunks(BATCH / 8 * bw) {
                    if take == 0 {
                        break;
                    }
                    let n = (chunk.len() / bw * 8).min(take);
                    unpack(chunk, bw, &mut batch);
                    on_run(Run::Literal(&batch[..n]))?;
                    take -= n;
                }
            }
        }
        Ok(())
    }
}

/// Decodes `runs` as levels in `0..=max`, appending them to `out`, and returns how many equal
/// `max`. That count is checked against `max_count` before any repeat run is expanded.
pub(super) fn decode_levels_into(
    runs: RleRuns<'_>,
    max: u16,
    max_count: Option<usize>,
    out: &mut Vec<u16>,
) -> Result<usize, ParquetError> {
    let mut at_max = 0usize;
    let mut add_at_max = |n: usize| {
        at_max += n;
        match max_count {
            Some(cap) if at_max > cap => Err(ParquetError::encoding(format!(
                "Parquet page non-null count {at_max} exceeds payload capacity {cap}"
            ))),
            _ => Ok(()),
        }
    };
    let check = |level: u32| {
        if level > u32::from(max) {
            return Err(ParquetError::encoding(format!(
                "RLE level {level} exceeds schema maximum {max}"
            )));
        }
        Ok(level as u16)
    };
    runs.for_each(|run| {
        match run {
            Run::Repeat { value, count } => {
                let level = check(value)?;
                if level == max {
                    add_at_max(count)?;
                }
                out.extend(std::iter::repeat_n(level, count));
            }
            Run::Literal(values) => {
                // Validate and count the whole batch in one branch-free pass.
                let (highest, n) = values.iter().fold((0, 0), |(hi, n), &v| {
                    (u32::max(hi, v), n + usize::from(v == u32::from(max)))
                });
                check(highest)?;
                add_at_max(n)?;
                out.extend(values.iter().map(|&v| v as u16));
            }
        }
        Ok(())
    })?;
    Ok(at_max)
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

/// Unpacks whole 8-value groups of `bit_width`-bit values (`1..=32`) from `packed` into `out`.
/// `packed` holds at most `BATCH / 8` groups.
fn unpack(packed: &[u8], bit_width: usize, out: &mut [u32; BATCH]) {
    macro_rules! dispatch {
        ($($w:literal)*) => {
            match bit_width {
                $($w => unpack_groups::<$w>(packed, out),)*
                _ => unreachable!("RLE bit width {bit_width} outside 1..=32"),
            }
        };
    }
    dispatch!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32);
}

/// Little-endian bit unpacking specialized per width so the shifts and masks are constants.
#[inline(always)]
fn unpack_groups<const W: usize>(packed: &[u8], out: &mut [u32]) {
    let mask = (1u64 << W) - 1;
    for (group, values) in packed.chunks_exact(W).zip(out.chunks_exact_mut(8)) {
        // Value `j` lies in the 8-byte window at byte `j * W / 8`; zero padding keeps every
        // window in bounds (the last one ends by byte 7 * 32 / 8 + 8 = 36).
        let mut padded = [0u8; 40];
        padded[..W].copy_from_slice(group);
        for (j, value) in values.iter_mut().enumerate() {
            let bit = j * W;
            let word = u64::from_le_bytes(std::array::from_fn(|k| padded[bit / 8 + k]));
            *value = ((word >> (bit % 8)) & mask) as u32;
        }
    }
}

#[cfg(test)]
pub(super) mod tests;
