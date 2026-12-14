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

    /// Bit width of each value; bit-packed values are always below `1 << bit_width`.
    pub(super) fn bit_width(&self) -> u8 {
        self.bit_width
    }

    /// Feeds exactly `len` values to `on_run` in order.
    ///
    /// A zero bit width encodes only zeros and reads nothing from the source. Empty runs, repeat
    /// runs that extend past `len`, and runs whose bytes extend past the source are errors.
    /// Bit-packed runs may pad past `len` (e.g., DuckDB flushes 32-group / 256-value batches);
    /// excess values are ignored once `len` values are emitted. The final bit-packed run may
    /// also stop short of its declared groups once the bytes holding the last wanted value are
    /// present (polars 0.19). Reported runs are never empty.
    pub(super) fn for_each(
        self,
        on_run: impl FnMut(Run<'_>) -> Result<(), ParquetError>,
    ) -> Result<(), ParquetError> {
        self.try_for_each(on_run)
    }

    /// [`Self::for_each`] with a caller-chosen error type, so a consumer can stop early.
    pub(super) fn try_for_each<E: From<ParquetError>>(
        self,
        mut on_run: impl FnMut(Run<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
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
                if bw < 32 && value >= (1u32 << bw) {
                    return Err(ParquetError::encoding(format!(
                        "RLE repeated value {value} exceeds bit_width {bw}"
                    ))
                    .into());
                }
                if run_len == 0 || run_len > remaining {
                    return Err(ParquetError::encoding(format!(
                        "RLE repeat run of {run_len} values with {remaining} remaining"
                    ))
                    .into());
                }
                remaining -= run_len;
                on_run(Run::Repeat {
                    value,
                    count: run_len,
                })?;
            } else {
                // `run_len` groups of 8 values; each group spans exactly `bw` bytes.
                // Real writers (e.g. DuckDB) legitimately pad final bit-packed runs to
                // 32-group (256-value) SIMD batches, so only reject empty runs here.
                if run_len == 0 {
                    return Err(ParquetError::encoding(
                        "empty bit-packed RLE run (0 groups)".into(),
                    )
                    .into());
                }
                let body = src;
                let mut take = run_len.saturating_mul(8).min(remaining);
                src = match run_len.checked_mul(bw).and_then(|n| src.get(n..)) {
                    Some(rest) => rest,
                    // Some writers (e.g. polars 0.19 / parquet2) end the stream's final
                    // bit-packed run after the last value's byte instead of padding it to whole
                    // groups. Accept that only when this run finishes the stream and every bit
                    // of the `take` wanted values is present; the run then consumes the rest.
                    None if take == remaining
                        && take
                            .checked_mul(bw)
                            .is_some_and(|bits| bits.div_ceil(8) <= src.len()) =>
                    {
                        &[]
                    }
                    None => {
                        return Err(
                            ParquetError::encoding("truncated bit-packed RLE run".into()).into(),
                        );
                    }
                };
                remaining -= take;
                // Only the groups holding the `take` wanted values are unpacked. `body` runs on
                // past this run, so most groups can be loaded as whole words straight from it;
                // a short final group is zero-padded, and its padding values are never emitted.
                let mut offset = 0;
                while take > 0 {
                    let n = take.min(BATCH);
                    let groups = n.div_ceil(8);
                    unpack(
                        body.get(offset..).unwrap_or_default(),
                        groups,
                        bw,
                        &mut batch,
                    );
                    on_run(Run::Literal(&batch[..n]))?;
                    offset += groups * bw;
                    take -= n;
                }
            }
        }
        Ok(())
    }

    /// Whether the stream is exactly `0, 1, ..., len - 1`. Stops at the first value out of
    /// place, so a non-identity stream usually costs only its first run.
    pub(super) fn is_identity(self) -> Result<bool, ParquetError> {
        enum Stop {
            Mismatch,
            Corrupt(ParquetError),
        }
        impl From<ParquetError> for Stop {
            fn from(e: ParquetError) -> Self {
                Self::Corrupt(e)
            }
        }
        let mut next = 0usize;
        let walk = self.try_for_each(|run| {
            let in_place = match run {
                Run::Repeat { count: 0, .. } => true,
                Run::Repeat { value, count } => count == 1 && value as usize == next,
                Run::Literal(batch) => batch
                    .iter()
                    .zip(next..)
                    .all(|(&v, want)| v as usize == want),
            };
            if !in_place {
                return Err(Stop::Mismatch);
            }
            next += match run {
                Run::Repeat { count, .. } => count,
                Run::Literal(batch) => batch.len(),
            };
            Ok(())
        });
        match walk {
            Ok(()) => Ok(true),
            Err(Stop::Mismatch) => Ok(false),
            Err(Stop::Corrupt(e)) => Err(e),
        }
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
    // The count comes from the page header, so only a bounded amount is reserved eagerly.
    out.reserve(runs.len().min(super::EAGER_RESERVE_VALUES));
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

/// Unpacks `groups` 8-value groups of `bit_width`-bit values (`1..=32`) from the start of
/// `packed` into `out`; `groups` is at most `BATCH / 8`. Bytes after the `groups * bit_width`
/// packed bytes are ignored, and missing ones read as zero (a final run cut short after its
/// last wanted value), so callers must only use values whose bits lie inside `packed`.
fn unpack(packed: &[u8], groups: usize, bit_width: usize, out: &mut [u32; BATCH]) {
    macro_rules! dispatch {
        ($($w:literal)*) => {
            match bit_width {
                $($w => unpack_groups::<$w>(packed, groups, out),)*
                _ => unreachable!("RLE bit width {bit_width} outside 1..=32"),
            }
        };
    }
    dispatch!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32);
}

/// Bytes read to unpack one group of `W`-bit values: a single `u64` (`W <= 8`) or `u128`
/// (`W <= 16`) word, or for wider values one `u64` per value, the last starting at byte
/// `7 * W / 8`.
const fn window<const W: usize>() -> usize {
    match W {
        0..=8 => 8,
        9..=16 => 16,
        _ => 7 * W / 8 + 8,
    }
}

/// Little-endian bit unpacking specialized per width so the shifts and masks are constants.
#[inline(always)]
fn unpack_groups<const W: usize>(packed: &[u8], groups: usize, out: &mut [u32]) {
    let need = window::<W>();
    // Groups whose whole load window lies inside `packed` are read in place; the last few
    // (at most `need / W + 1`) are copied into a zero-padded window first.
    let direct = match packed.len().checked_sub(need) {
        Some(slack) => (slack / W + 1).min(groups),
        None => 0,
    };
    let mut values = out.as_chunks_mut::<8>().0.iter_mut();
    for (g, dst) in values.by_ref().take(direct).enumerate() {
        unpack_group::<W>(&packed[g * W..][..need], dst);
    }
    for (g, dst) in (direct..groups).zip(values) {
        let mut padded = [0u8; 40];
        let group = packed.get(g * W..).unwrap_or_default();
        let have = group.len().min(W);
        padded[..have].copy_from_slice(&group[..have]);
        unpack_group::<W>(&padded[..need], dst);
    }
}

/// The first `N` bytes of `bytes`; always `Some` for the in-bounds windows used here.
#[inline(always)]
fn load<const N: usize>(bytes: &[u8]) -> Option<[u8; N]> {
    bytes.first_chunk::<N>().copied()
}

/// Unpacks the 8 values of one group from `window` (`window::<W>()` bytes, group first).
#[inline(always)]
fn unpack_group<const W: usize>(window: &[u8], dst: &mut [u32]) {
    let mask = (1u64 << W) - 1;
    if W <= 8 {
        let word = load::<8>(window).map_or(0, u64::from_le_bytes);
        for (j, v) in dst.iter_mut().enumerate() {
            *v = ((word >> (j * W)) & mask) as u32;
        }
    } else if W <= 16 {
        let word = load::<16>(window).map_or(0, u128::from_le_bytes);
        for (j, v) in dst.iter_mut().enumerate() {
            *v = ((word >> (j * W)) as u64 & mask) as u32;
        }
    } else {
        for (j, v) in dst.iter_mut().enumerate() {
            let bit = j * W;
            let word = load::<8>(&window[bit / 8..]).map_or(0, u64::from_le_bytes);
            *v = ((word >> (bit % 8)) & mask) as u32;
        }
    }
}

#[cfg(test)]
pub(super) mod tests;
