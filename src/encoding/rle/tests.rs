use super::*;
use crate::ErrorKind;

fn uleb128(mut v: u32, out: &mut Vec<u8>) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// Reference LSB-first bit packer, one bit at a time.
fn pack(values: &[u32], width: usize) -> Vec<u8> {
    let mut out = vec![0u8; (values.len() * width).div_ceil(8)];
    for (i, &v) in values.iter().enumerate() {
        for b in 0..width {
            if (v >> b) & 1 == 1 {
                let bit = i * width + b;
                out[bit / 8] |= 1 << (bit % 8);
            }
        }
    }
    out
}

/// A bit-packed run holding `values`, zero-padded to whole groups of 8.
pub(crate) fn packed_run(values: &[u32], width: usize, out: &mut Vec<u8>) {
    let groups = values.len().div_ceil(8);
    let mut padded = values.to_vec();
    padded.resize(groups * 8, 0);
    uleb128(((groups as u32) << 1) | 1, out);
    out.extend(pack(&padded, width));
}

/// A repeat run of `count` copies of `value`.
pub(crate) fn repeat_run(value: u32, count: u32, width: usize, out: &mut Vec<u8>) {
    uleb128(count << 1, out);
    out.extend(&value.to_le_bytes()[..width.div_ceil(8)]);
}

/// Decodes through `for_each`, also checking that literal batches are never empty.
fn collect(src: &[u8], width: u8, len: usize) -> Result<Vec<u32>, ParquetError> {
    let mut out = Vec::new();
    RleRuns::new(src, width, len)?.for_each(|run| {
        match run {
            Run::Repeat { value, count } => {
                out.extend(std::iter::repeat_n(value, count));
            }
            Run::Literal(batch) => {
                assert!(!batch.is_empty() && batch.len() <= BATCH);
                out.extend_from_slice(batch);
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// Deterministic xorshift values masked to `width` bits.
fn values(n: usize, width: usize, seed: u64) -> Vec<u32> {
    let mut state = seed | 1;
    let mask = if width == 32 {
        u32::MAX
    } else {
        (1 << width) - 1
    };
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32 & mask
        })
        .collect()
}

#[test]
fn bit_packed_runs_round_trip_every_width() {
    // Lengths cover a partial group, a whole group, a partial batch, exactly one batch and
    // several batches with a ragged tail.
    for width in 1..=32 {
        for n in [1, 7, 8, 9, 100, BATCH, BATCH + 1, 3 * BATCH + 5] {
            let expected = values(n, width, (width * 1000 + n) as u64);
            let mut src = Vec::new();
            packed_run(&expected, width, &mut src);
            assert_eq!(
                collect(&src, width as u8, n).unwrap(),
                expected,
                "width {width}, n {n}"
            );
        }
    }
}

#[test]
fn extreme_values_unpack_at_every_width() {
    for width in 1..=32 {
        let max = if width == 32 {
            u32::MAX
        } else {
            (1 << width) - 1
        };
        let expected: Vec<u32> = (0..24).map(|i| if i % 3 == 0 { 0 } else { max }).collect();
        let mut src = Vec::new();
        packed_run(&expected, width, &mut src);
        assert_eq!(collect(&src, width as u8, 24).unwrap(), expected, "{width}");
    }
}

#[test]
fn repeat_runs_use_little_endian_value_bytes() {
    for (width, value) in [(1, 1), (8, 0xab), (9, 0x1ff), (16, 0xbeef), (24, 0xabcdef)] {
        let mut src = Vec::new();
        repeat_run(value, 5, width, &mut src);
        let mut seen = Vec::new();
        RleRuns::new(&src, width as u8, 5)
            .unwrap()
            .for_each(|run| {
                let Run::Repeat { value, count } = run else {
                    panic!("expected one repeat run");
                };
                seen.push((value, count));
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, [(value, 5)], "width {width}");
    }
}

#[test]
fn mixed_runs_decode_exactly_len() {
    let mut src = Vec::new();
    repeat_run(3, 4, 3, &mut src);
    packed_run(
        &[1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 0, 0, 0, 0, 0, 0],
        3,
        &mut src,
    );
    repeat_run(5, 100, 3, &mut src);
    let all: Vec<u32> = [3; 4]
        .into_iter()
        .chain([1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 0, 0, 0, 0, 0, 0])
        .chain([5; 100])
        .collect();
    assert_eq!(collect(&src, 3, all.len()).unwrap(), all);
}

#[test]
fn oversized_and_empty_runs_are_rejected() {
    let corrupt = |src: &[u8], width: u8, len: usize| {
        let err = collect(src, width, len).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Corrupt, "{src:?}: {err}");
    };
    // A repeat run declaring 100 values when only 3 remain.
    let mut src = Vec::new();
    repeat_run(1, 100, 1, &mut src);
    corrupt(&src, 1, 3);
    // A repeat run overrunning a later boundary.
    let mut src = Vec::new();
    repeat_run(1, 2, 1, &mut src);
    repeat_run(0, 5, 1, &mut src);
    corrupt(&src, 1, 4);
    // Zero-length repeat and bit-packed runs.
    let mut src = Vec::new();
    repeat_run(0, 0, 1, &mut src);
    repeat_run(0, 2, 1, &mut src);
    corrupt(&src, 1, 2);
    corrupt(&[0x01, 0x02, 0x01], 1, 1);
    // Padded bit-packed batches (e.g. DuckDB's 32-group / 256-value flushes) are accepted
    // and truncated to the requested `len` as long as all declared bytes are present.
    let mut src = Vec::new();
    packed_run(&[1; 16], 1, &mut src);
    assert_eq!(collect(&src, 1, 8).unwrap(), vec![1; 8]);
    assert_eq!(collect(&src, 1, 1).unwrap(), vec![1; 1]);
}

#[test]
fn final_bit_packed_group_may_pad_up_to_seven_values() {
    for width in [1usize, 3, 8, 13, 32] {
        let vals = values(16, width, 5);
        let mut src = Vec::new();
        repeat_run(0, 3, width, &mut src);
        packed_run(&vals, width, &mut src);
        for pad in 0..=7 {
            let len = 3 + 16 - pad;
            let got = collect(&src, width as u8, len).unwrap();
            assert_eq!(&got[3..], &vals[..16 - pad], "width {width}, pad {pad}");
        }
        assert_eq!(&collect(&src, width as u8, 3 + 8).unwrap()[3..], &vals[..8]);
    }
}

#[test]
fn zero_width_is_all_zeros_without_reading() {
    assert_eq!(collect(&[], 0, 5).unwrap(), [0; 5]);
    assert_eq!(collect(&[0xff], 0, 0).unwrap(), Vec::<u32>::new());
}

#[test]
fn malformed_streams_are_rejected() {
    let corrupt = |src: &[u8], width: u8, len: usize| {
        let err = collect(src, width, len).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Corrupt, "{src:?}: {err}");
    };
    corrupt(&[], 1, 1); // missing run header
    corrupt(&[0x80], 1, 1); // unterminated varint
    corrupt(&[0x04], 9, 2); // repeat value needs two bytes
    corrupt(&[0x04, 0x01], 9, 2);
    corrupt(&[0x03, 0xff], 2, 8); // one group of 2-bit values needs 2 bytes
    corrupt(&[0x02, 0x01], 1, 2); // runs end before `len` values
    // A huge group count must not overflow the byte-length computation.
    let mut src = Vec::new();
    uleb128(u32::MAX, &mut src);
    corrupt(&src, 32, 8);

    let err = RleRuns::new(&[], 33, 1).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Corrupt);
    let err = RleRuns::new(&[], 1, MAX_PAGE_VALUES + 1).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
}

#[test]
fn levels_append_and_count_the_maximum() {
    let mut src = Vec::new();
    repeat_run(2, 3, 2, &mut src);
    packed_run(&[0, 1, 2, 2, 1, 0, 2, 2], 2, &mut src);
    let mut out = vec![9];
    let runs = RleRuns::new(&src, 2, 11).unwrap();
    let at_max = decode_levels_into(runs, 2, Some(7), &mut out).unwrap();
    assert_eq!(out, [9, 2, 2, 2, 0, 1, 2, 2, 1, 0, 2, 2]);
    assert_eq!(at_max, 7);
}

#[test]
fn levels_above_the_maximum_are_rejected() {
    for literal in [false, true] {
        let mut src = Vec::new();
        if literal {
            packed_run(&[1, 0, 3, 1], 2, &mut src);
        } else {
            repeat_run(3, 4, 2, &mut src);
        }
        let runs = RleRuns::new(&src, 2, 4).unwrap();
        let err = decode_levels_into(runs, 2, None, &mut Vec::new()).unwrap_err();
        assert!(err.to_string().contains("exceeds schema maximum"), "{err}");
    }
}

#[test]
fn level_cap_is_checked_before_a_repeat_is_expanded() {
    let mut src = Vec::new();
    repeat_run(1, 4_000_000, 1, &mut src);
    let runs = RleRuns::new(&src, 1, 4_000_000).unwrap();
    let mut out = Vec::new();
    let err = decode_levels_into(runs, 1, Some(10), &mut out).unwrap_err();
    assert!(
        err.to_string().contains("exceeds payload capacity"),
        "{err}"
    );
    assert!(out.is_empty(), "nothing appended before the cap check");

    let mut src = Vec::new();
    packed_run(&[1; 16], 1, &mut src);
    let runs = RleRuns::new(&src, 1, 16).unwrap();
    assert!(decode_levels_into(runs, 1, Some(15), &mut Vec::new()).is_err());
    let runs = RleRuns::new(&src, 1, 16).unwrap();
    assert_eq!(
        decode_levels_into(runs, 1, Some(16), &mut Vec::new()),
        Ok(16)
    );
}

#[test]
fn bit_packed_runs_followed_by_more_data_round_trip() {
    // With bytes after the run, most groups load whole words straight from the source; the
    // trailing run must not leak into the values. A `len` up to 7 short pads the last group.
    for width in 1..=32 {
        let n = 3 * BATCH + 24;
        let expected = values(n, width, width as u64 * 77);
        let mut src = Vec::new();
        packed_run(&expected, width, &mut src);
        repeat_run(0, 5, width, &mut src);
        src.extend([0xff; 40]);
        let all: Vec<u32> = expected.iter().copied().chain([0; 5]).collect();
        for len in [n - 7, n - 1, n, n + 5] {
            assert_eq!(
                collect(&src, width as u8, len).unwrap(),
                &all[..len],
                "width {width}, len {len}"
            );
        }
    }
}

#[test]
fn identity_detection_stops_at_the_first_mismatch() {
    let identity =
        |src: &[u8], width: u8, len: usize| RleRuns::new(src, width, len).unwrap().is_identity();
    let seq: Vec<u32> = (0..600).collect();
    let mut src = Vec::new();
    packed_run(&seq, 10, &mut src);
    assert_eq!(identity(&src, 10, 600), Ok(true));
    assert_eq!(identity(&src, 10, 0), Ok(true));

    // Single-value repeat runs in sequence still count as the identity.
    let mut src = Vec::new();
    repeat_run(0, 1, 4, &mut src);
    repeat_run(1, 1, 4, &mut src);
    packed_run(&[2, 3, 4, 5, 6, 7, 8, 9], 4, &mut src);
    assert_eq!(identity(&src, 4, 10), Ok(true));

    // Out of place: a repeated value, a swapped literal, an offset start.
    let mut src = Vec::new();
    repeat_run(0, 2, 4, &mut src);
    assert_eq!(identity(&src, 4, 2), Ok(false));
    let mut src = Vec::new();
    packed_run(&[0, 1, 3, 2], 4, &mut src);
    assert_eq!(identity(&src, 4, 4), Ok(false));
    assert_eq!(identity(&[], 0, 2), Ok(false)); // zero width: all zeros

    // The walk stops at the first mismatch, before the truncated remainder is reached.
    let mut src = Vec::new();
    repeat_run(5, 1, 4, &mut src);
    src.push(0x07); // truncated bit-packed run header
    assert_eq!(identity(&src, 4, 20), Ok(false));
    // A corrupt stream that is the identity so far is still an error.
    let mut src = Vec::new();
    repeat_run(0, 1, 4, &mut src);
    src.push(0x07);
    let err = identity(&src, 4, 20).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Corrupt);
}

/// A bit-packed run declaring `groups` groups but carrying only the bytes that hold `values`
/// (no zero padding to whole groups), as polars 0.19 / parquet2 writes a stream's last run.
fn short_packed_run(values: &[u32], groups: u32, width: usize, out: &mut Vec<u8>) {
    uleb128((groups << 1) | 1, out);
    out.extend(pack(values, width));
}

#[test]
fn final_bit_packed_run_may_stop_after_last_wanted_value() {
    for width in 1..=32 {
        for n in [
            1,
            3,
            5,
            7,
            8,
            9,
            13,
            100,
            BATCH - 1,
            BATCH,
            BATCH + 3,
            3 * BATCH + 5,
        ] {
            let vals = values(n, width, (width * 7919 + n) as u64);
            let exact = n.div_ceil(8) as u32;
            // The minimal declaration, and a padded one (e.g. a 32-group / 256-value batch).
            for groups in [exact, exact.next_multiple_of(32)] {
                let mut src = Vec::new();
                repeat_run(1, 2, width, &mut src);
                short_packed_run(&vals, groups, width, &mut src);
                let got = collect(&src, width as u8, 2 + n)
                    .unwrap_or_else(|e| panic!("width {width}, n {n}, groups {groups}: {e}"));
                assert_eq!(got[..2], [1, 1]);
                assert_eq!(&got[2..], vals, "width {width}, n {n}, groups {groups}");
                // Asking for fewer values never needs the missing tail either.
                assert_eq!(
                    collect(&src, width as u8, 2 + n / 2).unwrap()[2..],
                    vals[..n / 2]
                );

                // One byte short of the last wanted value is a genuinely truncated stream.
                let err = collect(&src[..src.len() - 1], width as u8, 2 + n).unwrap_err();
                assert_eq!(err.kind(), ErrorKind::Corrupt, "width {width}, n {n}");
                assert!(
                    err.to_string().contains("truncated bit-packed RLE run"),
                    "{err}"
                );
            }
        }
    }
}

#[test]
fn short_bit_packed_run_must_end_the_stream() {
    for width in [1usize, 4, 7, 9, 17, 32] {
        // The run declares two groups (16 values) but its bytes stop after 9 values. Values
        // whose bits are missing, or any value after the run, cannot be decoded.
        let vals = values(9, width, width as u64);
        let mut src = Vec::new();
        short_packed_run(&vals, 2, width, &mut src);
        let packed_len = (9 * width).div_ceil(8);
        assert_eq!(collect(&src, width as u8, 9).unwrap(), vals);
        for len in 10..=20 {
            let got = collect(&src, width as u8, len);
            if len <= 16 && (len * width).div_ceil(8) <= packed_len {
                // Bits still inside the final partial byte (zero padding) are present.
                assert_eq!(got.unwrap()[..9], vals);
            } else {
                assert_eq!(
                    got.unwrap_err().kind(),
                    ErrorKind::Corrupt,
                    "width {width}, len {len}"
                );
            }
        }
        // Bytes past the wanted values that still fall short of the declared run are ignored
        // (the run consumes the rest of the stream).
        let mut padded = src.clone();
        padded.push(0xff);
        if packed_len + 1 < 2 * width {
            assert_eq!(collect(&padded, width as u8, 9).unwrap(), vals);
        }
    }
    // A hostile group count does not change what is read: only the wanted values' bytes.
    let mut src = Vec::new();
    short_packed_run(&[1, 0, 1], u32::MAX >> 1, 1, &mut src);
    assert_eq!(collect(&src, 1, 3).unwrap(), [1, 0, 1]);
    assert_eq!(collect(&src, 1, 9).unwrap_err().kind(), ErrorKind::Corrupt);
    // Identity detection walks the same short run.
    let mut src = Vec::new();
    short_packed_run(&[0, 1, 2, 3, 4], 4, 3, &mut src);
    assert!(RleRuns::new(&src, 3, 5).unwrap().is_identity().unwrap());
    assert!(RleRuns::new(&src, 3, 6).unwrap().is_identity().is_err());
}
