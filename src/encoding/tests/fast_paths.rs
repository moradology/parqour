//! Run-based dictionary decoding, buffer-reusing page decompression and counted column assembly.

use super::*;
use crate::ErrorKind;
use crate::encoding::rle::tests::{packed_run, repeat_run};

fn runs(src: &[u8], width: u8, len: usize) -> RleRuns<'_> {
    RleRuns::new(src, width, len).unwrap()
}

/// `extend_dict_bytes` with an unbounded pool and column budget.
fn extend_bytes(
    out: &mut ByteArrayBuffer,
    dict: &ByteArrayBuffer,
    indices: RleRuns<'_>,
    decoded_bytes: &mut usize,
) -> Result<(), ParquetError> {
    let mut reservation = unbounded();
    let mut admission = admission(&mut reservation);
    extend_dict_bytes(
        out,
        dict,
        indices,
        &mut admission,
        decoded_bytes,
        usize::MAX,
        0,
    )
}

#[test]
fn fixed_dictionary_gathers_repeats_and_literals() {
    let dict = [10i64, 20, 30, 40, 50];
    let mut src = Vec::new();
    repeat_run(4, 3, 3, &mut src);
    packed_run(&[0, 1, 2, 3, 4, 3, 2, 1, 0], 3, &mut src);
    let mut out = vec![-1];
    let mut decoded_bytes = 0;
    extend_dict_fixed(
        &mut out,
        &dict,
        runs(&src, 3, 12),
        &mut decoded_bytes,
        usize::MAX,
    )
    .unwrap();
    assert_eq!(out, [-1, 50, 50, 50, 10, 20, 30, 40, 50, 40, 30, 20, 10]);
    assert_eq!(decoded_bytes, 12 * 8);
}

#[test]
fn dictionary_indices_out_of_range_are_rejected() {
    let fixed = [7i32; 5];
    let bytes = ByteArrayBuffer::from_slices([b"a"; 5]).unwrap();
    // Index 5 is one past the end, as a repeat run and inside a literal batch.
    for (literal, len) in [(false, 2), (true, 3)] {
        let mut src = Vec::new();
        if literal {
            packed_run(&[0, 5, 1], 3, &mut src);
        } else {
            repeat_run(5, 2, 3, &mut src);
        }
        let indices = runs(&src, 3, len);
        let mut out = Vec::new();
        let err = extend_dict_fixed(&mut out, &fixed, indices, &mut 0, usize::MAX).unwrap_err();
        assert!(err.to_string().contains("out of bounds"), "{err}");

        let mut out = ByteArrayBuffer::new();
        let err = extend_bytes(&mut out, &bytes, indices, &mut 0).unwrap_err();
        assert!(err.to_string().contains("out of bounds"), "{err}");
        assert!(
            out.is_empty(),
            "a run's indices are validated before it is copied"
        );
    }
}

#[test]
fn fixed_dictionary_budget_is_charged_before_copying() {
    let mut src = Vec::new();
    repeat_run(0, 1000, 1, &mut src);
    let mut out = Vec::new();
    let err = extend_dict_fixed(&mut out, &[1u64], runs(&src, 1, 1000), &mut 0, 7999).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    assert!(out.is_empty());
}

#[test]
fn byte_dictionary_matches_per_value_copies() {
    let entries: [&[u8]; 4] = [b"", b"x", b"hello", b"0123456789abcdef0123"];
    let dict = ByteArrayBuffer::from_slices(entries).unwrap();
    // Repeat counts straddle the doubling boundaries of `push_repeated`.
    for count in [1u32, 2, 3, 7, 64, 1000] {
        for index in 0..4u32 {
            let literal = [3, 0, 1, 2, 1, index];
            let mut src = Vec::new();
            repeat_run(index, count, 2, &mut src);
            packed_run(&literal, 2, &mut src);
            repeat_run(index ^ 1, 2, 2, &mut src);
            let len = count as usize + 8 + 2;

            let mut expected = ByteArrayBuffer::from_slices([b"seed"]).unwrap();
            let mut out = expected.clone();
            let expanded = std::iter::repeat_n(index, count as usize)
                .chain(literal)
                .chain([0, 0]) // literal padding to a whole group
                .chain([index ^ 1; 2]);
            for i in expanded {
                expected.push(entries[i as usize]).unwrap();
            }
            let mut decoded_bytes = 0;
            extend_bytes(&mut out, &dict, runs(&src, 2, len), &mut decoded_bytes).unwrap();
            assert_eq!(out, expected, "count {count}, index {index}");
            assert_eq!(decoded_bytes, expected.data().len() - 4 + 4 * len);
        }
    }
}

#[test]
fn byte_dictionary_page_cap_and_admission_precede_copying() {
    // 65,537 copies of a 1 KiB entry are just over the 64 MiB page cap.
    let dict = ByteArrayBuffer::from_slices([vec![7u8; 1024]]).unwrap();
    let mut src = Vec::new();
    repeat_run(0, 65_537, 1, &mut src);
    let mut out = ByteArrayBuffer::new();
    let err = extend_bytes(&mut out, &dict, runs(&src, 1, 65_537), &mut 0).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    assert!(out.is_empty());

    // 100 KiB of expansion from a few encoded bytes needs more than a 64 KiB pool allows.
    let pool = BoundedPool::new(64 * 1024);
    let mut reservation = Reservation::reserve(&pool, 0).unwrap();
    let mut admission = admission(&mut reservation);
    let mut src = Vec::new();
    repeat_run(0, 100, 1, &mut src);
    let indices = runs(&src, 1, 100);
    let err = extend_dict_bytes(
        &mut out,
        &dict,
        indices,
        &mut admission,
        &mut 0,
        usize::MAX,
        4,
    )
    .unwrap_err();
    assert!(matches!(err, ParquetError::Memory(_)), "{err}");
    assert!(out.is_empty());
    assert_eq!(pool.live_bytes(), 0, "failed growth reserves nothing");
}

#[test]
fn push_repeated_handles_empty_values_and_zero_counts() {
    let mut out = ByteArrayBuffer::from_slices([b"ab"]).unwrap();
    out.push_repeated(b"", 3);
    out.push_repeated(b"xyz", 0);
    out.push_repeated(b"q", 5);
    let expected = ByteArrayBuffer::from_slices([&b"ab"[..], b"", b"", b"", b"q", b"q"])
        .unwrap()
        .iter()
        .chain([&b"q"[..]; 3])
        .map(<[u8]>::to_vec)
        .collect::<Vec<_>>();
    assert_eq!(out.to_vecs(), expected);
    assert_eq!(out.offsets(), [0, 2, 2, 2, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn uncompressed_pages_are_borrowed() {
    let src = [1u8, 2, 3];
    let mut pages = PageDecompressor::default();
    let out = pages
        .decompress(CompressionCodec::Uncompressed, &src, 3)
        .unwrap();
    assert!(std::ptr::eq(out, &src[..]));
}

#[cfg(all(
    feature = "snappy",
    feature = "gzip",
    feature = "zstd",
    feature = "lz4"
))]
#[test]
fn page_decompressor_reuse_never_exposes_stale_bytes() {
    let mut pages = PageDecompressor::default();
    for codec in [
        CompressionCodec::Snappy,
        CompressionCodec::Gzip,
        CompressionCodec::Zstd,
        CompressionCodec::Lz4Raw,
    ] {
        // Shrinking and growing pages through one buffer.
        for (n, fill) in [(300_000, 1u8), (10, 2), (0, 3), (70_000, 4), (5, 5)] {
            let raw: Vec<u8> = (0..n).map(|i| fill.wrapping_add((i % 7) as u8)).collect();
            let comp = crate::test_support::codecs::compress(&raw, codec);
            assert_eq!(
                pages.decompress(codec, &comp, n).unwrap(),
                raw,
                "{codec} {n}"
            );
            // A rejected page leaves the decompressor usable for the next one.
            assert!(
                pages.decompress(codec, &comp, n + 1).is_err(),
                "{codec} {n}"
            );
            assert!(pages.decompress(codec, &comp[..comp.len() / 2], n).is_err());
            assert_eq!(
                pages.decompress(codec, &comp, n).unwrap(),
                raw,
                "{codec} {n}"
            );
        }
    }
}

#[test]
fn counted_assembly_still_checks_value_count_and_shape() {
    let values = || TypedValues::Int32(vec![1, 2]);
    let optional = |def: Vec<u16>| Levels::Optional { max_def: 1, def };
    DecodedColumn::assemble(values(), optional(vec![1, 0, 1]), Some(2)).unwrap();
    let err = DecodedColumn::assemble(values(), optional(vec![1, 0, 1]), Some(3)).unwrap_err();
    assert!(
        err.to_string().contains("3 defined slots but 2 values"),
        "{err}"
    );

    let repeated = Levels::Repeated {
        repeated_def_level: None,
        max_def: 1,
        max_rep: 1,
        def: vec![1, 1],
        rep: vec![0],
    };
    let err = DecodedColumn::assemble(values(), repeated, Some(2)).unwrap_err();
    assert!(err.to_string().contains("repetition levels"), "{err}");
}

/// A pool-backed admission with no reserved headroom, so every expansion byte grows it.
fn bounded_admission(pool: &BoundedPool) -> Reservation {
    Reservation::reserve(pool, 0).unwrap()
}

#[test]
fn byte_dictionary_page_cap_is_reported_before_pool_admission() {
    // 65,537 copies of a 1 KiB entry exceed the 64 MiB page cap. A 64 KiB pool could not admit
    // the expansion either, but the page cap is checked first: `LimitExceeded`, not `Memory`,
    // and nothing is reserved, charged or copied.
    let dict = ByteArrayBuffer::from_slices([vec![7u8; 1024]]).unwrap();
    let mut src = Vec::new();
    repeat_run(0, 65_537, 1, &mut src);
    let pool = BoundedPool::new(64 * 1024);
    let mut reservation = bounded_admission(&pool);
    let mut admission = admission(&mut reservation);
    let mut out = ByteArrayBuffer::new();
    let mut decoded_bytes = 0;
    let err = extend_dict_bytes(
        &mut out,
        &dict,
        runs(&src, 1, 65_537),
        &mut admission,
        &mut decoded_bytes,
        usize::MAX,
        4,
    )
    .unwrap_err();
    assert!(matches!(err, ParquetError::LimitExceeded(_)), "{err}");
    assert!(out.is_empty());
    assert_eq!(decoded_bytes, 0);
    assert_eq!(pool.live_bytes(), 0);

    // The column budget is likewise checked before the pool is asked for anything.
    let mut src = Vec::new();
    repeat_run(0, 100, 1, &mut src);
    let indices = runs(&src, 1, 100);
    let err = extend_dict_bytes(
        &mut out,
        &dict,
        indices,
        &mut admission,
        &mut decoded_bytes,
        50 * 1024,
        4,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err}");
    assert!(err.to_string().contains("limit 51200 bytes"), "{err}");
    assert!(out.is_empty());
    assert_eq!(pool.live_bytes(), 0);
}

#[test]
fn byte_dictionary_page_cap_applies_to_the_running_total() {
    // Each repeat run fits the cap on its own; the second takes the page past it and is
    // rejected before it is copied.
    let dict = ByteArrayBuffer::from_slices([vec![1u8; 1024]]).unwrap();
    let mut src = Vec::new();
    repeat_run(0, 40_000, 1, &mut src);
    repeat_run(0, 40_000, 1, &mut src);
    let mut out = ByteArrayBuffer::new();
    let err = extend_bytes(&mut out, &dict, runs(&src, 1, 80_000), &mut 0).unwrap_err();
    assert!(matches!(err, ParquetError::LimitExceeded(_)), "{err}");
    assert_eq!(out.len(), 40_000, "only the first run was copied");
}

#[test]
fn byte_dictionary_charges_match_one_whole_page_charge() {
    // Charging run by run grows admission and the column budget by exactly what one up-front
    // charge for the whole page would.
    let entries: Vec<Vec<u8>> = (0..16u8).map(|i| vec![i; usize::from(i) * 3]).collect();
    let dict = ByteArrayBuffer::from_slices(&entries).unwrap();
    let literal: Vec<u32> = (0..700).map(|i| (i * 7 + 3) % 16).collect();
    let mut src = Vec::new();
    repeat_run(15, 500, 4, &mut src);
    packed_run(&literal, 4, &mut src);
    repeat_run(2, 9, 4, &mut src);
    let len = 500 + 704 + 9;
    let expected_bytes: usize = std::iter::repeat_n(15, 500)
        .chain(literal.iter().copied())
        .chain([0; 4])
        .chain([2; 9])
        .map(|i| entries[i as usize].len())
        .sum();
    let encoded = 100;

    let pool = BoundedPool::new(1 << 30);
    let mut reservation = bounded_admission(&pool);
    let mut admission = admission(&mut reservation);
    let mut out = ByteArrayBuffer::new();
    let mut decoded_bytes = 0;
    extend_dict_bytes(
        &mut out,
        &dict,
        runs(&src, 4, len),
        &mut admission,
        &mut decoded_bytes,
        usize::MAX,
        encoded,
    )
    .unwrap();
    assert_eq!(out.data().len(), expected_bytes);
    assert_eq!(decoded_bytes, expected_bytes + 4 * len);
    assert_eq!(pool.live_bytes() as usize, (expected_bytes - encoded) * 2);
}

/// Charges for one page decoded into an unbounded pool with the given column budget.
fn identity_move(
    dst: &mut ByteArrayBuffer,
    dict: &mut ByteArrayBuffer,
    indices: RleRuns<'_>,
    pool: &dyn crate::memory::MemoryPool,
    max_column_bytes: usize,
) -> Result<bool, ParquetError> {
    let mut reservation = Reservation::reserve(pool, 0).unwrap();
    let mut admission = admission(&mut reservation);
    let mut decoded_bytes = 0;
    take_identity_dict(
        dst,
        dict,
        indices,
        ByteExpansion {
            admission: &mut admission,
            decoded_bytes: &mut decoded_bytes,
            max_column_bytes,
            encoded_len: 0,
            page_bytes: 0,
        },
    )
}

#[test]
fn identity_dictionary_is_moved_only_when_every_entry_is_used_once_in_order() {
    let entries: Vec<String> = (0..300).map(|i| format!("value-{i}")).collect();
    let dict = ByteArrayBuffer::from_slices(&entries).unwrap();
    let seq: Vec<u32> = (0..300).collect();
    let mut src = Vec::new();
    packed_run(&seq, 9, &mut src);

    let mut moved = dict.clone();
    let mut dst = ByteArrayBuffer::new();
    assert_eq!(
        identity_move(
            &mut dst,
            &mut moved,
            runs(&src, 9, 300),
            &Unbounded,
            usize::MAX
        ),
        Ok(true)
    );
    assert_eq!(dst, dict);
    assert!(moved.is_empty());

    // Not moved: a non-empty column, a count that differs from the dictionary, or indices
    // that are out of order. Nothing is charged and the dictionary is untouched.
    let mut swapped = seq.clone();
    swapped.swap(298, 299);
    let mut bad = Vec::new();
    packed_run(&swapped, 9, &mut bad);
    for (mut dst, src, len) in [
        (ByteArrayBuffer::from_slices([b"x"]).unwrap(), &src, 300),
        (ByteArrayBuffer::new(), &src, 299),
        (ByteArrayBuffer::new(), &bad, 300),
    ] {
        let before = dst.clone();
        let mut kept = dict.clone();
        let pool = BoundedPool::new(1 << 20);
        assert_eq!(
            identity_move(&mut dst, &mut kept, runs(src, 9, len), &pool, usize::MAX),
            Ok(false)
        );
        assert_eq!((dst, kept), (before, dict.clone()));
        assert_eq!(pool.live_bytes(), 0);
    }
}

#[test]
fn identity_dictionary_move_is_charged_first() {
    let dict = ByteArrayBuffer::from_slices([vec![5u8; 4096], vec![6u8; 4096]]).unwrap();
    let mut src = Vec::new();
    packed_run(&[0, 1], 1, &mut src);
    // Column budget below the moved bytes, then a pool that cannot admit the expansion: both
    // fail before the move, leaving the dictionary in place.
    let pool = BoundedPool::new(1024);
    for (budget, pool) in [
        (4096, &Unbounded as &dyn crate::memory::MemoryPool),
        (usize::MAX, &pool),
    ] {
        let mut kept = dict.clone();
        let mut dst = ByteArrayBuffer::new();
        let err = identity_move(&mut dst, &mut kept, runs(&src, 1, 2), pool, budget).unwrap_err();
        assert!(matches!(err, ParquetError::Memory(_)), "{err}");
        assert!(dst.is_empty());
        assert_eq!(kept, dict);
    }
    assert_eq!(pool.live_bytes(), 0);
}

#[test]
fn fixed_dictionary_covering_the_index_range_skips_literal_scans_but_checks_repeats() {
    // 2-bit literal indices are always below 4, so a 4-entry dictionary needs no per-batch
    // scan; a repeat run's value is read from a whole byte and is still bounds checked.
    let dict = [1u16, 2, 3, 4];
    let mut src = Vec::new();
    packed_run(&[3, 2, 1, 0, 0, 1, 2, 3], 2, &mut src);
    let mut out = Vec::new();
    extend_dict_fixed(&mut out, &dict, runs(&src, 2, 8), &mut 0, usize::MAX).unwrap();
    assert_eq!(out, [4, 3, 2, 1, 1, 2, 3, 4]);

    let mut src = Vec::new();
    repeat_run(0xff, 3, 2, &mut src);
    let err = extend_dict_fixed(&mut Vec::new(), &dict, runs(&src, 2, 3), &mut 0, usize::MAX)
        .unwrap_err();
    assert!(err.to_string().contains("exceeds bit_width"), "{err}");

    let mut src = Vec::new();
    repeat_run(4, 3, 3, &mut src);
    let err = extend_dict_fixed(&mut Vec::new(), &dict, runs(&src, 3, 3), &mut 0, usize::MAX)
        .unwrap_err();
    assert!(err.to_string().contains("index 4 out of bounds"), "{err}");

    let mut src = Vec::new();
    repeat_run(1, 2, 3, &mut src);
    let mut out = Vec::new();
    extend_dict_fixed(&mut out, &dict, runs(&src, 3, 2), &mut 0, usize::MAX).unwrap();
    assert_eq!(out, [2, 2]);
    let mut out = ByteArrayBuffer::new();
    let bytes = ByteArrayBuffer::from_slices([b"a", b"b"]).unwrap();
    extend_bytes(&mut out, &bytes, runs(&src, 3, 2), &mut 0).unwrap();
    assert_eq!(out.to_vecs(), [b"b", b"b"]);
}

#[test]
fn plain_byte_arrays_decode_the_same_with_and_without_slack_in_the_budget() {
    let values: [&[u8]; 4] = [b"", b"alpha", b"be", b"\0\0\0"];
    let mut src = Vec::new();
    for v in values {
        src.extend((v.len() as u32).to_le_bytes());
        src.extend(v);
    }
    let used = src.len();
    src.extend(b"trailing");
    // Budgets: generous (checks skipped), exactly the cost (checked per value), one short.
    for (budget, ok) in [(usize::MAX, true), (used, true), (used - 1, false)] {
        let mut out = ByteArrayBuffer::from_slices([b"seed"]).unwrap();
        let rest = decode_plain_bytes(PhysicalType::ByteArray, None, &src, 4, &mut out, budget);
        if ok {
            assert_eq!(rest.unwrap(), b"trailing");
            assert_eq!(out.iter().skip(1).collect::<Vec<_>>(), values);
        } else {
            assert_eq!(rest.unwrap_err().kind(), ErrorKind::LimitExceeded);
        }
    }
    // Truncated lengths and bodies are corrupt on both paths.
    for budget in [usize::MAX, used] {
        for (src, count) in [(&src[..used - 1], 4), (&src[..6], 2)] {
            let err = decode_plain_bytes(
                PhysicalType::ByteArray,
                None,
                src,
                count,
                &mut ByteArrayBuffer::new(),
                budget,
            )
            .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Corrupt, "{err}");
        }
    }
}

#[test]
fn page_buffer_grows_zeroed_and_reuses_its_allocation() {
    let mut scratch = Vec::new();
    assert_eq!(page_buffer(&mut scratch, 200_000), &vec![0u8; 200_000][..]);
    page_buffer(&mut scratch, 200_000).fill(9);
    let ptr = scratch.as_ptr();
    // Shrinking and regrowing within capacity keeps the allocation; decoders overwrite the
    // whole slice, so its old contents are never read.
    assert_eq!(page_buffer(&mut scratch, 10).len(), 10);
    assert_eq!(page_buffer(&mut scratch, 150_000).len(), 150_000);
    assert_eq!(scratch.as_ptr(), ptr);
    // Growing past capacity starts from a fresh zeroed buffer.
    assert_eq!(page_buffer(&mut scratch, 400_000), &vec![0u8; 400_000][..]);
}

#[cfg(feature = "zstd")]
mod zstd_frames {
    use super::*;
    use crate::codec::{ZstdDecoder, zstd_decompress_into};
    use crate::test_support::codecs::compress;

    fn frame(raw: &[u8]) -> Vec<u8> {
        compress(raw, CompressionCodec::Zstd)
    }

    fn decode(dec: &mut ZstdDecoder, src: &[u8], len: usize) -> Result<Vec<u8>, ParquetError> {
        let mut out = vec![0xaa; len];
        zstd_decompress_into(dec, src, &mut out).map(|()| out)
    }

    fn sample(n: usize, seed: u8) -> Vec<u8> {
        (0..n).map(|i| seed.wrapping_add((i % 251) as u8)).collect()
    }

    #[test]
    fn exact_length_is_required() {
        let mut dec = ZstdDecoder::default();
        for n in [0, 1, 1000, 300_000, 3 << 20] {
            let raw = sample(n, 1);
            let z = frame(&raw);
            assert_eq!(decode(&mut dec, &z, n).unwrap(), raw, "{n}");
            let err = decode(&mut dec, &z, n + 1).unwrap_err();
            assert!(err.to_string().contains("produced"), "{n}: {err}");
            if n > 0 {
                let err = decode(&mut dec, &z, n - 1).unwrap_err();
                assert!(err.to_string().contains("output exceeds"), "{n}: {err}");
            }
        }
    }

    #[test]
    fn concatenated_frames_decode_and_trailing_junk_is_rejected() {
        let (a, b) = (sample(5000, 3), sample(700, 9));
        let mut dec = ZstdDecoder::default();
        let two = [frame(&a), frame(&b)].concat();
        assert_eq!(
            decode(&mut dec, &two, a.len() + b.len()).unwrap(),
            [a.as_slice(), b.as_slice()].concat()
        );
        let err = decode(&mut dec, &two, a.len()).unwrap_err();
        assert!(err.to_string().contains("output exceeds"), "{err}");
        let trailing = [frame(&a), b"junk".to_vec()].concat();
        assert!(decode(&mut dec, &trailing, a.len()).is_err());
        let mut skippable = vec![0x50, 0x2a, 0x4d, 0x18, 4, 0, 0, 0, 1, 2, 3, 4];
        skippable.extend(frame(&a));
        assert_eq!(decode(&mut dec, &skippable, a.len()).unwrap(), a);
    }

    #[test]
    fn malformed_frames_are_rejected_and_the_decoder_recovers() {
        let raw = sample(400_000, 5);
        let z = frame(&raw);
        let mut corrupt = z.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid..mid + 16].fill(0xff);
        let mut dec = ZstdDecoder::default();
        for bad in [
            &[][..],                   // empty input
            &z[..3],                   // shorter than the magic number
            &z[..z.len() / 2],         // truncated mid-frame
            &z[..z.len() - 1],         // truncated last block
            &corrupt[..],              // corrupt block contents
            &[0u8, 1, 2, 3, 4, 5][..], // bad magic
        ] {
            assert!(
                decode(&mut dec, bad, raw.len())
                    .ok()
                    .is_none_or(|out| out != raw),
                "{} bytes",
                bad.len()
            );
            // The same decoder then decodes a good page, and a smaller one, exactly.
            assert_eq!(decode(&mut dec, &z, raw.len()).unwrap(), raw);
            let small = sample(10, 7);
            assert_eq!(decode(&mut dec, &frame(&small), 10).unwrap(), small);
        }
    }
}

/// Deterministic xorshift.
fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn byte_dictionary_paths_match_a_per_value_reference() {
    // Dictionaries of one shared length (the uniform path for 1..=16), of short mixed lengths
    // (the padded-window path), and of long or empty entries (the general path), each decoded
    // from a random mix of short and long repeat runs and literal batches.
    let mut state = 0x9e37_79b9_7f4a_7c15;
    type EntryLen = Box<dyn Fn(usize, &mut u64) -> usize>;
    let shapes: Vec<(usize, EntryLen)> = vec![
        (1, Box::new(|_, _| 1)),
        (4, Box::new(|_, _| 3)),
        (300, Box::new(|_, _| 16)),
        (6, Box::new(|_, _| 17)),
        (5, Box::new(|_, _| 0)),
        (40, Box::new(|_, s| (rng(s) % 17) as usize)),
        (
            40,
            Box::new(|i, s| if i == 7 { 40 } else { (rng(s) % 9) as usize }),
        ),
        (9, Box::new(|_, s| (rng(s) % 3000) as usize)),
    ];
    for (n, len_of) in shapes {
        let entries: Vec<Vec<u8>> = (0..n)
            .map(|i| {
                let len = len_of(i, &mut state);
                (0..len).map(|k| (i * 31 + k) as u8).collect()
            })
            .collect();
        let dict = ByteArrayBuffer::from_slices(&entries).unwrap();
        let width = (usize::BITS - (n - 1).leading_zeros()).max(1) as usize;
        for trial in 0..20 {
            let mut src = Vec::new();
            let mut expanded = Vec::new();
            for _ in 0..(1 + rng(&mut state) % 12) {
                if rng(&mut state).is_multiple_of(2) {
                    let count = [1, 7, 64, 500, 5000][(rng(&mut state) % 5) as usize];
                    let value = (rng(&mut state) % n as u64) as u32;
                    repeat_run(value, count, width, &mut src);
                    expanded.extend(std::iter::repeat_n(value, count as usize));
                } else {
                    let len = 8 * (1 + rng(&mut state) % 70) as usize;
                    let lit: Vec<u32> = (0..len)
                        .map(|_| (rng(&mut state) % n as u64) as u32)
                        .collect();
                    packed_run(&lit, width, &mut src);
                    expanded.extend(lit);
                }
            }
            let mut expected = ByteArrayBuffer::from_slices([b"seed"]).unwrap();
            for &i in &expanded {
                expected.push(&entries[i as usize]).unwrap();
            }
            let expanded_bytes = expected.data().len() - 4;

            let pool = BoundedPool::new(1 << 30);
            let mut reservation = bounded_admission(&pool);
            let mut admission = admission(&mut reservation);
            let mut out = ByteArrayBuffer::from_slices([b"seed"]).unwrap();
            let mut decoded_bytes = 0;
            extend_dict_bytes(
                &mut out,
                &dict,
                runs(&src, width as u8, expanded.len()),
                &mut admission,
                &mut decoded_bytes,
                usize::MAX,
                src.len(),
            )
            .unwrap();
            assert_eq!(out, expected, "dict of {n}, trial {trial}");
            assert_eq!(decoded_bytes, expanded_bytes + 4 * expanded.len());
            assert_eq!(
                pool.live_bytes() as usize,
                expanded_bytes.saturating_sub(src.len()) * 2
            );

            // One index past the dictionary, after everything else, in a repeat run or a
            // literal batch: rejected on every path.
            let mut repeated = src.clone();
            repeat_run(n as u32, 3, width, &mut repeated);
            let mut literal = src.clone();
            packed_run(
                &[0, 1 % n as u32, n as u32, 0, 0, 0, 0, 0],
                width,
                &mut literal,
            );
            for (bad, extra) in [(repeated, 3), (literal, 8)] {
                if extra == 8 && n as u64 == 1 << width {
                    continue; // `n` does not fit in `width` bits
                }
                let err = extend_bytes(
                    &mut ByteArrayBuffer::new(),
                    &dict,
                    runs(&bad, width as u8, expanded.len() + extra),
                    &mut 0,
                )
                .unwrap_err();
                if n as u64 == 1 << width {
                    assert!(err.to_string().contains("exceeds bit_width"), "{err}");
                } else {
                    assert!(err.to_string().contains("out of bounds"), "{err}");
                }
            }
        }
    }
}

#[test]
fn column_pre_reservation_stays_within_the_admitted_limit() {
    let leaf = |pt, max_def, max_rep| LeafColumn {
        leaf_index: 0,
        path: vec!["x".into()],
        physical_type: pt,
        type_length: None,
        converted_type: None,
        decimal_params: None,
        logical_type: None,
        max_def_level: max_def,
        max_rep_level: max_rep,
        repeated_def_levels: Vec::new(),
    };
    // Optional INT64 needs 10 bytes per slot; repeated BYTE_ARRAY 2 + 2 + 4.
    for (leaf, per_slot) in [
        (leaf(PhysicalType::Int64, 1, 0), 10),
        (leaf(PhysicalType::ByteArray, 2, 1), 8),
    ] {
        let n = 100_000;
        for (limit, reserved) in [(n * per_slot - 1, false), (n * per_slot, true)] {
            let (mut def, mut rep) = (Vec::new(), Vec::new());
            let mut values = TypedValues::empty_for(leaf.physical_type).unwrap();
            reserve_column(&leaf, n, [&mut def, &mut rep], &mut values, limit as u64);
            let value_capacity = match &values {
                TypedValues::Int64(v) => v.capacity(),
                TypedValues::ByteArray(v) => v.offsets.capacity(),
                _ => unreachable!(),
            };
            assert_eq!(def.capacity() >= n, reserved, "{limit}");
            assert_eq!(value_capacity >= n, reserved, "{limit}");
            assert_eq!(rep.capacity() >= n, reserved && leaf.max_rep_level > 0);
        }
    }
}

#[test]
fn literal_batch_large_byte_dictionary_saturates_and_rejects_before_pool_growth() {
    // 256-value bit-packed literal batch referencing a 1 MiB dictionary entry -> 256 MiB >
    // MAX_UNCOMPRESSED_PAGE_BYTES. Must fail with LimitExceeded before growing the pool, and
    // must use saturating addition so 32-bit targets cannot wrap on >=16 MiB entries × 256.
    let mut dict = ByteArrayBuffer::new();
    dict.push(&vec![0xAB; 1 << 20]).unwrap();
    dict.push(b"x").unwrap();

    // bit-packed header for 32 groups (256 values) at bit_width = 1: (32 << 1) | 1 = 65,
    // followed by 32 zero bytes (all index 0).
    let mut src = Vec::with_capacity(33);
    src.push((32u8 << 1) | 1);
    src.extend_from_slice(&[0u8; 32]);

    let pool = BoundedPool::new(16);
    let mut res = Reservation::reserve(&pool, 16).unwrap();
    let mut adm = Admission {
        reservation: &mut res,
        reserved: 16,
        observed: 0,
        grown: 0,
    };
    let mut dst = ByteArrayBuffer::new();
    let mut decoded_bytes = 0usize;
    let err = extend_dict_bytes(
        &mut dst,
        &dict,
        runs(&src, 1, 256),
        &mut adm,
        &mut decoded_bytes,
        DEFAULT_MAX_COLUMN_BYTES,
        src.len(),
    )
    .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded, "{err}");
    assert_eq!(res.bytes(), 16, "pool reservation must not grow on cap hit");
}
