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
        assert!(out.is_empty(), "invalid indices are found before copying");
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

#[cfg(all(feature = "writer", feature = "snappy", feature = "zstd"))]
#[test]
fn page_decompressor_reuse_never_exposes_stale_bytes() {
    let mut pages = PageDecompressor::default();
    for codec in [CompressionCodec::Snappy, CompressionCodec::Zstd] {
        // Shrinking and growing pages through one buffer.
        for (n, fill) in [(300_000, 1u8), (10, 2), (0, 3), (70_000, 4), (5, 5)] {
            let raw: Vec<u8> = (0..n).map(|i| fill.wrapping_add((i % 7) as u8)).collect();
            let comp = crate::codec::compress(&raw, codec).unwrap();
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
        max_def: 1,
        max_rep: 1,
        def: vec![1, 1],
        rep: vec![0],
    };
    let err = DecodedColumn::assemble(values(), repeated, Some(2)).unwrap_err();
    assert!(err.to_string().contains("repetition levels"), "{err}");
}
