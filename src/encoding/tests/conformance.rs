use super::*;
use crate::test_support::fixture::{FixtureChunk, FixtureSchema, ParquetFixtureBuilder};
use crate::test_support::pages::{encode_v1_def_levels, wrap_data_page_v1, wrap_dict_page};

fn spec(rows: i32, physical_type: PhysicalType, encoding: Encoding) -> SinglePageSpec {
    SinglePageSpec {
        rg_num_rows: i64::from(rows),
        col_num_values: i64::from(rows),
        page_num_values: rows,
        repetition: Repetition::Required,
        physical_type,
        type_length: None,
        encoding,
    }
}

fn decode_page(spec: SinglePageSpec, payload: &[u8]) -> Result<DecodedColumn, ParquetError> {
    let file = build_single_page_parquet(spec, payload);
    Ok(decode_leaves(&file, 0, &[0])?.take(0).unwrap())
}

#[test]
fn byte_stream_split_preserves_float_bits() {
    fn split<const W: usize>(values: &[[u8; W]]) -> Vec<u8> {
        (0..W)
            .flat_map(|lane| values.iter().map(move |v| v[lane]))
            .collect()
    }
    let floats = [0, 0x8000_0000, 0xffc0_1234u32];
    let spec32 = spec(3, PhysicalType::Float, Encoding::ByteStreamSplit);
    let col = decode_page(spec32, &split(&floats.map(u32::to_le_bytes))).unwrap();
    let TypedValues::Float(values) = col.values() else {
        panic!()
    };
    assert_eq!(
        values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        floats
    );

    let doubles = [0, 0x8000_0000_0000_0000, 0xfff8_1234_5678_9abcu64];
    let spec64 = spec(3, PhysicalType::Double, Encoding::ByteStreamSplit);
    let col = decode_page(spec64, &split(&doubles.map(u64::to_le_bytes))).unwrap();
    let TypedValues::Double(values) = col.values() else {
        panic!()
    };
    assert_eq!(
        values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        doubles
    );
}

#[test]
fn byte_stream_split_fixed_widths_and_column_budget() {
    for width in [3, 5, 16] {
        let spec = SinglePageSpec {
            type_length: Some(width),
            ..spec(
                2,
                PhysicalType::FixedLenByteArray,
                Encoding::ByteStreamSplit,
            )
        };
        let payload: Vec<_> = (0..width as u8).flat_map(|i| [i, i + 100]).collect();
        let file = build_single_page_parquet(spec, &payload);
        let meta = parse(&file);
        let (chunk, cm) = chunk_of(&meta, &file);
        let cap = payload.len() + 3 * 4;
        let decode = |limit| decode_with_cap(&meta.leaves[0], &cm, chunk, limit);
        let expected = [
            Some((0..width as u8).collect()),
            Some((100..100 + width as u8).collect()),
        ];
        assert_eq!(
            decode(cap).unwrap().read::<Vec<Option<Vec<u8>>>>().unwrap(),
            expected
        );
        assert!(matches!(decode(cap - 1), Err(ParquetError::Memory(_))));
    }
}

#[test]
fn byte_stream_split_checks_exact_length_and_type_even_when_all_null() {
    let spec = SinglePageSpec {
        repetition: Repetition::Optional,
        ..spec(2, PhysicalType::Int32, Encoding::ByteStreamSplit)
    };
    let levels = [2, 0, 0, 0, 3, 1]; // bit-packed [present, null]
    assert_eq!(
        decode_page(spec, &[&levels[..], &(-17i32).to_le_bytes()].concat())
            .unwrap()
            .read::<Vec<Option<i64>>>()
            .unwrap(),
        [Some(-17), None]
    );
    for n in [3, 5] {
        assert!(decode_page(spec, &[&levels[..], &vec![0; n]].concat()).is_err());
    }
    let all_null = [2, 0, 0, 0, 4, 0];
    assert_eq!(
        decode_page(spec, &all_null)
            .unwrap()
            .read::<Vec<Option<i64>>>()
            .unwrap(),
        [None; 2]
    );
    assert!(decode_page(spec, &[&all_null[..], &[1]].concat()).is_err());
    for physical_type in [
        PhysicalType::Boolean,
        PhysicalType::ByteArray,
        PhysicalType::Int96,
    ] {
        assert!(matches!(
            decode_page(
                SinglePageSpec {
                    physical_type,
                    ..spec
                },
                &all_null
            ),
            Err(ParquetError::Unsupported(_))
        ));
    }
}

// Construct the V2 page itself so that the header's sizes and compression flag
// are independent of what any particular writer chooses for empty values.
fn decode_v2(
    codec: CompressionCodec,
    compressed: Option<bool>,
    values: &[u8],
    expected: i32,
    nulls: i32,
    rows: i32,
) -> Result<DecodedColumn, ParquetError> {
    let spec = SinglePageSpec {
        repetition: Repetition::Optional,
        ..spec(1, PhysicalType::Int32, Encoding::Plain)
    };
    let meta = parse(&build_single_page_parquet(spec, &[]));
    let mut cm = meta.row_groups[0].columns[0].meta_data.clone().unwrap();
    cm.codec = codec;
    cm.total_uncompressed_size = (2 + expected) as u64;
    let mut h = CompactWriter::new();
    let mut l = 0;
    h.write_i32_field(&mut l, 1, 3);
    h.write_i32_field(&mut l, 2, 2 + expected);
    h.write_i32_field(&mut l, 3, (2 + values.len()) as i32);
    h.write_field_hdr(&mut l, 8, CompactType::Struct);
    let mut d = 0;
    for (id, value) in [(1, 1), (2, nulls), (3, rows), (4, 0), (5, 2), (6, 0)] {
        h.write_i32_field(&mut d, id, value);
    }
    if let Some(flag) = compressed {
        h.write_field_hdr(
            &mut d,
            7,
            if flag {
                CompactType::BoolTrue
            } else {
                CompactType::BoolFalse
            },
        );
    }
    h.write_stop();
    h.write_stop();
    h.buf.extend([2, u8::from(nulls == 0)]);
    h.buf.extend(values);
    decode_with_cap(&meta.leaves[0], &cm, &h.buf, usize::MAX)
}

#[test]
fn v2_empty_streams_and_header_counts() {
    for flag in [None, Some(true), Some(false)] {
        let col = decode_v2(CompressionCodec::Snappy, flag, &[], 0, 1, 1).unwrap();
        assert_eq!(col.read::<Vec<Option<i64>>>().unwrap(), [None]);
    }
    let col = decode_v2(
        CompressionCodec::Snappy,
        Some(false),
        &42i32.to_le_bytes(),
        4,
        0,
        1,
    )
    .unwrap();
    assert_eq!(col.read::<Vec<Option<i64>>>().unwrap(), [Some(42)]);
    for (nulls, rows) in [(2, 1), (-1, 1), (1, -1), (1, 2)] {
        assert!(matches!(
            decode_v2(CompressionCodec::Uncompressed, None, &[], 0, nulls, rows),
            Err(ParquetError::Corrupt { .. })
        ));
    }
}

#[test]
fn v2_counts_are_advisory_and_pages_may_split_rows() {
    let build_v2_page = |num_values: usize,
                         num_nulls: usize,
                         num_rows: usize,
                         rep_levels: &[u8],
                         def_levels: &[u8],
                         values: &[u8]| {
        let mut h = CompactWriter::new();
        let mut l = 0;
        let total = (rep_levels.len() + def_levels.len() + values.len()) as i32;
        h.write_i32_field(&mut l, 1, 3); // DATA_PAGE_V2
        h.write_i32_field(&mut l, 2, total);
        h.write_i32_field(&mut l, 3, total);
        h.write_field_hdr(&mut l, 8, CompactType::Struct);
        let mut d = 0;
        for (id, value) in [
            (1, num_values as i32),
            (2, num_nulls as i32),
            (3, num_rows as i32),
            (4, i32::from(Encoding::Plain)),
            (5, def_levels.len() as i32),
            (6, rep_levels.len() as i32),
        ] {
            h.write_i32_field(&mut d, id, value);
        }
        h.write_field_hdr(&mut d, 7, CompactType::BoolFalse);
        h.write_stop();
        h.write_stop();
        let mut page = h.buf;
        page.extend_from_slice(rep_levels);
        page.extend_from_slice(def_levels);
        page.extend_from_slice(values);
        page
    };

    let make_leaf_cm = |repetition: Repetition, num_values: i32| {
        let mut spec = spec(num_values, PhysicalType::Int32, Encoding::Plain);
        spec.repetition = repetition;
        let meta = parse(&build_single_page_parquet(spec, &[]));
        let cm = meta.row_groups[0].columns[0].meta_data.clone().unwrap();
        (meta.leaves[0].clone(), cm)
    };
    let i32s =
        |values: &[i32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let i32_values = |col: &DecodedColumn| match col.values() {
        TypedValues::Int32(v) => v.clone(),
        other => panic!("expected INT32 values, got {}", other.type_name()),
    };
    let two_vals = i32s(&[10, 20]);

    // `num_nulls` / `num_rows` are advisory (parquet-cpp / arrow-rs semantics): pyarrow 6-11
    // writes `num_nulls = 0` without statistics and `num_rows = num_values` for lists, and
    // polars 0.18/0.19 miscounts list nulls. Only values outside `0..=num_values` are corrupt.

    // 1. Required scalar column.
    let (req_leaf, req_cm) = make_leaf_cm(Repetition::Required, 2);
    for (nulls, rows) in [(0, 2), (1, 2), (2, 2), (0, 1), (0, 0)] {
        let page = build_v2_page(2, nulls, rows, &[], &[], &two_vals);
        let col = decode_with_cap(&req_leaf, &req_cm, &page, usize::MAX)
            .unwrap_or_else(|e| panic!("required page nulls={nulls}, rows={rows}: {e}"));
        assert_eq!(
            col.read::<Vec<Option<i64>>>().unwrap(),
            [Some(10), Some(20)]
        );
    }
    for (nulls, rows) in [(3, 2), (0, 3)] {
        let bad = build_v2_page(2, nulls, rows, &[], &[], &two_vals);
        let err = decode_with_cap(&req_leaf, &req_cm, &bad, usize::MAX).unwrap_err();
        assert_eq!(
            err.kind(),
            crate::ErrorKind::Corrupt,
            "nulls={nulls}, rows={rows}: {err}"
        );
    }

    // 2. Optional scalar column: nulls come from the definition levels, whatever is declared.
    let (opt_leaf, opt_cm) = make_leaf_cm(Repetition::Optional, 2);
    // Bit-packed group (header = 3), def bits [1, 0] -> 0b01.
    let def_1_0 = [3u8, 0b01];
    for (nulls, rows) in [(1, 2), (0, 2), (2, 2), (1, 1)] {
        let page = build_v2_page(2, nulls, rows, &[], &def_1_0, &i32s(&[10]));
        let col = decode_with_cap(&opt_leaf, &opt_cm, &page, usize::MAX).unwrap();
        assert_eq!(col.read::<Vec<Option<i64>>>().unwrap(), [Some(10), None]);
    }
    // Declared counts never stand in for missing payload: a page with two defined slots and
    // one value is still truncated even if the header claims one null.
    let def_two_ones = [4u8, 1u8]; // RLE repeat run: two 1s
    let short = build_v2_page(2, 1, 2, &[], &def_two_ones, &i32s(&[10]));
    assert_eq!(
        decode_with_cap(&opt_leaf, &opt_cm, &short, usize::MAX)
            .unwrap_err()
            .kind(),
        crate::ErrorKind::Corrupt
    );

    // 3. Repeated column (max_def = max_rep = 1).
    let (rep_leaf, rep_cm) = make_leaf_cm(Repetition::Repeated, 3);
    // Bit-packed group (header = 3): rep bits [0, 1] -> 0b10.
    let rep_0_1 = [3u8, 0b10];
    let lvl_one_0 = [2u8, 0u8]; // RLE repeat run: one 0
    let lvl_one_1 = [2u8, 1u8]; // RLE repeat run: one 1

    // pyarrow 6-11 style: `num_rows = num_values`, `num_nulls = 0`, and page 2 continues the
    // row page 1 started (first rep level 1). Decodes as one row [10, 20, 30].
    let mut split_row = build_v2_page(2, 0, 2, &rep_0_1, &def_two_ones, &two_vals);
    split_row.extend(build_v2_page(1, 0, 1, &lvl_one_1, &lvl_one_1, &i32s(&[30])));
    let col = decode_with_cap(&rep_leaf, &rep_cm, &split_row, usize::MAX).unwrap();
    assert_eq!(col.levels().rep_levels(), Some(&[0, 1, 1][..]));
    assert_eq!(col.levels().def_levels(), Some(&[1, 1, 1][..]));
    assert_eq!(i32_values(&col), [10, 20, 30]);
    assert_eq!(
        repeated_row_count(col.levels().rep_levels().unwrap()).unwrap(),
        1
    );

    // polars 0.18/0.19 style: the second page declares no nulls but holds an empty list.
    let mut wrong_nulls = build_v2_page(2, 0, 1, &rep_0_1, &def_two_ones, &two_vals);
    wrong_nulls.extend(build_v2_page(1, 0, 1, &lvl_one_0, &lvl_one_0, &[]));
    let col = decode_with_cap(&rep_leaf, &rep_cm, &wrong_nulls, usize::MAX).unwrap();
    assert_eq!(col.levels().rep_levels(), Some(&[0, 1, 0][..]));
    assert_eq!(col.levels().def_levels(), Some(&[1, 1, 0][..]));
    assert_eq!(i32_values(&col), [10, 20]);

    // Still corrupt: the column's first page continuing a row that never started...
    let mut orphan = build_v2_page(1, 0, 1, &lvl_one_1, &lvl_one_1, &i32s(&[30]));
    orphan.extend(build_v2_page(2, 0, 1, &rep_0_1, &def_two_ones, &two_vals));
    assert_eq!(
        decode_with_cap(&rep_leaf, &rep_cm, &orphan, usize::MAX)
            .unwrap_err()
            .kind(),
        crate::ErrorKind::Corrupt
    );
    // ...a continuation whose own definition level drops below the repeated ancestor...
    let mut absent = build_v2_page(2, 0, 1, &rep_0_1, &def_two_ones, &two_vals);
    absent.extend(build_v2_page(1, 1, 0, &lvl_one_1, &lvl_one_0, &[]));
    assert_eq!(
        decode_with_cap(&rep_leaf, &rep_cm, &absent, usize::MAX)
            .unwrap_err()
            .kind(),
        crate::ErrorKind::Corrupt
    );
    // ...or continues a row whose list was absent on the previous page.
    let mut after_empty = build_v2_page(2, 1, 2, &[4u8, 0u8], &[2u8, 1u8, 2u8, 0u8], &i32s(&[10]));
    after_empty.extend(build_v2_page(1, 0, 1, &lvl_one_1, &lvl_one_1, &i32s(&[30])));
    assert_eq!(
        decode_with_cap(&rep_leaf, &rep_cm, &after_empty, usize::MAX)
            .unwrap_err()
            .kind(),
        crate::ErrorKind::Corrupt
    );

    // 4. Zero-value V2 page preceding a populated page: num_values=0, num_nulls=0, num_rows=0.
    let mut zero_then_two = build_v2_page(0, 0, 0, &[], &[], &[]);
    zero_then_two.extend(build_v2_page(2, 0, 2, &[], &[], &two_vals));
    assert_eq!(
        decode_with_cap(&req_leaf, &req_cm, &zero_then_two, usize::MAX)
            .unwrap()
            .read::<Vec<Option<i64>>>()
            .unwrap(),
        [Some(10), Some(20)]
    );

    // 5. Nested optional-list column (max_def=2, max_rep=1): def=0 (null list) and def=1
    //    (null element) both lack physical values, whatever `num_nulls` claims.
    let mut nested_leaf = rep_leaf.clone();
    nested_leaf.max_def_level = 2;
    // 2-bit bit-packed group (header = 3); def=[0, 1, 2] -> 0b00_10_01_00 = 0x24.
    let def_0_1_2 = [3u8, 0x24u8, 0x00u8];
    // rep = [0, 0, 1] -> 2 rows: row 0 = null list, row 1 = [null, 42]; bits -> 0b100.
    let rep_0_0_1 = [3u8, 0b0000_0100u8];
    let one_val = 42i32.to_le_bytes();
    for nulls in [0, 1, 2, 3] {
        let page = build_v2_page(3, nulls, 2, &rep_0_0_1, &def_0_1_2, &one_val);
        let col = decode_with_cap(&nested_leaf, &rep_cm, &page, usize::MAX).unwrap();
        assert_eq!(col.levels().def_levels(), Some(&[0, 1, 2][..]));
        assert_eq!(i32_values(&col), [42]);
    }
    let bad_nested = build_v2_page(3, 4, 2, &rep_0_0_1, &def_0_1_2, &one_val);
    assert!(matches!(
        decode_with_cap(&nested_leaf, &rep_cm, &bad_nested, usize::MAX),
        Err(ParquetError::Corrupt { .. })
    ));
}

#[test]
#[cfg(feature = "zstd")]
fn v2_empty_zstd_frame_and_truncated_streams() {
    let frame =
        ruzstd::encoding::compress_to_vec(&[][..], ruzstd::encoding::CompressionLevel::Fastest);
    for flag in [None, Some(true)] {
        let decode = |bytes: &[u8], len| decode_v2(CompressionCodec::Zstd, flag, bytes, len, 1, 1);
        assert_eq!(
            decode(&frame, 0)
                .unwrap()
                .read::<Vec<Option<i64>>>()
                .unwrap(),
            [None]
        );
        assert!(decode(&frame[..3], 0).is_err());
        assert!(decode(&frame, 4).is_err());
        assert!(decode(&[], 4).is_err());
        assert!(decode(&frame[..frame.len() - 1], 4).is_err());
    }
    assert!(decode_v2(CompressionCodec::Zstd, Some(false), &frame, 0, 1, 1).is_err());
}

fn timestamp(julian: u32, nanos: u64) -> [u8; 12] {
    let mut raw = [0; 12];
    raw[..8].copy_from_slice(&nanos.to_le_bytes());
    raw[8..].copy_from_slice(&julian.to_le_bytes());
    raw
}

#[test]
fn int96_checked_unix_nanos_boundaries() {
    const EPOCH: i64 = 2_440_588;
    const DAY: i64 = 86_400_000_000_000;
    for ns in [i64::MIN, -1, 0, 1, i64::MAX] {
        let raw = timestamp(
            (EPOCH + ns.div_euclid(DAY)) as u32,
            ns.rem_euclid(DAY) as u64,
        );
        assert_eq!(int96_to_unix_nanos(raw), Some(ns));
    }
    assert_eq!(
        int96_to_unix_nanos(timestamp(EPOCH as u32, DAY as u64)),
        None
    );
    assert_eq!(int96_to_unix_nanos(timestamp(u32::MAX, 0)), None);
}

#[test]
fn int96_nullable_dictionary_to_plain_fallback() {
    let early = timestamp(2_440_587, 123);
    let far = timestamp(u32::MAX, 456);
    for (dict_encoding, index_encoding) in [
        (Encoding::Plain, Encoding::RleDictionary),
        (Encoding::PlainDictionary, Encoding::PlainDictionary),
    ] {
        let mut file = Vec::from(*PARQUET_MAGIC);
        file.extend(page_hdr(2, 12, |h, l| {
            h.write_field_hdr(l, 7, CompactType::Struct);
            let mut d = 0;
            h.write_i32_field(&mut d, 1, 1);
            h.write_i32_field(&mut d, 2, i32::from(dict_encoding));
            h.write_stop();
        }));
        file.extend(early);
        let data_off = file.len() as i64;
        for (encoding, values) in [(index_encoding, &[0, 4][..]), (Encoding::Plain, &far[..])] {
            // One dictionary entry, zero index bits, RLE run of two zero indices.
            let defs = if encoding == Encoding::Plain {
                0b01
            } else {
                0b11
            };
            let body = [&[2, 0, 0, 0, 3, defs][..], values].concat();
            file.extend(page_hdr(0, body.len(), |h, l| {
                h.write_field_hdr(l, 5, CompactType::Struct);
                let mut d = 0;
                for (id, value) in [(1, 2), (2, i32::from(encoding)), (3, 3), (4, 3)] {
                    h.write_i32_field(&mut d, id, value);
                }
                h.write_stop();
            }));
            file.extend(body);
        }
        let file = finish_pages_file(
            file,
            4,
            data_off,
            Some(4),
            None,
            SinglePageSpec {
                repetition: Repetition::Optional,
                ..spec(4, PhysicalType::Int96, index_encoding)
            },
        );
        let col = decode_leaves(&file, 0, &[0]).unwrap().take(0).unwrap();
        assert_eq!(
            col.read::<Vec<Option<[u8; 12]>>>().unwrap(),
            [Some(early), Some(early), Some(far), None]
        );
    }
}

#[test]
fn delta_counts_padding_and_signed_wraparound() {
    for count in [0usize, 1, 31, 32, 33, 127, 128, 129, 130, 258] {
        let mut raw = vec![0x80, 1, 4];
        encode_uleb128(count as u32, &mut raw);
        encode_zigzag_i64(i64::MAX, &mut raw);
        let deltas = count.saturating_sub(1);
        for start in (0..deltas).step_by(128) {
            encode_zigzag_i64(1, &mut raw);
            // Only used miniblocks have bodies. Unused widths may be arbitrary.
            let used = (deltas - start).min(128).div_ceil(32);
            raw.extend((0..4).map(|i| if i < used { 0 } else { 255 }));
        }
        let (values, consumed) = decode_delta_binary_packed(&raw, count).unwrap();
        assert_eq!(consumed, raw.len());
        assert_eq!(
            values,
            (0..count)
                .map(|i| i64::MAX.wrapping_add(i as i64))
                .collect::<Vec<_>>()
        );
    }

    let mut raw = vec![0x80, 1, 4, 3, 0];
    encode_zigzag_i64(i64::MIN, &mut raw);
    raw.extend([64, 255, 255, 255]);
    raw.extend(0u64.to_le_bytes());
    raw.extend(u64::MAX.to_le_bytes());
    raw.resize(raw.len() + 30 * 8, 0);
    assert_eq!(
        decode_delta_binary_packed(&raw, 3).unwrap(),
        (vec![0, i64::MIN, -1], raw.len())
    );
}

#[test]
fn delta_array_type_and_reconstructed_width() {
    let spec = SinglePageSpec {
        type_length: Some(3),
        ..spec(2, PhysicalType::FixedLenByteArray, Encoding::DeltaByteArray)
    };
    // Prefixes [0, 2], suffix lengths [3, 1].
    let mut raw = vec![
        0x80, 1, 4, 2, 0, 4, 0, 0, 0, 0, 0x80, 1, 4, 2, 6, 3, 0, 0, 0, 0,
    ];
    raw.extend(b"abcd");
    assert_eq!(
        decode_page(spec, &raw)
            .unwrap()
            .read::<Vec<Option<Vec<u8>>>>()
            .unwrap(),
        [Some(b"abc".to_vec()), Some(b"abd".to_vec())]
    );
    raw[5] = 2; // Only the second reconstructed entry now has the wrong length.
    assert!(decode_page(spec, &raw).is_err());
    for physical_type in [PhysicalType::FixedLenByteArray, PhysicalType::Int32] {
        assert!(matches!(
            decode_page(
                SinglePageSpec {
                    physical_type,
                    encoding: Encoding::DeltaLengthByteArray,
                    ..spec
                },
                &raw[10..]
            ),
            Err(ParquetError::Unsupported(_))
        ));
    }
}

#[test]
fn packed_bytes_and_borrowed_null_rows() {
    let mut buf = ByteArrayBuffer::default();
    assert!(buf.is_empty());
    assert_eq!(buf.offsets(), &[0]);
    for s in [b"ab".as_slice(), b"", b"c"] {
        buf.push(s).unwrap();
    }
    assert_eq!(buf.len(), 3);
    assert_eq!(buf.data(), b"abc");
    assert_eq!(buf.offsets(), &[0, 2, 2, 3]);
    assert_eq!(&buf[1], b"");
    assert_eq!(buf.get(usize::MAX), None);
    let mut it = buf.iter();
    assert_eq!(it.next_back(), Some(b"c".as_slice()));
    assert_eq!(it.next(), Some(b"ab".as_slice()));
    assert_eq!(it.len(), 1);
    assert_eq!(
        buf.end_after(usize::MAX).unwrap_err().kind(),
        crate::ErrorKind::LimitExceeded
    );
    let data = buf.data().as_ptr();
    let col = DecodedColumn::new(
        TypedValues::ByteArray(buf),
        Levels::Optional {
            max_def: 1,
            def: vec![0, 1, 1, 0, 1],
        },
    )
    .unwrap();
    let mut rows = col.iter_flat_bytes().unwrap();
    assert_eq!(rows.len(), 5);
    assert_eq!(rows.next(), Some(None));
    assert_eq!(rows.next().unwrap().unwrap().as_ptr(), data);
    assert_eq!(
        rows.collect::<Vec<_>>(),
        [Some(b"".as_slice()), None, Some(b"c".as_slice())]
    );
    let nulls = DecodedColumn::new(
        TypedValues::ByteArray(ByteArrayBuffer::new()),
        Levels::Optional {
            max_def: 1,
            def: vec![0, 0],
        },
    )
    .unwrap();
    assert_eq!(
        nulls.iter_flat_bytes().unwrap().collect::<Vec<_>>(),
        [None, None]
    );
}

#[test]
fn packed_layout_across_encodings() {
    use Encoding::{ByteStreamSplit, DeltaByteArray, DeltaLengthByteArray, Plain};
    use PhysicalType::{ByteArray, FixedLenByteArray};
    let lengths = [128, 1, 4, 2, 4, 0, 0, 0, 0, 0]; // [2, 2]
    let prefixes = [128, 1, 4, 2, 0, 4, 0, 0, 0, 0]; // [0, 2]
    let suffix_lengths = [128, 1, 4, 2, 4, 3, 0, 0, 0, 0]; // [2, 0]
    let file = dict_file(&[dict_page(&[b"ab".to_vec()]), dict_index_page(2)], 2, None);
    let check = |col: &DecodedColumn| {
        let TypedValues::ByteArray(buf) = col.values() else {
            panic!()
        };
        assert_eq!(buf.offsets(), &[0, 2, 4]);
        assert_eq!(buf.data(), b"abab");
        assert_eq!(buf.to_vecs(), [b"ab", b"ab"]);
    };
    let meta = parse(&file);
    let (chunk, cm) = chunk_of(&meta, &file);
    // Dictionary: two payload bytes and two offsets. Output: four bytes and three offsets.
    let cap = (2 + 2 * 4) + (4 + 3 * 4);
    assert!(decode_with_cap(&meta.leaves[0], &cm, chunk, cap - 1).is_err());
    check(&decode_with_cap(&meta.leaves[0], &cm, chunk, cap).unwrap());
    check(decode_leaves(&file, 0, &[0]).unwrap().column(0).unwrap());
    for (pt, enc, payload) in [
        (ByteArray, Plain, b"\x02\0\0\0ab\x02\0\0\0ab".to_vec()),
        (FixedLenByteArray, Plain, b"abab".to_vec()),
        (FixedLenByteArray, ByteStreamSplit, b"aabb".to_vec()),
        (
            ByteArray,
            DeltaLengthByteArray,
            [&lengths[..], b"abab"].concat(),
        ),
        (
            ByteArray,
            DeltaByteArray,
            [&prefixes[..], &suffix_lengths, b"ab"].concat(),
        ),
    ] {
        let page = SinglePageSpec {
            type_length: (pt == FixedLenByteArray).then_some(2),
            ..spec(2, pt, enc)
        };
        check(&decode_page(page, &payload).unwrap());
    }
}

#[test]
fn delta_trailing_bytes_int32_bounds_and_encoding_stage() {
    use crate::Stage;

    // 1. DELTA_BINARY_PACKED trailing bytes rejected for both INT32 and INT64.
    let mut single_val = vec![0x80, 1, 4, 1];
    encode_zigzag_i64(42, &mut single_val);
    let mut with_trailing = single_val.clone();
    with_trailing.push(0x00);
    for pt in [PhysicalType::Int32, PhysicalType::Int64] {
        decode_page(spec(1, pt, Encoding::DeltaBinaryPacked), &single_val).unwrap();
        let err = decode_page(spec(1, pt, Encoding::DeltaBinaryPacked), &with_trailing)
            .expect_err("trailing bytes must be rejected");
        assert_eq!(err.stage(), Some(Stage::Encoding));
    }

    // 2. DELTA_LENGTH_BYTE_ARRAY and DELTA_BYTE_ARRAY reject trailing payload bytes.
    let mut delta_len = vec![0x80, 1, 4, 1];
    encode_zigzag_i64(2, &mut delta_len);
    delta_len.extend_from_slice(b"ab");
    decode_page(
        spec(1, PhysicalType::ByteArray, Encoding::DeltaLengthByteArray),
        &delta_len,
    )
    .unwrap();
    delta_len.push(b'X');
    let err = decode_page(
        spec(1, PhysicalType::ByteArray, Encoding::DeltaLengthByteArray),
        &delta_len,
    )
    .expect_err("DELTA_LENGTH_BYTE_ARRAY trailing bytes must be rejected");
    assert_eq!(err.stage(), Some(Stage::Encoding));

    // DELTA_BYTE_ARRAY: prefixes [0], suffix lengths [2], data "ab" + trailing "X".
    let mut delta_ba = vec![0x80, 1, 4, 1, 0, 0x80, 1, 4, 1, 4];
    delta_ba.extend_from_slice(b"ab");
    decode_page(
        spec(1, PhysicalType::ByteArray, Encoding::DeltaByteArray),
        &delta_ba,
    )
    .unwrap();
    delta_ba.push(b'X');
    let err = decode_page(
        spec(1, PhysicalType::ByteArray, Encoding::DeltaByteArray),
        &delta_ba,
    )
    .expect_err("DELTA_BYTE_ARRAY trailing bytes must be rejected");
    assert_eq!(err.stage(), Some(Stage::Encoding));

    // 3. Reject first values, minimum deltas and bit widths outside the supported INT32 ranges.
    for bad_first in [i64::from(u32::MAX) + 1, i64::from(i32::MIN) - 1] {
        let mut raw = vec![0x80, 1, 4, 1];
        encode_zigzag_i64(bad_first, &mut raw);
        let err = decode_page(
            spec(1, PhysicalType::Int32, Encoding::DeltaBinaryPacked),
            &raw,
        )
        .expect_err("overflowing INT32 first_value must fail");
        assert_eq!(err.kind(), crate::ErrorKind::Corrupt);
        assert_eq!(err.stage(), Some(Stage::Encoding));
    }

    // Exact i32-difference min_delta bounds (e.g. i32::MAX -> i32::MIN = -4294967295 as emitted by DuckDB)
    // are accepted, while values outside [-u32::MAX, u32::MAX] are rejected.
    let mut wrap_i32 = vec![0x80, 1, 4, 2];
    encode_zigzag_i64(i64::from(i32::MAX), &mut wrap_i32);
    encode_zigzag_i64(-i64::from(u32::MAX), &mut wrap_i32);
    wrap_i32.extend_from_slice(&[0, 0, 0, 0]);
    let col = decode_page(
        spec(2, PhysicalType::Int32, Encoding::DeltaBinaryPacked),
        &wrap_i32,
    )
    .unwrap();
    assert_eq!(
        col.read::<Vec<Option<i32>>>().unwrap(),
        [Some(i32::MAX), Some(i32::MIN)]
    );

    for bad_min_delta in [i64::from(u32::MAX) + 1, -i64::from(u32::MAX) - 1] {
        let mut raw = vec![0x80, 1, 4, 2, 0];
        encode_zigzag_i64(bad_min_delta, &mut raw);
        raw.extend_from_slice(&[0, 0, 0, 0]);
        let err = decode_page(
            spec(2, PhysicalType::Int32, Encoding::DeltaBinaryPacked),
            &raw,
        )
        .expect_err("out-of-range INT32 min_delta must fail");
        assert_eq!(err.stage(), Some(Stage::Encoding));
    }

    for bad_bw in [34u8, 64] {
        let mut raw = vec![0x80, 1, 4, 2, 0, 0, bad_bw, 0, 0, 0];
        raw.resize(raw.len() + (32usize * bad_bw as usize).div_ceil(8), 0);
        let err = decode_page(
            spec(2, PhysicalType::Int32, Encoding::DeltaBinaryPacked),
            &raw,
        )
        .expect_err("INT32 bit width > 33 must fail");
        assert_eq!(err.stage(), Some(Stage::Encoding));
    }

    // Valid INT32 bit width = 32 succeeds.
    let mut bw32 = vec![0x80, 1, 4, 2, 0, 0, 32, 0, 0, 0];
    bw32.extend_from_slice(&7u32.to_le_bytes());
    bw32.resize(bw32.len() + 31 * 4, 0);
    let col = decode_page(
        spec(2, PhysicalType::Int32, Encoding::DeltaBinaryPacked),
        &bw32,
    )
    .unwrap();
    assert_eq!(col.read::<Vec<Option<i32>>>().unwrap(), [Some(0), Some(7)]);

    // 4. Truncated DELTA header and miniblock report Stage::Encoding (not Stage::Footer).
    for trunc in [&[0x80u8][..], &[0x80, 1, 4, 2, 0, 0, 8, 0, 0, 0][..]] {
        let err = decode_page(
            spec(2, PhysicalType::Int32, Encoding::DeltaBinaryPacked),
            trunc,
        )
        .expect_err("truncated DELTA must fail");
        assert_eq!(err.stage(), Some(Stage::Encoding));
    }
}

#[test]
fn all_null_page_validation_and_rle_repeat_bit_width() {
    let all_null_def = encode_v1_def_levels(&[false, false]);
    let opt_spec = |pt, encoding| SinglePageSpec {
        repetition: Repetition::Optional,
        ..spec(2, pt, encoding)
    };

    // Unsupported (encoding, physical_type) pairings fail even when all-null with empty payload.
    for (pt, enc) in [
        (PhysicalType::Int32, Encoding::Rle),
        (PhysicalType::Int32, Encoding::DeltaByteArray),
        (PhysicalType::Float, Encoding::DeltaByteArray),
        (PhysicalType::Float, Encoding::DeltaBinaryPacked),
        (PhysicalType::Int32, Encoding::DeltaLengthByteArray),
    ] {
        let err = decode_page(opt_spec(pt, enc), &all_null_def)
            .expect_err("all-null page with unsupported encoding/type must fail");
        assert_eq!(err.kind(), crate::ErrorKind::Unsupported, "{pt:?}/{enc:?}");
    }

    // Dictionary encodings without a dictionary page fail even when all-null with empty payload.
    for enc in [Encoding::RleDictionary, Encoding::PlainDictionary] {
        decode_page(opt_spec(PhysicalType::Int32, enc), &all_null_def)
            .expect_err("all-null dictionary page without dictionary must fail");
    }

    // Non-empty corrupt payloads on all-null pages fail for RLE, DELTA_LENGTH_BYTE_ARRAY,
    // DELTA_BYTE_ARRAY, and RLE_DICTIONARY (even with a dictionary page present).
    for (pt, enc, junk) in [
        (PhysicalType::Boolean, Encoding::Rle, &[0xFFu8, 0xFF][..]),
        (
            PhysicalType::Boolean,
            Encoding::Rle,
            &[0x01, 0x00, 0x00, 0x00, 0xFF][..],
        ),
        (
            PhysicalType::ByteArray,
            Encoding::DeltaLengthByteArray,
            &[0xFF, 0xFF][..],
        ),
        (
            PhysicalType::ByteArray,
            Encoding::DeltaByteArray,
            &[0xFF, 0xFF][..],
        ),
    ] {
        let mut payload = all_null_def.clone();
        payload.extend_from_slice(junk);
        decode_page(opt_spec(pt, enc), &payload)
            .expect_err("all-null page with corrupt payload must fail");
    }

    // Valid all-null pages with empty payloads succeed.
    for (pt, enc) in [
        (PhysicalType::Boolean, Encoding::Rle),
        (PhysicalType::Int32, Encoding::DeltaBinaryPacked),
        (PhysicalType::ByteArray, Encoding::DeltaLengthByteArray),
        (PhysicalType::ByteArray, Encoding::DeltaByteArray),
    ] {
        let col = decode_page(opt_spec(pt, enc), &all_null_def).unwrap();
        assert_eq!(col.values().len(), 0);
    }

    // RLE_DICTIONARY with a dictionary page: empty or 1-byte bit_width succeeds,
    // while invalid bit_width (> 32) or trailing bytes fail.
    let dict_bytes = 7i32.to_le_bytes();
    let dict_page = wrap_dict_page(dict_bytes.len(), &dict_bytes, 1, Encoding::Plain);
    let make_dict_file = |val_tail: &[u8]| {
        let mut payload = all_null_def.clone();
        payload.extend_from_slice(val_tail);
        let (data_page, data_uncomp, _) =
            wrap_data_page_v1(payload.len(), &payload, 2, Encoding::RleDictionary);
        let mut combined = dict_page.clone();
        combined.extend_from_slice(&data_page);
        let mut b = ParquetFixtureBuilder::new();
        b.set_schema(vec![
            FixtureSchema::group("schema", Repetition::Required, 1),
            FixtureSchema::leaf("x", PhysicalType::Int32, Repetition::Optional),
        ]);
        let start = b.len();
        let offset = b.write_page_bytes(&combined);
        b.push_row_group(
            start,
            2,
            combined.len() as i64,
            vec![FixtureChunk {
                pt: PhysicalType::Int32,
                path: vec!["x".into()],
                codec: CompressionCodec::Uncompressed,
                encoding: Encoding::RleDictionary,
                offset,
                uncomp: dict_bytes.len() + data_uncomp,
                comp: combined.len(),
                num_values: 2,
                min_value: None,
                max_value: None,
                null_count: Some(2),
            }],
        );
        b.finish().0
    };
    assert_eq!(
        decode_leaves(&make_dict_file(&[]), 0, &[0])
            .unwrap()
            .take(0)
            .unwrap()
            .values()
            .len(),
        0
    );
    assert_eq!(
        decode_leaves(&make_dict_file(&[1]), 0, &[0])
            .unwrap()
            .take(0)
            .unwrap()
            .values()
            .len(),
        0
    );
    decode_leaves(&make_dict_file(&[33]), 0, &[0])
        .expect_err("all-null RLE_DICTIONARY with bit_width > 32 must fail");
    decode_leaves(&make_dict_file(&[1, 0xFF]), 0, &[0])
        .expect_err("all-null RLE_DICTIONARY with trailing bytes must fail");

    // RLE repeat values exceeding bit_width are rejected at every width < 32.
    for (bw, val) in [(1u8, 2u32), (3, 8), (7, 128), (9, 512)] {
        let mut stream = Vec::new();
        encode_uleb128(2, &mut stream); // repeat run count = 1
        stream.extend_from_slice(&val.to_le_bytes()[..usize::from(bw).div_ceil(8)]);
        let runs = RleRuns::new(&stream, bw, 1).unwrap();
        let err = runs
            .for_each(|_| Ok(()))
            .expect_err("RLE repeat value >= 1 << bw must fail");
        assert!(err.to_string().contains("exceeds bit_width"), "{err}");
    }
}

#[test]
fn repeated_level_structural_validation_and_v1_v2_page_boundaries() {
    fn encode_v1_levels(levels: &[u16], max: u16) -> Vec<u8> {
        let bw = usize::from(bits_required(max));
        let mut rle = Vec::new();
        for &lvl in levels {
            encode_uleb128(2, &mut rle); // repeat run count = 1
            rle.extend_from_slice(&u32::from(lvl).to_le_bytes()[..bw.div_ceil(8)]);
        }
        let mut out = (rle.len() as u32).to_le_bytes().to_vec();
        out.extend_from_slice(&rle);
        out
    }

    fn v1_page(rep: &[u16], max_rep: u16, def: &[u16], max_def: u16, vals: &[i32]) -> Vec<u8> {
        let mut payload = encode_v1_levels(rep, max_rep);
        payload.extend_from_slice(&encode_v1_levels(def, max_def));
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        wrap_data_page_v1(payload.len(), &payload, rep.len(), Encoding::Plain).0
    }

    fn build_nested_file(
        schema: Vec<FixtureSchema>,
        path: Vec<String>,
        pages: &[u8],
        num_values: usize,
        num_rows: i64,
    ) -> Vec<u8> {
        let mut b = ParquetFixtureBuilder::new();
        b.set_schema(schema);
        let start = b.len();
        let offset = b.write_page_bytes(pages);
        b.push_row_group(
            start,
            num_rows,
            pages.len() as i64,
            vec![FixtureChunk {
                pt: PhysicalType::Int32,
                path,
                codec: CompressionCodec::Uncompressed,
                encoding: Encoding::Plain,
                offset,
                uncomp: pages.len(),
                comp: pages.len(),
                num_values,
                min_value: None,
                max_value: None,
                null_count: None,
            }],
        );
        b.finish().0
    }

    let simple_rep_schema = || {
        vec![
            FixtureSchema::group("schema", Repetition::Required, 1),
            FixtureSchema::leaf("x", PhysicalType::Int32, Repetition::Repeated),
        ]
    };

    // 1. Legitimate DataPageV1 row continuation across page boundaries succeeds.
    let mut v1_cont = v1_page(&[0, 1], 1, &[1, 1], 1, &[10, 20]);
    v1_cont.extend_from_slice(&v1_page(&[1, 0], 1, &[1, 1], 1, &[30, 40]));
    let file = build_nested_file(simple_rep_schema(), vec!["x".into()], &v1_cont, 4, 2);
    let col = decode_leaves(&file, 0, &[0]).unwrap().take(0).unwrap();
    assert!(matches!(
        col.values(),
        TypedValues::Int32(v) if v.as_slice() == [10, 20, 30, 40]
    ));

    // 2. Invalid DataPageV1 continuation from an absent repeated ancestor across pages fails.
    let mut v1_bad_cont = v1_page(&[0], 1, &[0], 1, &[]);
    v1_bad_cont.extend_from_slice(&v1_page(&[1], 1, &[1], 1, &[10]));
    let file = build_nested_file(simple_rep_schema(), vec!["x".into()], &v1_bad_cont, 2, 1);
    decode_leaves(&file, 0, &[0])
        .expect_err("V1 page continuing absent repeated ancestor across page boundary must fail");

    // 3. Invalid (rep, def) within a single page: (0,0) then (1,1), or (0,1) then (1,0).
    for (rep, def, vals) in [
        (&[0u16, 1][..], &[0u16, 1][..], &[10i32][..]),
        (&[0, 1], &[1, 0], &[10]),
    ] {
        let p = v1_page(rep, 1, def, 1, vals);
        let file = build_nested_file(simple_rep_schema(), vec!["x".into()], &p, 2, 1);
        decode_leaves(&file, 0, &[0])
            .expect_err("invalid (rep, def) on repeated leaf must fail during decode");
    }

    // 4. 3-level optional LIST (max_rep=1, max_def=3, repeated_def_levels=[2]):
    //    empty list (def=1) followed by rep=1, def=3 must fail.
    let list_schema = vec![
        FixtureSchema::group("schema", Repetition::Required, 1),
        FixtureSchema::group("a", Repetition::Optional, 1),
        FixtureSchema::group("list", Repetition::Repeated, 1),
        FixtureSchema::leaf("element", PhysicalType::Int32, Repetition::Optional),
    ];
    let bad_list = v1_page(&[0, 1], 1, &[1, 3], 3, &[42]);
    let file = build_nested_file(
        list_schema,
        vec!["a".into(), "list".into(), "element".into()],
        &bad_list,
        2,
        1,
    );
    decode_leaves(&file, 0, &[0])
        .expect_err("continuing empty optional LIST (def=1 < threshold 2) must fail");

    // 5. 2-level nested repeated (max_rep=2, max_def=2, repeated_def_levels=[1, 2]):
    //    valid [[], [1, 2]] succeeds; invalid rep=2 after empty inner list (def=1) fails.
    let nested_schema = || {
        vec![
            FixtureSchema::group("schema", Repetition::Required, 1),
            FixtureSchema::group("outer", Repetition::Repeated, 1),
            FixtureSchema::leaf("inner", PhysicalType::Int32, Repetition::Repeated),
        ]
    };
    let ok_nested = v1_page(&[0, 1, 2], 2, &[1, 2, 2], 2, &[1, 2]);
    let file = build_nested_file(
        nested_schema(),
        vec!["outer".into(), "inner".into()],
        &ok_nested,
        3,
        1,
    );
    let col = decode_leaves(&file, 0, &[0]).unwrap().take(0).unwrap();
    assert!(matches!(col.values(), TypedValues::Int32(v) if v.as_slice() == [1, 2]));

    let bad_nested = v1_page(&[0, 2], 2, &[1, 2], 2, &[1]);
    let file = build_nested_file(
        nested_schema(),
        vec!["outer".into(), "inner".into()],
        &bad_nested,
        2,
        1,
    );
    decode_leaves(&file, 0, &[0])
        .expect_err("rep=2 continuing empty inner repeated field (def=1 < 2) must fail");

    // 6. into_row_grouped_strings_at validates entry_level in 1..=max_def and (rep, def).
    let valid_manual = || {
        DecodedColumn::new(
            TypedValues::ByteArray(ByteArrayBuffer::from_slices(["a"]).unwrap()),
            Levels::Repeated {
                repeated_def_level: None,
                max_def: 2,
                max_rep: 1,
                rep: vec![0, 1],
                def: vec![1, 2],
            },
        )
        .unwrap()
    };
    for bad_entry in [0u16, 3] {
        let err = valid_manual()
            .into_row_grouped_strings_at(1, bad_entry)
            .unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::InvalidInput);
    }
    // With entry_level=2, slot 0 has def=1 (< 2) so slot 1 (rep=1) continues an absent entry.
    let err = valid_manual()
        .into_row_grouped_strings_at(1, 2)
        .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::InvalidInput);
    // With entry_level=1, slot 0 (def=1) is a null entry and slot 1 (def=2) is "a".
    assert_eq!(
        valid_manual().into_row_grouped_strings_at(1, 1).unwrap(),
        vec![vec![None, Some("a".to_string())]]
    );
}

#[test]
fn plain_data_pages_must_consume_their_whole_payload() {
    let int32 = spec(1, PhysicalType::Int32, Encoding::Plain);
    let col = decode_page(int32, &5i32.to_le_bytes()).unwrap();
    assert_eq!(col.read::<Vec<Option<i64>>>().unwrap(), [Some(5)]);
    // Nullable PLAIN data pages may carry trailing padding bytes (e.g. fastparquet writes
    // full-length buffers including null slots), so data-page trailing bytes are tolerated.
    for extra in [&6i32.to_le_bytes()[..], &[0]] {
        let payload = [&5i32.to_le_bytes()[..], extra].concat();
        let col = decode_page(int32, &payload).unwrap();
        assert_eq!(col.read::<Vec<Option<i64>>>().unwrap(), [Some(5)]);
    }

    // Booleans occupy whole bytes: 3 values in 1 byte (with 5 padding bits) is exact.
    let bools = spec(3, PhysicalType::Boolean, Encoding::Plain);
    decode_page(bools, &[0b1111_1101]).unwrap();
    let nine = spec(9, PhysicalType::Boolean, Encoding::Plain);
    decode_page(nine, &[0xff, 0x01]).unwrap();

    let bytes = spec(1, PhysicalType::ByteArray, Encoding::Plain);
    decode_page(bytes, &[1, 0, 0, 0, b'a']).unwrap();
    decode_page(bytes, &[1, 0, 0, 0, b'a', b'b']).unwrap();
    let flba = SinglePageSpec {
        type_length: Some(2),
        ..spec(1, PhysicalType::FixedLenByteArray, Encoding::Plain)
    };
    decode_page(flba, &[1, 2]).unwrap();
    decode_page(flba, &[1, 2, 3]).unwrap();

    // V1 levels precede the values; trailing padding after values is tolerated (fastparquet).
    let optional = SinglePageSpec {
        repetition: Repetition::Optional,
        ..spec(2, PhysicalType::Int32, Encoding::Plain)
    };
    let levels = [2, 0, 0, 0, 3, 1]; // bit-packed [present, null]
    let payload = [&levels[..], &9i32.to_le_bytes()].concat();
    assert_eq!(
        decode_page(optional, &payload)
            .unwrap()
            .read::<Vec<Option<i64>>>()
            .unwrap(),
        [Some(9), None]
    );
    assert_eq!(
        decode_page(optional, &[&payload[..], &[0; 4]].concat())
            .unwrap()
            .read::<Vec<Option<i64>>>()
            .unwrap(),
        [Some(9), None]
    );
}

#[test]
fn plain_dictionary_pages_must_consume_their_whole_payload() {
    let make = |pt: PhysicalType, dict_bytes: &[u8], dict_len: usize| {
        let dict_page = wrap_dict_page(dict_bytes.len(), dict_bytes, dict_len, Encoding::Plain);
        let payload = [1u8, 2, 0]; // bit width 1, one repeat of index 0
        let (data_page, data_uncomp, _) =
            wrap_data_page_v1(payload.len(), &payload, 1, Encoding::RleDictionary);
        let combined = [dict_page, data_page].concat();
        let mut b = ParquetFixtureBuilder::new();
        b.set_schema(vec![
            FixtureSchema::group("schema", Repetition::Required, 1),
            FixtureSchema::leaf("x", pt, Repetition::Required),
        ]);
        let start = b.len();
        let offset = b.write_page_bytes(&combined);
        b.push_row_group(
            start,
            1,
            combined.len() as i64,
            vec![FixtureChunk {
                pt,
                path: vec!["x".into()],
                codec: CompressionCodec::Uncompressed,
                encoding: Encoding::RleDictionary,
                offset,
                uncomp: dict_bytes.len() + data_uncomp,
                comp: combined.len(),
                num_values: 1,
                min_value: None,
                max_value: None,
                null_count: Some(0),
            }],
        );
        decode_leaves(&b.finish().0, 0, &[0]).map(|mut c| c.take(0).unwrap())
    };
    let col = make(PhysicalType::Int32, &7i32.to_le_bytes(), 1).unwrap();
    assert_eq!(col.read::<Vec<Option<i64>>>().unwrap(), [Some(7)]);
    let surplus = [7i32.to_le_bytes(), 8i32.to_le_bytes()].concat();
    let err = make(PhysicalType::Int32, &surplus, 1).unwrap_err();
    assert!(err.to_string().contains("unused trailing bytes"), "{err}");

    make(PhysicalType::ByteArray, &[1, 0, 0, 0, b'a'], 1).unwrap();
    let err = make(PhysicalType::ByteArray, &[1, 0, 0, 0, b'a', 0], 1).unwrap_err();
    assert!(err.to_string().contains("unused trailing bytes"), "{err}");
}
