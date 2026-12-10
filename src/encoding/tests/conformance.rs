use super::*;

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
        assert_eq!(decode(cap).unwrap().into_flat_bytes().unwrap(), expected);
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
            .into_flat_i64()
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
            .into_flat_i64()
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
        assert_eq!(col.into_flat_i64().unwrap(), [None]);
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
    assert_eq!(col.into_flat_i64().unwrap(), [Some(42)]);
    for (nulls, rows) in [(2, 1), (-1, 1), (1, -1), (1, 2)] {
        assert!(matches!(
            decode_v2(CompressionCodec::Uncompressed, None, &[], 0, nulls, rows),
            Err(ParquetError::Corrupt { .. })
        ));
    }
}

#[test]
#[cfg(feature = "zstd")]
fn v2_empty_zstd_frame_and_truncated_streams() {
    let frame =
        ruzstd::encoding::compress_to_vec(&[][..], ruzstd::encoding::CompressionLevel::Fastest);
    for flag in [None, Some(true)] {
        let decode = |bytes: &[u8], len| decode_v2(CompressionCodec::Zstd, flag, bytes, len, 1, 1);
        assert_eq!(decode(&frame, 0).unwrap().into_flat_i64().unwrap(), [None]);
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
            col.into_flat_int96().unwrap(),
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
        decode_page(spec, &raw).unwrap().into_flat_bytes().unwrap(),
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
