use std::time::{Duration, Instant};

use super::*;
use crate::compact::{CompactType, CompactWriter};
use crate::memory::{BoundedPool, Unbounded};
use crate::metadata::PARQUET_MAGIC;
use crate::test_support::decode_leaves;
use crate::{DecodeOptions, FileMetaData, ParquetFile, Repetition};

fn unbounded() -> Reservation {
    Reservation::reserve(&Unbounded, 0).unwrap()
}

fn decode_with_cap(
    leaf: &LeafColumn,
    cm: &ColumnMetaData,
    chunk: &[u8],
    cap: usize,
) -> Result<DecodedColumn, ParquetError> {
    decode_column_chunk(
        leaf,
        cm,
        chunk,
        &DecodeOptions::new().with_max_column_bytes(cap),
        &mut unbounded(),
        None,
        &mut PageDecompressor::default(),
    )
}

fn admission(reservation: &mut Reservation) -> Admission<'_> {
    Admission {
        reservation,
        reserved: 0,
        observed: 0,
        grown: 0,
    }
}

fn encode_uleb128(mut v: u32, dst: &mut Vec<u8>) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        dst.push(b);
        if v == 0 {
            break;
        }
    }
}

fn encode_zigzag_i64(v: i64, dst: &mut Vec<u8>) {
    let mut zz = ((v << 1) ^ (v >> 63)) as u64;
    loop {
        let mut b = (zz & 0x7f) as u8;
        zz >>= 7;
        if zz != 0 {
            b |= 0x80;
        }
        dst.push(b);
        if zz == 0 {
            break;
        }
    }
}

#[derive(Clone, Copy)]
struct SinglePageSpec {
    rg_num_rows: i64,
    col_num_values: i64,
    page_num_values: i32,
    repetition: Repetition,
    physical_type: PhysicalType,
    type_length: Option<i32>,
    encoding: Encoding,
}

/// Build a minimal single-column Parquet file with custom row-group/column/page counts,
/// schema metadata, encoding, and raw page payload.
fn build_single_page_parquet(spec: SinglePageSpec, page_raw: &[u8]) -> Vec<u8> {
    build_single_page_with_levels(spec, page_raw, Encoding::Rle, Encoding::Rle)
}

fn build_single_page_with_levels(
    spec: SinglePageSpec,
    page_raw: &[u8],
    def: Encoding,
    rep: Encoding,
) -> Vec<u8> {
    let SinglePageSpec {
        page_num_values,
        encoding,
        ..
    } = spec;
    let mut file = Vec::from(*PARQUET_MAGIC);
    let data_off = file.len() as i64;

    let mut dp_hdr = CompactWriter::new();
    let mut l = 0i16;
    dp_hdr.write_i32_field(&mut l, 1, 0); // DATA_PAGE
    dp_hdr.write_i32_field(&mut l, 2, page_raw.len() as i32);
    dp_hdr.write_i32_field(&mut l, 3, page_raw.len() as i32);
    dp_hdr.write_field_hdr(&mut l, 5, CompactType::Struct);
    let mut dh = 0i16;
    dp_hdr.write_i32_field(&mut dh, 1, page_num_values);
    dp_hdr.write_i32_field(&mut dh, 2, i32::from(encoding));
    dp_hdr.write_i32_field(&mut dh, 3, i32::from(def));
    dp_hdr.write_i32_field(&mut dh, 4, i32::from(rep));
    dp_hdr.write_stop();
    dp_hdr.write_stop();
    file.extend_from_slice(&dp_hdr.buf);
    file.extend_from_slice(page_raw);
    finish_pages_file(file, data_off, data_off, None, None, spec)
}

/// Append footer metadata for a file whose column chunk (all pages, headers included) spans
/// `chunk_start..file.len()`. `declared_uncompressed` overrides `total_uncompressed_size`.
fn finish_pages_file(
    mut file: Vec<u8>,
    chunk_start: i64,
    data_page_off: i64,
    dict_off: Option<i64>,
    declared_uncompressed: Option<i64>,
    spec: SinglePageSpec,
) -> Vec<u8> {
    let SinglePageSpec {
        rg_num_rows,
        col_num_values,
        repetition,
        physical_type,
        type_length,
        encoding,
        ..
    } = spec;
    let data_off = chunk_start;
    let total_comp = file.len() as i64 - data_off;

    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2);
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 2);
    // root
    let mut sl = 0i16;
    fmd.write_str_field(&mut sl, 4, "schema");
    fmd.write_i32_field(&mut sl, 5, 1);
    fmd.write_stop();
    // geometry column
    let mut sl = 0i16;
    fmd.write_i32_field(&mut sl, 1, i32::from(physical_type));
    if let Some(tlen) = type_length {
        fmd.write_i32_field(&mut sl, 2, tlen);
    }
    fmd.write_i32_field(&mut sl, 3, repetition as i32);
    fmd.write_str_field(&mut sl, 4, "geometry");
    fmd.write_stop();

    fmd.write_i64_field(&mut fl, 3, rg_num_rows);
    fmd.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 1);
    let mut rl = 0i16;
    fmd.write_field_hdr(&mut rl, 1, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 1);
    let mut cc = 0i16;
    fmd.write_i64_field(&mut cc, 2, data_off);
    fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
    let mut cm = 0i16;
    fmd.write_i32_field(&mut cm, 1, i32::from(physical_type));
    fmd.write_field_hdr(&mut cm, 2, CompactType::List);
    fmd.write_list_header(CompactType::I32, 1);
    fmd.write_i32(i32::from(encoding));
    fmd.write_field_hdr(&mut cm, 3, CompactType::List);
    fmd.write_list_header(CompactType::Binary, 1);
    fmd.write_binary(b"geometry");
    fmd.write_i32_field(&mut cm, 4, i32::from(CompressionCodec::Uncompressed));
    fmd.write_i64_field(&mut cm, 5, col_num_values);
    fmd.write_i64_field(&mut cm, 6, declared_uncompressed.unwrap_or(total_comp));
    fmd.write_i64_field(&mut cm, 7, total_comp);
    fmd.write_i64_field(&mut cm, 9, data_page_off);
    if let Some(d) = dict_off {
        fmd.write_i64_field(&mut cm, 11, d);
    }
    fmd.write_stop();
    fmd.write_stop();
    fmd.write_i64_field(&mut rl, 2, total_comp);
    fmd.write_i64_field(&mut rl, 3, rg_num_rows);
    fmd.write_stop();
    fmd.write_stop();

    let meta_bytes = fmd.buf;
    file.extend_from_slice(&meta_bytes);
    file.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    file.extend_from_slice(PARQUET_MAGIC);
    file
}

#[test]
fn v1_bit_packed_levels_and_short_delta_count() {
    let spec = SinglePageSpec {
        rg_num_rows: 8,
        col_num_values: 8,
        page_num_values: 8,
        repetition: Repetition::Optional,
        physical_type: PhysicalType::Int32,
        type_length: None,
        encoding: Encoding::Plain,
    };
    let decode = |file: Vec<u8>| decode_leaves(&file, 0, &[0]);
    let mut payload = vec![0; 33];
    payload[0] = 0xff;
    let mut cols = decode(build_single_page_with_levels(
        spec,
        &payload,
        Encoding::BitPacked,
        Encoding::Rle,
    ))
    .unwrap();
    assert_eq!(cols.read::<Vec<Option<i64>>>(0).unwrap(), [Some(0); 8]);

    // Repeated pairs with BIT_PACKED repetition levels and RLE definition levels.
    let repeated = SinglePageSpec {
        repetition: Repetition::Repeated,
        rg_num_rows: 4,
        ..spec
    };
    let mut payload = vec![0x55, 2, 0, 0, 0, 16, 1];
    payload.extend([0; 32]);
    let cols = decode(build_single_page_with_levels(
        repeated,
        &payload,
        Encoding::Rle,
        Encoding::BitPacked,
    ))
    .unwrap();
    let levels = cols.column(0).unwrap().levels();
    assert_eq!(levels.rep_levels().unwrap(), [0, 1, 0, 1, 0, 1, 0, 1]);
    assert_eq!(levels.def_levels().unwrap(), [1; 8]);

    let bytes = [0x05, 0x39, 0x77]; // 0..8 in three-bit, MSB-first order
    let mut cur = bytes.as_slice();
    let mut levels = Vec::new();
    let at_max = LevelBytes::take_v1(&mut cur, Encoding::BitPacked, 7, 8)
        .unwrap()
        .unwrap()
        .decode_into(7, 8, None, &mut levels)
        .unwrap();
    assert_eq!(levels, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(at_max, 1);
    assert!(cur.is_empty());

    let spec = SinglePageSpec {
        rg_num_rows: 2,
        col_num_values: 2,
        page_num_values: 2,
        repetition: Repetition::Required,
        physical_type: PhysicalType::Int32,
        type_length: None,
        encoding: Encoding::DeltaBinaryPacked,
    };
    let err = decode(build_single_page_parquet(spec, &[0x80, 1, 4, 1, 14])).unwrap_err();
    assert!(
        err.to_string()
            .contains("total_count 1 does not match expected 2")
    );
}

#[test]
fn rejects_tiny_parquet_with_huge_page_num_values_and_rle_repeat_run() {
    // Crafted ~252-byte Parquet file with OPTIONAL BYTE_ARRAY column, huge page
    // num_values, and a single RLE repeat run of 1s (all non-null) with 0 value bytes.
    for &(rg_rows, col_vals, page_vals) in &[
        (1i64, 1i64, 1i32 << 27),             // page > column chunk remaining
        (1i64 << 27, 1i64 << 27, 1i32 << 27), // all declared 2^27 (> cap)
        (1i64 << 20, 1i64 << 20, 1i32 << 20), // within MAX_PAGE_VALUES, caught by payload cap
        (1i64, 10i64, 10i32),                 // non-repeated col_num_values > rg.num_rows
    ] {
        let mut rle = Vec::new();
        encode_uleb128((page_vals as u32) << 1, &mut rle); // repeat run of `page_vals`
        rle.push(1u8); // def_level = 1 (non-null)

        let mut page_raw = Vec::new();
        page_raw.extend_from_slice(&(rle.len() as u32).to_le_bytes());
        page_raw.extend_from_slice(&rle);

        let file = build_single_page_parquet(
            SinglePageSpec {
                rg_num_rows: rg_rows,
                col_num_values: col_vals,
                page_num_values: page_vals,
                repetition: Repetition::Optional,
                physical_type: PhysicalType::ByteArray,
                type_length: None,
                encoding: Encoding::Plain,
            },
            &page_raw,
        );
        assert!(
            file.len() < 300,
            "crafted file should stay tiny, got {}",
            file.len()
        );
        let start = Instant::now();
        let err = decode_leaves(&file, 0, &[0]).unwrap_err();
        assert_eq!(
            err.kind(),
            if col_vals > MAX_COLUMN_CHUNK_VALUES as i64 {
                crate::ErrorKind::LimitExceeded
            } else {
                crate::ErrorKind::Corrupt
            }
        );
        assert!(start.elapsed() < Duration::from_millis(50));
    }
}

#[test]
fn rejects_required_page_with_huge_num_values_and_rle_bit_width_zero() {
    // Required column (no definition levels): must fail before allocating `def_levels`.
    for page_vals in [1i32 << 20, 1i32 << 27, i32::MAX] {
        let file = build_single_page_parquet(
            SinglePageSpec {
                rg_num_rows: page_vals as i64,
                col_num_values: page_vals as i64,
                page_num_values: page_vals,
                repetition: Repetition::Required,
                physical_type: PhysicalType::ByteArray,
                type_length: None,
                encoding: Encoding::Plain,
            },
            &[],
        );
        let start = Instant::now();
        let err = decode_leaves(&file, 0, &[0]).unwrap_err();
        assert_eq!(
            err.kind(),
            if page_vals as usize > MAX_COLUMN_CHUNK_VALUES {
                crate::ErrorKind::LimitExceeded
            } else {
                crate::ErrorKind::Corrupt
            }
        );
        assert!(start.elapsed() < Duration::from_millis(50));
    }

    // A bit_width == 0 RLE stream above MAX_PAGE_VALUES must fail.
    let err = RleRuns::new(&[], 0, 1 << 27).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
}

#[test]
fn rejects_delta_binary_packed_huge_total_count_and_invalid_headers() {
    // Crafted DELTA_BINARY_PACKED stream with total_count = u32::MAX and miniblock bit width 0.
    let mut delta = Vec::new();
    encode_uleb128(128, &mut delta); // block_size = 128
    encode_uleb128(4, &mut delta); // miniblocks_per_block = 4
    encode_uleb128(u32::MAX, &mut delta); // total_count = u32::MAX (32 GiB of i64 if unchecked)
    encode_zigzag_i64(0, &mut delta); // first_value = 0
    encode_zigzag_i64(0, &mut delta); // min_delta = 0
    delta.extend_from_slice(&[0, 0, 0, 0]); // 4 miniblocks with bit width 0

    let start = Instant::now();
    let err = decode_delta_binary_packed(&delta, 10).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));
    assert!(err.to_string().contains("does not match expected"));
    assert!(start.elapsed() < Duration::from_millis(50));

    // Same payload inside a tiny Parquet file must fail cleanly without allocating.
    let file = build_single_page_parquet(
        SinglePageSpec {
            rg_num_rows: 10,
            col_num_values: 10,
            page_num_values: 10,
            repetition: Repetition::Required,
            physical_type: PhysicalType::Int64,
            type_length: None,
            encoding: Encoding::DeltaBinaryPacked,
        },
        &delta,
    );
    let err = decode_leaves(&file, 0, &[0]).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));

    // Invalid block/miniblock geometry, including a 16-value miniblock.
    for &(bs, mb) in &[
        (0u32, 4u32),
        (128, 0),
        (64, 2),
        (129, 3),
        (128, 3),
        (128, 8),
    ] {
        let mut bad = Vec::new();
        encode_uleb128(bs, &mut bad);
        encode_uleb128(mb, &mut bad);
        encode_uleb128(2, &mut bad);
        encode_zigzag_i64(0, &mut bad);
        let err = decode_delta_binary_packed(&bad, 2).unwrap_err();
        assert!(matches!(err, ParquetError::Corrupt { .. }));
    }

    // Invalid miniblock bit width > 64 must return Format error (no shift panic)
    let mut bad_bw = Vec::new();
    encode_uleb128(128, &mut bad_bw);
    encode_uleb128(4, &mut bad_bw);
    encode_uleb128(2, &mut bad_bw);
    encode_zigzag_i64(0, &mut bad_bw);
    encode_zigzag_i64(0, &mut bad_bw);
    bad_bw.extend_from_slice(&[65, 0, 0, 0]);
    let err = decode_delta_binary_packed(&bad_bw, 2).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));

    // Valid DELTA_BINARY_PACKED round-trip: [10, 12, 14, 16, 18] (constant delta +2, bw = 0)
    let mut valid = Vec::new();
    encode_uleb128(128, &mut valid);
    encode_uleb128(4, &mut valid);
    encode_uleb128(5, &mut valid);
    encode_zigzag_i64(10, &mut valid);
    encode_zigzag_i64(2, &mut valid); // min_delta = 2
    valid.extend_from_slice(&[0, 0, 0, 0]);
    let (vals, used) = decode_delta_binary_packed(&valid, 5).unwrap();
    assert_eq!(vals, vec![10, 12, 14, 16, 18]);
    assert_eq!(used, valid.len());
}

#[test]
fn rejects_delta_byte_array_prefix_overflow_before_allocation() {
    // `plen` from DELTA_BINARY_PACKED must be validated against
    // `prev.len()` BEFORE `Vec::with_capacity(plen + suf.len())`.
    let mut buf = Vec::new();
    // prefixes: [0, 1_000_000_000_000_000] (min_delta = 10^15, bw = 0)
    encode_uleb128(128, &mut buf);
    encode_uleb128(4, &mut buf);
    encode_uleb128(2, &mut buf);
    encode_zigzag_i64(0, &mut buf);
    encode_zigzag_i64(1_000_000_000_000_000, &mut buf);
    buf.extend_from_slice(&[0, 0, 0, 0]);
    // suffixes: lengths [1, 1] + bytes "ab"
    encode_uleb128(128, &mut buf);
    encode_uleb128(4, &mut buf);
    encode_uleb128(2, &mut buf);
    encode_zigzag_i64(1, &mut buf);
    encode_zigzag_i64(0, &mut buf);
    buf.extend_from_slice(&[0, 0, 0, 0]);
    buf.extend_from_slice(b"ab");

    let err = decode_delta_byte_array(
        &buf,
        2,
        None,
        &mut ByteArrayBuffer::new(),
        false,
        usize::MAX,
        &mut admission(&mut unbounded()),
    )
    .unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));
    // Out-of-u32 prefixes are rejected during decode instead of wrapping.
    assert!(err.to_string().contains("exceeds u32::MAX"), "{err}");
}

#[test]
fn rejects_negative_delta_byte_array_lengths() {
    let mut buf = Vec::new();
    // prefixes [0, 0]
    encode_uleb128(128, &mut buf);
    encode_uleb128(4, &mut buf);
    encode_uleb128(2, &mut buf);
    encode_zigzag_i64(0, &mut buf);
    encode_zigzag_i64(0, &mut buf);
    buf.extend_from_slice(&[0, 0, 0, 0]);
    // lengths [-1, -1]
    encode_uleb128(128, &mut buf);
    encode_uleb128(4, &mut buf);
    encode_uleb128(2, &mut buf);
    encode_zigzag_i64(-1, &mut buf);
    encode_zigzag_i64(0, &mut buf);
    buf.extend_from_slice(&[0, 0, 0, 0]);

    let err = decode_delta_byte_array(
        &buf,
        2,
        None,
        &mut ByteArrayBuffer::new(),
        false,
        usize::MAX,
        &mut admission(&mut unbounded()),
    )
    .unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));
    assert!(err.to_string().contains("negative or exceeds"), "{err}");
}

#[test]
fn rejects_plain_byte_array_and_fixed_len_oversized_counts() {
    // Dictionary / plain BYTE_ARRAY and FIXED_LEN_BYTE_ARRAY
    // must validate count against payload bytes (and reject flen == 0) before allocating.
    let err =
        decode_plain_values(PhysicalType::ByteArray, None, &[0u8; 16], 1_000_000).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));

    // FIXED_LEN_BYTE_ARRAY with type_length = None or Some(0) and count > 0
    for tlen in [None, Some(0)] {
        let err = decode_plain_values(PhysicalType::FixedLenByteArray, tlen, &[0u8; 16], 1_000_000)
            .unwrap_err();
        assert!(matches!(err, ParquetError::Corrupt { .. }));
    }

    // FIXED_LEN_BYTE_ARRAY with valid type_length but truncated payload
    let err = decode_plain_values(
        PhysicalType::FixedLenByteArray,
        Some(16),
        &[0u8; 16],
        1_000_000,
    )
    .unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));
}

#[test]
fn cumulative_dict_byte_array_cap_and_uncompressed_len_check_1688() {
    let dict = ByteArrayBuffer::from_slices([b"abcdefgh"]).unwrap();
    let mut out = ByteArrayBuffer::new();
    let mut reservation = unbounded();
    let mut admission = admission(&mut reservation);
    let mut decoded_bytes = 0usize;
    let entry_cost = 8 + 4;
    let cap = entry_cost + 4;
    let index_zero = RleRuns::new(&[2, 0], 1, 1).unwrap(); // one repeat of index 0
    let mut page = |out: &mut ByteArrayBuffer, decoded_bytes: &mut usize| {
        extend_dict_bytes(
            out,
            &dict,
            index_zero,
            &mut admission,
            decoded_bytes,
            cap,
            2,
        )
    };
    // First page fits within cap.
    page(&mut out, &mut decoded_bytes).expect("first page fits cap");
    assert_eq!(decoded_bytes, entry_cost);
    // Second page individually fits cap, but cumulative 2 * entry_cost > cap must fail.
    let err = page(&mut out, &mut decoded_bytes).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
    assert_eq!(out.len(), 1, "a rejected page copies nothing");

    // Uncompressed page whose actual length != declared uncompressed_len must fail.
    let err = decompress_page(CompressionCodec::Uncompressed, &[1, 2, 3, 4], 2).unwrap_err();
    assert!(err.to_string().contains("does not match declared"));

    // Scalar cardinality rejects 1 decoded slot when row_group_num_rows == 2.
    let leaf = LeafColumn {
        leaf_index: 0,
        path: vec!["x".into()],
        physical_type: PhysicalType::Int32,
        type_length: None,
        converted_type: None,
        decimal_params: None,
        logical_type: None,
        max_def_level: 0,
        max_rep_level: 0,
        repeated_def_levels: Vec::new(),
    };
    let short = DecodedColumn::new(TypedValues::Int32(vec![42]), Levels::Required).unwrap();
    let err = validate_row_cardinality(&leaf, &short, 2).unwrap_err();
    assert!(
        err.to_string().contains("decoded 1 rows, expected 2"),
        "{err}"
    );
}

// ---- Phase 1 state-machine regressions ----

fn page_hdr(
    page_type: i32,
    size: usize,
    body: impl FnOnce(&mut CompactWriter, &mut i16),
) -> Vec<u8> {
    let mut h = CompactWriter::new();
    let mut l = 0i16;
    h.write_i32_field(&mut l, 1, page_type);
    h.write_i32_field(&mut l, 2, size as i32);
    h.write_i32_field(&mut l, 3, size as i32);
    body(&mut h, &mut l);
    h.write_stop();
    h.buf
}

fn dict_page(entries: &[Vec<u8>]) -> Vec<u8> {
    let mut raw = Vec::new();
    for e in entries {
        raw.extend_from_slice(&(e.len() as u32).to_le_bytes());
        raw.extend_from_slice(e);
    }
    let mut out = page_hdr(2, raw.len(), |h, l| {
        h.write_field_hdr(l, 7, CompactType::Struct);
        let mut d = 0i16;
        h.write_i32_field(&mut d, 1, entries.len() as i32);
        h.write_i32_field(&mut d, 2, i32::from(Encoding::Plain));
        h.write_stop();
    });
    out.extend_from_slice(&raw);
    out
}

/// Required BYTE_ARRAY data page: `count` copies of dictionary index 0.
fn dict_index_page(count: u32) -> Vec<u8> {
    let mut raw = vec![1u8];
    encode_uleb128(count << 1, &mut raw);
    raw.push(0);
    let mut out = page_hdr(0, raw.len(), |h, l| {
        h.write_field_hdr(l, 5, CompactType::Struct);
        let mut d = 0i16;
        h.write_i32_field(&mut d, 1, count as i32);
        h.write_i32_field(&mut d, 2, i32::from(Encoding::RleDictionary));
        h.write_i32_field(&mut d, 3, i32::from(Encoding::Rle));
        h.write_i32_field(&mut d, 4, i32::from(Encoding::Rle));
        h.write_stop();
    });
    out.extend_from_slice(&raw);
    out
}

fn dict_file(pages: &[Vec<u8>], rows: i64, declared_uncompressed: Option<i64>) -> Vec<u8> {
    let mut file = Vec::from(*PARQUET_MAGIC);
    let start = file.len() as i64;
    let dict_len = pages[0].len();
    for p in pages {
        file.extend_from_slice(p);
    }
    finish_pages_file(
        file,
        start,
        start + dict_len as i64,
        Some(start),
        declared_uncompressed,
        SinglePageSpec {
            rg_num_rows: rows,
            col_num_values: rows,
            page_num_values: 0,
            repetition: Repetition::Required,
            physical_type: PhysicalType::ByteArray,
            type_length: None,
            encoding: Encoding::RleDictionary,
        },
    )
}

fn parse(file: &[u8]) -> FileMetaData {
    ParquetFile::from_slice(file).unwrap().into_metadata()
}

fn chunk_of<'a>(meta: &FileMetaData, file: &'a [u8]) -> (&'a [u8], ColumnMetaData) {
    let cm = meta.row_groups[0].columns[0].meta_data.clone().unwrap();
    let r = cm.byte_range(file.len() as u64).unwrap();
    (r.slice(file).unwrap(), cm)
}

#[test]
fn underreported_total_uncompressed_size_decodes_and_grows_reservation() {
    let d = dict_page(&[b"abc".to_vec()]);
    let i = dict_index_page(2);
    let file = dict_file(&[d, i], 2, Some(8));

    // Honest writers that under-report `total_uncompressed_size` decode cleanly under Unbounded.
    let rg = decode_leaves(&file, 0, &[0]).unwrap();
    assert_eq!(rg.column(0).unwrap().num_slots(), 2);

    // A BoundedPool sized strictly to the under-reported estimate still rejects the excess
    // before decompression, releasing its reservation on error.
    let parquet = ParquetFile::from_slice(&file).unwrap();
    let estimate = parquet
        .plan(0, &[0])
        .unwrap()
        .admit(&Unbounded)
        .unwrap()
        .reserved_bytes();
    let tight = BoundedPool::new(estimate);
    let err = parquet
        .plan(0, &[0])
        .unwrap()
        .admit(&tight)
        .unwrap()
        .decode_slice(&file, &DecodeOptions::default())
        .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded, "{err}");
    assert_eq!(tight.live_bytes(), 0);

    // With headroom for the actual page sizes, the reservation grows and decoding succeeds.
    let generous = BoundedPool::new(estimate + 4096);
    let rg = parquet
        .plan(0, &[0])
        .unwrap()
        .admit(&generous)
        .unwrap()
        .decode_slice(&file, &DecodeOptions::default())
        .unwrap();
    assert!(rg.reserved_bytes() > estimate);
}

#[test]
fn rejects_second_dictionary_page() {
    let d = dict_page(&[b"abc".to_vec()]);
    let file = dict_file(&[d.clone(), d, dict_index_page(2)], 2, None);
    let err = decode_leaves(&file, 0, &[0]).unwrap_err();
    assert!(
        err.to_string().contains("multiple dictionary pages"),
        "{err}"
    );
}

fn plain_bytes_v1_page(values: &[&[u8]]) -> Vec<u8> {
    let mut raw = Vec::new();
    for v in values {
        raw.extend_from_slice(&(v.len() as u32).to_le_bytes());
        raw.extend_from_slice(v);
    }
    let mut out = page_hdr(0, raw.len(), |h, l| {
        h.write_field_hdr(l, 5, CompactType::Struct);
        let mut d = 0i16;
        h.write_i32_field(&mut d, 1, values.len() as i32);
        h.write_i32_field(&mut d, 2, i32::from(Encoding::Plain));
        h.write_i32_field(&mut d, 3, i32::from(Encoding::Rle));
        h.write_i32_field(&mut d, 4, i32::from(Encoding::Rle));
        h.write_stop();
    });
    out.extend_from_slice(&raw);
    out
}

fn plain_bytes_v2_page(values: &[&[u8]]) -> Vec<u8> {
    let mut raw = Vec::new();
    for v in values {
        raw.extend_from_slice(&(v.len() as u32).to_le_bytes());
        raw.extend_from_slice(v);
    }
    let mut out = page_hdr(3, raw.len(), |h, l| {
        h.write_field_hdr(l, 8, CompactType::Struct);
        let mut d = 0i16;
        h.write_i32_field(&mut d, 1, values.len() as i32);
        h.write_i32_field(&mut d, 2, 0);
        h.write_i32_field(&mut d, 3, values.len() as i32);
        h.write_i32_field(&mut d, 4, i32::from(Encoding::Plain));
        h.write_i32_field(&mut d, 5, 0);
        h.write_i32_field(&mut d, 6, 0);
        h.write_field_hdr(&mut d, 7, CompactType::BoolFalse);
        h.write_stop();
    });
    out.extend_from_slice(&raw);
    out
}

fn data_first_pages_file(pages: &[Vec<u8>], rows: i64) -> Vec<u8> {
    let mut file = Vec::from(*PARQUET_MAGIC);
    let start = file.len() as i64;
    for p in pages {
        file.extend_from_slice(p);
    }
    finish_pages_file(
        file,
        start,
        start,
        None,
        None,
        SinglePageSpec {
            rg_num_rows: rows,
            col_num_values: rows,
            page_num_values: 0,
            repetition: Repetition::Required,
            physical_type: PhysicalType::ByteArray,
            type_length: None,
            encoding: Encoding::RleDictionary,
        },
    )
}

#[test]
fn rejects_dictionary_page_after_data_page() {
    let d = dict_page(&[b"abc".to_vec()]);
    let idx = dict_index_page(1);
    let cases = [
        (
            "v1 non-empty + dict + dict-data",
            vec![plain_bytes_v1_page(&[b"x"]), d.clone(), idx.clone()],
            2,
        ),
        (
            "v1 empty + dict + dict-data",
            vec![plain_bytes_v1_page(&[]), d.clone(), idx.clone()],
            1,
        ),
        (
            "v2 non-empty + dict + dict-data",
            vec![plain_bytes_v2_page(&[b"x"]), d.clone(), idx.clone()],
            2,
        ),
        (
            "v2 empty + dict + dict-data",
            vec![plain_bytes_v2_page(&[]), d.clone(), idx],
            1,
        ),
        (
            "v1 trailing dict after final data page",
            vec![plain_bytes_v1_page(&[b"x"]), d.clone()],
            1,
        ),
        (
            "v2 trailing dict after final data page",
            vec![plain_bytes_v2_page(&[b"x"]), d.clone()],
            1,
        ),
        (
            "v1 zero-target empty data + dict",
            vec![plain_bytes_v1_page(&[]), d.clone()],
            0,
        ),
        (
            "v2 zero-target empty data + dict",
            vec![plain_bytes_v2_page(&[]), d],
            0,
        ),
    ];

    for (label, pages, rows) in cases {
        let file = data_first_pages_file(&pages, rows);
        let err = decode_leaves(&file, 0, &[0]).unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::Corrupt, "{label}: {err}");
        assert!(
            err.to_string()
                .contains("dictionary page must appear before any data page"),
            "{label}: {err}"
        );
    }
}

#[test]
fn dictionary_bytes_count_against_column_cap() {
    let d = dict_page(&[vec![7u8; 4096]]);
    let file = dict_file(&[d, dict_index_page(1)], 1, None);
    let meta = parse(&file);
    let leaf = &meta.leaves[0];
    let (chunk, cm) = chunk_of(&meta, &file);
    // Cap below the dictionary payload: must fail on the dictionary page itself.
    let err = decode_with_cap(leaf, &cm, chunk, 1024).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded, "{err}");
    decode_with_cap(leaf, &cm, chunk, 1 << 20).unwrap();

    // The same cap is enforced through the public chain.
    let parquet = ParquetFile::from_slice(&file).unwrap();
    let err = parquet
        .plan(0, &[0])
        .unwrap()
        .admit(&Unbounded)
        .unwrap()
        .decode_slice(&file, &DecodeOptions::new().with_max_column_bytes(1024))
        .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded, "{err}");
}

#[test]
fn charge_expansion_is_idempotent_and_respects_reserved_headroom() {
    let pool = BoundedPool::new(1 << 20);
    let mut reservation = Reservation::reserve(&pool, 1000).unwrap();
    let mut a = Admission {
        reserved: 600,
        ..admission(&mut reservation)
    };
    // extra = (400 - 100) * 2 = 600: fully covered by reserved headroom.
    a.charge_expansion(400, 100).unwrap();
    assert_eq!(a.reservation.bytes(), 1000);
    // A second equal page needs 600 beyond reserved; grown once, not 1200 on top.
    a.charge_expansion(400, 100).unwrap();
    assert_eq!(a.reservation.bytes(), 1600);
    assert_eq!(pool.live_bytes(), 1600);
}

#[test]
fn failed_decode_releases_reservation_and_growth() {
    // Page 1 expands a dictionary (growing the reservation); page 2 is truncated, so the
    // column fails and the admitted row group, with its reservation, is dropped.
    let d = dict_page(&[vec![7u8; 1024]]);
    let mut bad = dict_index_page(1);
    bad.truncate(bad.len() - 1);
    let file = dict_file(&[d, dict_index_page(500), bad], 501, None);
    let parquet = ParquetFile::from_slice(&file).unwrap();
    let pool = BoundedPool::new(1 << 30);
    let admitted = parquet.plan(0, &[0]).unwrap().admit(&pool).unwrap();
    let estimate = admitted.reserved_bytes();
    assert_eq!(pool.live_bytes(), estimate);
    admitted
        .decode_slice(&file, &DecodeOptions::default())
        .unwrap_err();
    assert!(
        pool.peak_bytes() > estimate,
        "dictionary expansion must have grown the reservation"
    );
    assert_eq!(
        pool.live_bytes(),
        0,
        "failed decode must release everything"
    );
}

#[test]
fn decode_honours_cancellation() {
    let d = dict_page(&[b"abc".to_vec()]);
    let file = dict_file(&[d, dict_index_page(2)], 2, None);
    let parquet = ParquetFile::from_slice(&file).unwrap();
    let cancel = || true;
    let err = parquet
        .plan(0, &[0])
        .unwrap()
        .admit(&Unbounded)
        .unwrap()
        .decode_slice(&file, &DecodeOptions::new().with_cancel(&cancel))
        .unwrap_err();
    assert_eq!(err, ParquetError::Cancelled);
}

#[test]
fn decoded_column_new_validates_levels_against_values() {
    let vals = || TypedValues::Int32(vec![1, 2]);
    DecodedColumn::new(vals(), Levels::Required).unwrap();
    DecodedColumn::new(
        vals(),
        Levels::Optional {
            max_def: 1,
            def: vec![1, 0, 1],
        },
    )
    .unwrap();
    for bad in [
        Levels::Optional {
            max_def: 1,
            def: vec![1, 0, 0],
        },
        Levels::Optional {
            max_def: 1,
            def: vec![1, 2, 1],
        },
        Levels::Optional {
            max_def: 0,
            def: vec![0, 0],
        },
        Levels::Repeated {
            repeated_def_level: None,
            max_def: 1,
            max_rep: 1,
            def: vec![1, 1],
            rep: vec![0],
        },
        Levels::Repeated {
            repeated_def_level: None,
            max_def: 1,
            max_rep: 1,
            def: vec![1, 1],
            rep: vec![0, 2],
        },
        Levels::Repeated {
            repeated_def_level: None,
            max_def: 0,
            max_rep: 1,
            def: vec![0, 0],
            rep: vec![0, 1],
        },
    ] {
        let err = DecodedColumn::new(vals(), bad.clone()).unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::InvalidInput, "{bad:?}");
    }
}

#[test]
fn repeated_threshold_must_match_depth_and_continuations() {
    let build = |max_rep, entry, rep, def| {
        DecodedColumn::new(
            TypedValues::Int32(vec![]),
            Levels::Repeated {
                max_def: 4,
                max_rep,
                repeated_def_level: Some(entry),
                rep,
                def,
            },
        )
    };
    for (depth, entry, rep, def) in [
        (1, 0, vec![0], vec![0]),
        (1, 5, vec![0], vec![0]),
        (2, 1, vec![0], vec![0]),
        (1, 2, vec![1], vec![2]),
        (1, 2, vec![0, 1], vec![1, 2]),
        (1, 2, vec![0, 1], vec![2, 1]),
        (2, 3, vec![0, 2], vec![2, 3]),
    ] {
        let err = build(depth, entry, rep, def).unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::InvalidInput);
    }
    // The outer group can continue after an empty inner list.
    build(2, 3, vec![0, 1, 2], vec![1, 3, 3]).unwrap();
}

#[test]
fn unsigned_annotation_requires_integer_values() {
    for values in [
        TypedValues::Boolean(vec![true]),
        TypedValues::Double(vec![1.5]),
        TypedValues::ByteArray(ByteArrayBuffer::default()),
    ] {
        let err = ColumnValues::unsigned(values.clone()).unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::InvalidInput);
        let err = DecodedColumn::new(
            ColumnValues {
                values,
                unsigned: true,
            },
            Levels::Required,
        )
        .unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::InvalidInput);
    }
    for values in [TypedValues::Int32(vec![-1]), TypedValues::Int64(vec![-1])] {
        assert!(ColumnValues::unsigned(values).unwrap().unsigned);
    }
}

#[test]
fn delta_byte_array_enforces_column_budget_before_growing_reservation() {
    // Two values: "a" then prefix 1 + suffix "bcd" -> 5 expanded bytes against a 4-byte budget.
    let mut buf = Vec::new();
    encode_uleb128(128, &mut buf);
    encode_uleb128(4, &mut buf);
    encode_uleb128(2, &mut buf);
    encode_zigzag_i64(0, &mut buf);
    encode_zigzag_i64(1, &mut buf);
    buf.extend_from_slice(&[0, 0, 0, 0]);
    encode_uleb128(128, &mut buf);
    encode_uleb128(4, &mut buf);
    encode_uleb128(2, &mut buf);
    encode_zigzag_i64(1, &mut buf);
    encode_zigzag_i64(2, &mut buf);
    buf.extend_from_slice(&[0, 0, 0, 0]);
    buf.extend_from_slice(b"abcd");

    let pool = BoundedPool::new(1 << 20);
    let mut reservation = Reservation::reserve(&pool, 10).unwrap();
    let mut ok = ByteArrayBuffer::new();
    let err = decode_delta_byte_array(
        &buf,
        2,
        None,
        &mut ok,
        false,
        12,
        &mut admission(&mut reservation),
    )
    .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded, "{err}");
    assert_eq!(reservation.bytes(), 10, "reservation must not have grown");
    decode_delta_byte_array(
        &buf,
        2,
        None,
        &mut ok,
        false,
        13,
        &mut admission(&mut reservation),
    )
    .unwrap();
    assert_eq!(ok.to_vecs(), vec![b"a".to_vec(), b"abcd".to_vec()]);
}

#[test]
fn packed_dictionary_fits_estimated_headroom() {
    // One data row referencing a dictionary of many one-byte entries: the data-value count
    // (1) says nothing about the dictionary's offset count.
    let entries = vec![vec![7u8]; 2000];
    let file = dict_file(&[dict_page(&entries), dict_index_page(1)], 1, None);
    let parquet = ParquetFile::from_slice(&file).unwrap();
    let estimate = parquet
        .plan(0, &[0])
        .unwrap()
        .admit(&Unbounded)
        .unwrap()
        .reserved_bytes();

    // The dictionary offsets now fit inside the estimated expansion headroom.
    let pool = BoundedPool::new(estimate);
    let rg = parquet
        .plan(0, &[0])
        .unwrap()
        .admit(&pool)
        .unwrap()
        .decode_slice(&file, &DecodeOptions::default())
        .unwrap();
    assert_eq!(rg.reserved_bytes(), estimate);
    assert_eq!(
        rg.column(0).unwrap().iter_flat_bytes().unwrap().next(),
        Some(Some(&[7][..]))
    );
}

#[cfg(feature = "lz4")]
mod lz4_compat {
    use super::*;
    use crate::codec::lz4_hadoop_decompress;
    use crate::test_support::codecs::compress;

    fn sample(n: usize) -> Vec<u8> {
        (0..n).map(|i| ((i * 7) % 13) as u8).collect()
    }

    fn be(n: usize) -> [u8; 4] {
        (n as u32).to_be_bytes()
    }

    /// One Hadoop frame holding the given sub-blocks (each compressed independently).
    fn hadoop_frame(blocks: &[&[u8]]) -> Vec<u8> {
        let total: usize = blocks.iter().map(|b| b.len()).sum();
        let mut out = be(total).to_vec();
        for b in blocks {
            let c = lz4_flex::block::compress(b);
            out.extend_from_slice(&be(c.len()));
            out.extend_from_slice(&c);
        }
        out
    }

    fn all_codecs() -> Vec<CompressionCodec> {
        let mut v = vec![CompressionCodec::Uncompressed];
        #[cfg(feature = "snappy")]
        v.push(CompressionCodec::Snappy);
        #[cfg(feature = "gzip")]
        v.push(CompressionCodec::Gzip);
        #[cfg(feature = "zstd")]
        v.push(CompressionCodec::Zstd);
        #[cfg(feature = "brotli")]
        v.push(CompressionCodec::Brotli);
        v.push(CompressionCodec::Lz4Raw);
        v
    }

    #[test]
    fn exact_length_enforced_for_every_codec() {
        for codec in all_codecs() {
            for n in [1usize, 5, 1000, 70_000] {
                let raw = sample(n);
                let comp = compress(&raw, codec);
                assert_eq!(
                    decompress_page(codec, &comp, n).unwrap(),
                    raw,
                    "{codec} n={n}"
                );
                assert!(
                    decompress_page(codec, &comp, n - 1).is_err(),
                    "{codec} n-1 n={n}"
                );
                assert!(
                    decompress_page(codec, &comp, n + 1).is_err(),
                    "{codec} n+1 n={n}"
                );
            }
        }
    }

    #[test]
    fn zero_output_frames() {
        for codec in all_codecs() {
            let comp = compress(&[], codec);
            assert_eq!(
                decompress_page(codec, &comp, 0).unwrap(),
                Vec::<u8>::new(),
                "{codec}"
            );
            assert!(decompress_page(codec, &comp, 1).is_err(), "{codec}");
        }
    }

    #[cfg(feature = "gzip")]
    #[test]
    fn multi_member_gzip() {
        let a = sample(300);
        let b = sample(500);
        let mut comp = compress(&a, CompressionCodec::Gzip);
        comp.extend(compress(&b, CompressionCodec::Gzip));
        let mut want = a.clone();
        want.extend(&b);
        assert_eq!(
            decompress_page(CompressionCodec::Gzip, &comp, want.len()).unwrap(),
            want
        );
        assert!(decompress_page(CompressionCodec::Gzip, &comp, want.len() - 1).is_err());
        assert!(decompress_page(CompressionCodec::Gzip, &comp, want.len() + 1).is_err());
        // Zero-output member followed by a data member.
        let mut comp = compress(&[], CompressionCodec::Gzip);
        comp.extend(compress(&a, CompressionCodec::Gzip));
        assert_eq!(
            decompress_page(CompressionCodec::Gzip, &comp, a.len()).unwrap(),
            a
        );
    }

    #[test]
    fn hadoop_single_and_multi_frame() {
        let raw = sample(5000);
        let single = hadoop_frame(&[&raw]);
        assert_eq!(
            decompress_page(CompressionCodec::Lz4, &single, raw.len()).unwrap(),
            raw
        );
        // One frame, several sub-blocks.
        let multi_block = hadoop_frame(&[&raw[..1000], &raw[1000..3000], &raw[3000..]]);
        assert_eq!(
            decompress_page(CompressionCodec::Lz4, &multi_block, raw.len()).unwrap(),
            raw
        );
        // Several frames.
        let mut multi_frame = hadoop_frame(&[&raw[..2000]]);
        multi_frame.extend(hadoop_frame(&[&raw[2000..2500], &raw[2500..]]));
        assert_eq!(
            decompress_page(CompressionCodec::Lz4, &multi_frame, raw.len()).unwrap(),
            raw
        );
        // Terminal 4-byte zero-length frame (empty and non-empty streams).
        let mut terminated = single.clone();
        terminated.extend_from_slice(&0u32.to_be_bytes());
        assert_eq!(
            decompress_page(CompressionCodec::Lz4, &terminated, raw.len()).unwrap(),
            raw
        );
        assert_eq!(
            decompress_page(CompressionCodec::Lz4, &[0; 4], 0).unwrap(),
            Vec::<u8>::new()
        );
        // Wrong declared page length.
        assert!(decompress_page(CompressionCodec::Lz4, &single, raw.len() - 1).is_err());
        assert!(decompress_page(CompressionCodec::Lz4, &single, raw.len() + 1).is_err());
    }

    #[test]
    fn legacy_raw_block_fallback() {
        let raw = sample(4000);
        let block = lz4_flex::block::compress(&raw);
        assert_eq!(
            decompress_page(CompressionCodec::Lz4, &block, raw.len()).unwrap(),
            raw
        );
        // Fallback still demands the exact length.
        assert!(decompress_page(CompressionCodec::Lz4, &block, raw.len() - 1).is_err());
        assert!(decompress_page(CompressionCodec::Lz4, &block, raw.len() + 1).is_err());
    }

    #[test]
    fn malformed_hadoop_frames_rejected() {
        let raw = sample(3000);
        let good = hadoop_frame(&[&raw]);
        let n = raw.len();
        // Truncations at every interesting boundary.
        for cut in [0, 2, 4, 6, 8, good.len() / 2, good.len() - 1] {
            assert!(
                decompress_page(CompressionCodec::Lz4, &good[..cut], n).is_err(),
                "cut {cut}"
            );
        }
        // Trailing garbage (including partial zero trailers and extra bytes after termination).
        for trailer in [
            &[0u8][..],
            &[0, 0, 0],
            &[0, 0, 0, 1],
            &[0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 1],
            &[0, 0, 0, 0, 0, 0, 0, 0],
        ] {
            let mut trailing = good.clone();
            trailing.extend_from_slice(trailer);
            assert!(
                decompress_page(CompressionCodec::Lz4, &trailing, n).is_err(),
                "trailer {trailer:?} must be rejected"
            );
        }
        // Oversized frame length header (must not allocate or be trusted).
        let mut huge = good.clone();
        huge[..4].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(decompress_page(CompressionCodec::Lz4, &huge, n).is_err());
        // Oversized block length.
        let mut huge_block = good.clone();
        huge_block[4..8].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(decompress_page(CompressionCodec::Lz4, &huge_block, n).is_err());
        // Zero-length frame.
        let mut zero = vec![0u8; 8];
        zero.extend_from_slice(&good);
        assert!(decompress_page(CompressionCodec::Lz4, &zero, n).is_err());
        // Garbage.
        assert!(decompress_page(CompressionCodec::Lz4, &[0xff; 32], n).is_err());
        assert!(lz4_hadoop_decompress(&good, n, n - 1).is_err());
    }

    #[test]
    fn lz4_and_lz4_raw_are_distinct() {
        assert_eq!(i32::from(CompressionCodec::Lz4), 5);
        assert_eq!(i32::from(CompressionCodec::Lz4Raw), 7);
        assert_ne!(CompressionCodec::Lz4, CompressionCodec::Lz4Raw);
        assert_eq!(CompressionCodec::Lz4.as_str(), "LZ4");
        assert_eq!(CompressionCodec::Lz4Raw.as_str(), "LZ4_RAW");
        let raw = sample(2000);
        let framed = hadoop_frame(&[&raw]);
        let block = lz4_flex::block::compress(&raw);
        // Raw codec does not accept Hadoop framing, and vice versa for the primary path.
        assert!(decompress_page(CompressionCodec::Lz4Raw, &framed, raw.len()).is_err());
        assert_eq!(
            decompress_page(CompressionCodec::Lz4Raw, &block, raw.len()).unwrap(),
            raw
        );
        // Writer produces LZ4_RAW only.
    }
}

#[cfg(not(feature = "lz4"))]
#[test]
fn lz4_pages_report_feature_disabled_only_when_decompressed() {
    for codec in [CompressionCodec::Lz4, CompressionCodec::Lz4Raw] {
        let err = decompress_page(codec, &[0], 1).unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::Unsupported);
        assert!(err.to_string().contains("lz4"));
    }
}

mod conformance;
mod fast_paths;

mod page_integrity {
    use super::*;
    use crate::test_support::{
        codecs::compress,
        fixture::{FixtureChunk, FixtureSchema, ParquetFixtureBuilder},
        pages::{
            encode_rle_bits, encode_v1_def_levels, wrap_data_page_v1, wrap_data_page_v2,
            wrap_dict_page,
        },
    };

    fn single_chunk(
        pages: &[Vec<u8>],
        rows: usize,
        encoding: Encoding,
        codec: CompressionCodec,
        writer: Option<&str>,
        dictionary: bool,
    ) -> Vec<u8> {
        chunk_file(pages, rows, encoding, codec, writer, dictionary, false)
    }

    /// [`single_chunk`], optionally with `data_page_offset` equal to the dictionary page
    /// offset, as fastparquet 0.8 writes categorical columns.
    fn chunk_file(
        pages: &[Vec<u8>],
        rows: usize,
        encoding: Encoding,
        codec: CompressionCodec,
        writer: Option<&str>,
        dictionary: bool,
        shared_dict_offset: bool,
    ) -> Vec<u8> {
        let mut b = ParquetFixtureBuilder::new();
        b.set_schema(vec![
            FixtureSchema::group("schema", Repetition::Required, 1),
            FixtureSchema::leaf(
                "s",
                PhysicalType::ByteArray,
                if dictionary {
                    Repetition::Optional
                } else {
                    Repetition::Required
                },
            ),
        ]);
        b.created_by = writer.map(str::to_owned);
        let start = b.len();
        let mut uncomp = 0;
        for p in pages {
            let (header, len) = read_page_header(p).unwrap();
            uncomp += len + header.uncompressed_page_size;
            b.write_page_bytes(p);
        }
        let comp = b.len() - start;
        b.push_row_group(
            start,
            rows as i64,
            uncomp as i64,
            vec![FixtureChunk {
                pt: PhysicalType::ByteArray,
                path: vec!["s".into()],
                codec,
                encoding,
                offset: (start
                    + if dictionary && !shared_dict_offset {
                        pages[0].len()
                    } else {
                        0
                    }) as i64,
                uncomp,
                comp,
                num_values: rows,
                min_value: None,
                max_value: None,
                null_count: None,
            }],
        );
        if dictionary {
            b.with_last_rg_dict_offsets(vec![Some(start as i64)]);
            b.with_last_rg_encodings(vec![vec![
                Encoding::Plain,
                Encoding::RleDictionary,
                Encoding::Rle,
            ]]);
        }
        b.finish().0
    }

    fn checked_page(kind: i32, codec: CompressionCodec) -> Vec<u8> {
        let (raw, levels): (&[u8], &[u8]) = match kind {
            2 => (b"\x01\0\0\0a", &[]),
            // V1 compresses the levels together with the indices.
            0 => (b"\x02\0\0\0\x02\x01\x00\x02", &[]),
            // V2 keeps the levels outside the compressed indices.
            3 => (b"\x00\x02", &[2, 1]),
            _ => unreachable!(),
        };
        let payload = [levels, &compress(raw, codec)].concat();
        let mut h = CompactWriter::new();
        let mut last = 0;
        h.write_i32_field(&mut last, 1, kind);
        h.write_i32_field(&mut last, 2, (raw.len() + levels.len()) as i32);
        h.write_i32_field(&mut last, 3, payload.len() as i32);
        h.write_i32_field(&mut last, 4, crc32(&payload) as i32);
        h.write_field_hdr(
            &mut last,
            match kind {
                2 => 7,
                0 => 5,
                _ => 8,
            },
            CompactType::Struct,
        );
        let mut body = 0;
        h.write_i32_field(&mut body, 1, 1);
        if kind == 3 {
            h.write_i32_field(&mut body, 2, 0);
            h.write_i32_field(&mut body, 3, 1);
            h.write_i32_field(&mut body, 4, i32::from(Encoding::RleDictionary));
            h.write_i32_field(&mut body, 5, levels.len() as i32);
            h.write_i32_field(&mut body, 6, 0);
            h.write_field_hdr(&mut body, 7, CompactType::BoolTrue);
        } else {
            h.write_i32_field(
                &mut body,
                2,
                i32::from(if kind == 2 {
                    Encoding::Plain
                } else {
                    Encoding::RleDictionary
                }),
            );
            if kind == 0 {
                h.write_i32_field(&mut body, 3, i32::from(Encoding::Rle));
                h.write_i32_field(&mut body, 4, i32::from(Encoding::Rle));
            }
        }
        h.write_stop();
        h.write_stop();
        h.buf.extend(payload);
        h.buf
    }

    #[test]
    fn crc_checks_serialized_dictionary_v1_and_v2_payloads() {
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
        for codec in [
            CompressionCodec::Uncompressed,
            #[cfg(feature = "snappy")]
            CompressionCodec::Snappy,
        ] {
            let pages = [2, 0, 3].map(|kind| checked_page(kind, codec));
            let bytes = single_chunk(&pages, 2, Encoding::RleDictionary, codec, None, true);
            let file = ParquetFile::from_slice(&bytes).unwrap();
            let decode = |buf: &[u8], ranged, opts: &DecodeOptions<'_>| {
                let admitted = file.plan(0, &[0]).unwrap().admit(&Unbounded).unwrap();
                if ranged {
                    let range = admitted.ranges().next().unwrap();
                    admitted.decode(&[range.slice(buf).unwrap()], opts)
                } else {
                    admitted.decode_slice(buf, opts)
                }
            };
            for ranged in [false, true] {
                let opts = DecodeOptions::default();
                assert_eq!(
                    decode(&bytes, ranged, &opts)
                        .unwrap()
                        .read::<Vec<Option<String>>>(0)
                        .unwrap(),
                    [Some("a".into()), Some("a".into())]
                );
                let mut offset = 4;
                for page in &pages {
                    let (_, header_len) = read_page_header(page).unwrap();
                    let mut bad = bytes.clone();
                    bad[offset + header_len] ^= 1;
                    let err = decode(&bad, ranged, &opts).unwrap_err();
                    assert!(
                        matches!(err, ParquetError::Corrupt { .. })
                            && err.to_string().contains("CRC32")
                    );
                    offset += page.len();
                }
                // Change the dictionary string while leaving its stored checksum intact.
                if codec == CompressionCodec::Uncompressed {
                    let mut changed = bytes.clone();
                    changed[4 + pages[0].len() - 1] = b'b';
                    let cols = decode(&changed, ranged, &opts.with_verify_crc(false)).unwrap();
                    assert_eq!(
                        cols.column(0).unwrap().values(),
                        &TypedValues::ByteArray(ByteArrayBuffer::from_slices([b"b"; 2]).unwrap())
                    );
                }
            }
        }
    }

    /// A PLAIN `BYTE_ARRAY` dictionary page, compressed with `codec`.
    fn strings_dict_page(entries: &[String], codec: CompressionCodec) -> Vec<u8> {
        let mut raw = Vec::new();
        for e in entries {
            raw.extend((e.len() as u32).to_le_bytes());
            raw.extend(e.as_bytes());
        }
        wrap_dict_page(
            raw.len(),
            &compress(&raw, codec),
            entries.len(),
            Encoding::Plain,
        )
    }

    /// `RLE_DICTIONARY` values: the bit width, then one bit-packed run.
    fn dict_indices(indices: &[u32], width: usize) -> Vec<u8> {
        let mut out = vec![width as u8];
        crate::encoding::rle::tests::packed_run(indices, width, &mut out);
        out
    }

    /// An optional-column V1 page: levels and indices compressed together.
    fn v1_dict_page(present: &[bool], indices: &[u32], codec: CompressionCodec) -> Vec<u8> {
        let mut raw = encode_v1_def_levels(present);
        raw.extend(dict_indices(indices, 10));
        let comp = compress(&raw, codec);
        wrap_data_page_v1(raw.len(), &comp, present.len(), Encoding::RleDictionary).0
    }

    /// An optional-column V2 page whose indices are stored compressed or not.
    fn v2_dict_page(
        present: &[bool],
        indices: &[u32],
        codec: CompressionCodec,
        is_compressed: bool,
    ) -> Vec<u8> {
        let values = dict_indices(indices, 10);
        let stored = if is_compressed {
            compress(&values, codec)
        } else {
            values.clone()
        };
        let nulls = present.iter().filter(|&&p| !p).count();
        wrap_data_page_v2(
            present.len(),
            nulls,
            present.len(),
            Encoding::RleDictionary,
            &encode_rle_bits(present),
            &stored,
            values.len(),
            is_compressed,
        )
    }

    fn codecs() -> Vec<CompressionCodec> {
        vec![
            CompressionCodec::Uncompressed,
            #[cfg(feature = "snappy")]
            CompressionCodec::Snappy,
            #[cfg(feature = "zstd")]
            CompressionCodec::Zstd,
        ]
    }

    fn decode_strings(bytes: &[u8]) -> Result<Vec<Option<String>>, ParquetError> {
        let file = ParquetFile::from_slice(bytes)?;
        file.plan(0, &[0])?
            .admit(&Unbounded)?
            .decode_slice(bytes, &DecodeOptions::default())?
            .read::<Vec<Option<String>>>(0)
    }

    /// Slots of `present`, filled from `indices` into `entries` in order.
    fn expected(entries: &[String], present: &[bool], indices: &[u32]) -> Vec<Option<String>> {
        let mut next = indices.iter();
        present
            .iter()
            .map(|&p| p.then(|| entries[*next.next().unwrap() as usize].clone()))
            .collect()
    }

    #[test]
    fn identity_dictionary_pages_decode_like_any_other() {
        let entries: Vec<String> = (0..600).map(|i| format!("unique text #{i}")).collect();
        let n = entries.len() as u32;
        let ident: Vec<u32> = (0..n).collect();
        let mut swapped = ident.clone();
        swapped.swap(598, 599);
        // Every 7th slot is null, so 700 slots hold the 600 values.
        let present: Vec<bool> = (0..700).map(|i| i % 7 != 3).collect();
        let all = vec![true; 600];
        for codec in codecs() {
            let dict = strings_dict_page(&entries, codec);
            // (pages after the dictionary, slots, every index in order)
            type Case = (Vec<Vec<u8>>, Vec<bool>, Vec<u32>);
            let cases: Vec<Case> = vec![
                // One final page using each entry once, in order: the dictionary is moved.
                (
                    vec![v1_dict_page(&all, &ident, codec)],
                    all.clone(),
                    ident.clone(),
                ),
                (
                    vec![v1_dict_page(&present, &ident, codec)],
                    present.clone(),
                    ident.clone(),
                ),
                (
                    vec![v2_dict_page(&present, &ident, codec, true)],
                    present.clone(),
                    ident.clone(),
                ),
                // Out of order by one swap at the end: decoded through the dictionary.
                (
                    vec![v1_dict_page(&all, &swapped, codec)],
                    all.clone(),
                    swapped.clone(),
                ),
                // The identity split over two pages: the last page alone is not the identity
                // and the column is no longer empty.
                (
                    vec![
                        v1_dict_page(&all[..250], &ident[..250], codec),
                        v2_dict_page(&all[250..], &ident[250..], codec, false),
                    ],
                    all.clone(),
                    ident.clone(),
                ),
            ];
            for (i, (pages, slots, indices)) in cases.into_iter().enumerate() {
                let pages: Vec<Vec<u8>> = std::iter::once(dict.clone()).chain(pages).collect();
                let rows = slots.len();
                let bytes = single_chunk(&pages, rows, Encoding::RleDictionary, codec, None, true);
                assert_eq!(
                    decode_strings(&bytes).unwrap(),
                    expected(&entries, &slots, &indices),
                    "{codec} case {i}"
                );
            }
        }
    }

    #[test]
    fn dictionary_offset_may_equal_data_page_offset() {
        // fastparquet 0.8.3 categoricals point both offsets at the dictionary page (#125).
        let entries: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
        let present: Vec<bool> = (0..20).map(|i| i % 5 != 2).collect();
        let indices: Vec<u32> = (0..16).map(|i| [0, 1, 0, 2][i % 4]).collect();
        for codec in codecs() {
            let pages = vec![
                strings_dict_page(&entries, codec),
                v1_dict_page(&present[..10], &indices[..8], codec),
                v2_dict_page(&present[10..], &indices[8..], codec, true),
            ];
            let shared = |pages: &[Vec<u8>]| {
                chunk_file(pages, 20, Encoding::RleDictionary, codec, None, true, true)
            };
            let bytes = shared(&pages);
            let file = ParquetFile::from_slice(&bytes).unwrap();
            let meta = file.metadata().row_groups()[0].column(0).unwrap();
            assert_eq!(meta.dictionary_page_offset(), Some(meta.data_page_offset()));
            let range = file.plan(0, &[0]).unwrap().ranges().next().unwrap();
            assert_eq!(range.start(), meta.data_page_offset());
            assert_eq!(
                decode_strings(&bytes).unwrap(),
                expected(&entries, &present, &indices),
                "{codec}"
            );

            // The shared offset must still point at the dictionary page: a data page there
            // followed by a dictionary page is rejected like any late dictionary.
            let swapped = [pages[1].clone(), pages[0].clone(), pages[2].clone()];
            let err = decode_strings(&shared(&swapped)).unwrap_err();
            assert_eq!(err.kind(), crate::ErrorKind::Corrupt, "{codec}: {err}");
        }
    }

    #[test]
    fn final_dictionary_index_run_may_stop_after_last_index() {
        // polars 0.19.19 ends a page's last bit-packed index run after the byte holding the
        // final index instead of padding it to whole 8-value groups (#125).
        let entries: Vec<String> = (0..700).map(|i| format!("cat{i}")).collect();
        for n in [1usize, 5, 13, 300, 517] {
            let indices: Vec<u32> = (0..n as u32).map(|i| (i * 37) % 700).collect();
            let present = vec![true; n];
            // Width 10; the header byte(s) precede `groups * 10` packed bytes.
            let padded = dict_indices(&indices, 10);
            let header_len = padded.len() - n.div_ceil(8) * 10;
            let short = padded[..header_len + (n * 10).div_ceil(8)].to_vec();
            for codec in codecs() {
                let dict = strings_dict_page(&entries, codec);
                let page = |values: &[u8]| {
                    let mut raw = encode_v1_def_levels(&present);
                    raw.extend(values);
                    let comp = compress(&raw, codec);
                    wrap_data_page_v1(raw.len(), &comp, n, Encoding::RleDictionary).0
                };
                let file = |values: &[u8]| {
                    single_chunk(
                        &[dict.clone(), page(values)],
                        n,
                        Encoding::RleDictionary,
                        codec,
                        Some("Polars"),
                        true,
                    )
                };
                assert_eq!(
                    decode_strings(&file(&short)).unwrap(),
                    expected(&entries, &present, &indices),
                    "{codec}, n {n}"
                );
                // Missing a byte of the last index is still a truncated stream.
                let err = decode_strings(&file(&short[..short.len() - 1])).unwrap_err();
                assert_eq!(
                    err.kind(),
                    crate::ErrorKind::Corrupt,
                    "{codec}, n {n}: {err}"
                );
            }
        }
    }

    #[test]
    fn v2_pages_mix_compressed_and_stored_values_through_one_decompressor() {
        let entries: Vec<String> = (0..40).map(|i| "x".repeat(i * 37 % 300)).collect();
        // Pages alternate compressed and stored values, growing and shrinking the shared
        // decompression buffer, with V1 pages in between.
        let shapes: [(usize, Option<bool>); 6] = [
            (500, Some(true)),
            (3, Some(false)),
            (2000, Some(true)),
            (1, None),
            (64, Some(false)),
            (900, Some(true)),
        ];
        for codec in codecs() {
            let mut pages = vec![strings_dict_page(&entries, codec)];
            let (mut slots, mut indices) = (Vec::new(), Vec::new());
            for (k, &(len, v2)) in shapes.iter().enumerate() {
                let present: Vec<bool> = (0..len).map(|i| (i + k) % 5 != 0).collect();
                let idx: Vec<u32> = (0..present.iter().filter(|&&p| p).count())
                    .map(|i| ((i * 13 + k) % entries.len()) as u32)
                    .collect();
                pages.push(match v2 {
                    Some(compressed) => v2_dict_page(&present, &idx, codec, compressed),
                    None => v1_dict_page(&present, &idx, codec),
                });
                slots.extend(present);
                indices.extend(idx);
            }
            let rows = slots.len();
            let bytes = single_chunk(&pages, rows, Encoding::RleDictionary, codec, None, true);
            assert_eq!(
                decode_strings(&bytes).unwrap(),
                expected(&entries, &slots, &indices),
                "{codec}"
            );
        }
    }

    fn delta_page(prefix: i64, suffix: &[u8]) -> Vec<u8> {
        let mut raw = Vec::new();
        for value in [prefix, suffix.len() as i64] {
            raw.extend_from_slice(&[0x80, 1, 4, 1]); // 128 values per block, 4 miniblocks, one value
            encode_zigzag_i64(value, &mut raw);
        }
        raw.extend_from_slice(suffix);
        wrap_data_page_v1(raw.len(), &raw, 1, Encoding::DeltaByteArray).0
    }

    #[test]
    fn legacy_delta_writer_matches_parquet_mr_application_and_version() {
        // Mirrors parquet-mr's `CorruptDeltaByteArrays.requiresSequentialReads`: the
        // application (everything before `version`) must be exactly `parquet-mr`, and a
        // parquet-mr without a parseable semantic version is assumed affected.
        for (created_by, legacy) in [
            ("parquet-mr", true),
            ("  parquet-mr  ", true),
            ("parquet-mr version", true),
            ("parquet-mr version 1.6.0", true),
            ("parquet-mr version 1.7.0 (build abc)", true),
            ("parquet-mr version 1.7.0-SNAPSHOT (build abc)", true),
            ("parquet-mr version 1.8.0-rc1", true),
            ("parquet-mr version 1.8.0rc1", true),
            ("parquet-mr version 1.8", true),
            ("parquet-mr version unknown", true),
            ("parquet-mr   version   1.7.0", true),
            ("parquet-mr version 1.8.0", false),
            ("parquet-mr version 1.8.0+build.5", false),
            ("parquet-mr version 1.8.1", false),
            ("parquet-mr version 1.13.1 (build db41831)", false),
            ("parquet-mr version 2.0.0", false),
            (
                "parquet-mr compatible Photon version 1.7.0 (build abc)",
                false,
            ),
            ("parquet-mr compatible Photon", false),
            ("parquet-mr-compatible version 1.7.0", false),
            ("parquet-mrx version 1.7.0", false),
            ("Parquet-MR version 1.7.0", false),
            ("parquet-cpp-arrow version 11.0.0", false),
            ("parquet-cpp version 1.5.1-SNAPSHOT", false),
            ("", false),
        ] {
            assert_eq!(
                legacy_delta_writer(Some(created_by)),
                legacy,
                "{created_by:?}"
            );
        }
        assert!(!legacy_delta_writer(None));
    }

    #[test]
    fn non_utf8_created_by_preserves_rows() {
        let mut file = single_chunk(
            &[delta_page(0, b"cat"), delta_page(0, b"dog")],
            2,
            Encoding::DeltaByteArray,
            CompressionCodec::Uncompressed,
            Some("Xwriter"),
            false,
        );
        let start = file.windows(7).position(|w| w == b"Xwriter").unwrap();
        file[start] = 0xff;
        assert_eq!(
            ParquetFile::from_slice(&file)
                .unwrap()
                .metadata()
                .created_by(),
            Some("�writer")
        );
        assert_eq!(
            decode_leaves(&file, 0, &[0])
                .unwrap()
                .read::<Vec<Option<String>>>(0)
                .unwrap(),
            [Some("cat".into()), Some("dog".into())]
        );
    }

    #[test]
    fn delta_prefix_history_depends_on_footer_writer() {
        for (writer, legacy) in [
            (Some("parquet-mr version 1.7.0 (build test)"), true),
            (Some("parquet-mr"), true),
            (Some("parquet-mr version 1.8.0-rc1"), true),
            (Some("parquet-mr version 1.8.0+build"), false),
            (Some("parquet-mr version 1.8.0"), false),
            (Some("parquet-mr version 1.12.0"), false),
            (Some("other version 1.7.0"), false),
            // #125: only the application `parquet-mr` itself is the PARQUET-246 writer.
            (
                Some("parquet-mr compatible Photon version 1.7.0 (build test)"),
                false,
            ),
            (None, false),
        ] {
            for prefix in [0, 2] {
                let pages = [delta_page(0, b"cat"), delta_page(prefix, b"r")];
                let file = single_chunk(
                    &pages,
                    2,
                    Encoding::DeltaByteArray,
                    CompressionCodec::Uncompressed,
                    writer,
                    false,
                );
                assert_eq!(
                    ParquetFile::from_slice(&file)
                        .unwrap()
                        .metadata()
                        .created_by(),
                    writer
                );
                let cols = decode_leaves(&file, 0, &[0]);
                if prefix == 0 || legacy {
                    let second = if prefix == 0 { "r" } else { "car" };
                    assert_eq!(
                        cols.unwrap().read::<Vec<Option<String>>>(0).unwrap(),
                        [Some("cat".into()), Some(second.into())]
                    );
                } else {
                    assert_eq!(cols.unwrap_err().kind(), crate::ErrorKind::Corrupt);
                }
            }
        }
    }
}

#[test]
fn decode_size_limits_are_inclusive() {
    use crate::ErrorKind::LimitExceeded;
    check_page_size(MAX_UNCOMPRESSED_PAGE_BYTES).unwrap();
    assert_eq!(
        check_page_size(MAX_UNCOMPRESSED_PAGE_BYTES + 1)
            .unwrap_err()
            .kind(),
        LimitExceeded
    );

    let check_values = |n| validate_data_page_num_values("data", n, MAX_COLUMN_CHUNK_VALUES, 0);
    check_values(MAX_PAGE_VALUES).unwrap();
    assert_eq!(
        check_values(MAX_PAGE_VALUES + 1).unwrap_err().kind(),
        LimitExceeded
    );

    let max = MAX_COLUMN_CHUNK_VALUES as u64;
    assert_eq!(column_value_count(max).unwrap(), MAX_COLUMN_CHUNK_VALUES);
    assert_eq!(
        column_value_count(max + 1).unwrap_err().kind(),
        LimitExceeded
    );

    let mut total = 0;
    charge_decoded_bytes(
        &mut total,
        DEFAULT_MAX_COLUMN_BYTES,
        DEFAULT_MAX_COLUMN_BYTES,
    )
    .unwrap();
    assert_eq!(
        charge_decoded_bytes(&mut total, 1, DEFAULT_MAX_COLUMN_BYTES)
            .unwrap_err()
            .kind(),
        LimitExceeded
    );
}

#[test]
fn typed_values_append_handles_byte_array_and_uncompressed_page_borrows() {
    let mut a = TypedValues::ByteArray(ByteArrayBuffer::from_slices([b"hi".as_slice()]).unwrap());
    let b = TypedValues::ByteArray(ByteArrayBuffer::from_slices([b"there".as_slice()]).unwrap());
    let mut bytes = 0usize;
    a.append(b, &mut bytes, 1024).unwrap();
    let TypedValues::ByteArray(buf) = a else {
        unreachable!();
    };
    let collected: Vec<&[u8]> = (&buf).into_iter().collect();
    assert_eq!(collected, vec![b"hi".as_slice(), b"there".as_slice()]);
    let mut iter = buf.iter();
    assert!(iter.next().is_some());
    assert!(iter.next().is_some());
    assert!(iter.next().is_none());
    assert!(iter.next().is_none()); // FusedIterator

    let src = [1u8, 2, 3, 4];
    let mut pages = PageDecompressor::default();
    let out = pages
        .decompress(CompressionCodec::Uncompressed, &src, 4)
        .unwrap();
    assert!(std::ptr::eq(out.as_ptr(), src.as_ptr()));
    assert_eq!(out, &src);
}

#[test]
fn borrowing_flat_iterators_narrow_extractors_and_error_context() {
    let str_col = DecodedColumn::new(
        TypedValues::ByteArray(
            ByteArrayBuffer::from_slices([b"alpha".as_slice(), b"gamma".as_slice()]).unwrap(),
        ),
        Levels::Optional {
            max_def: 1,
            def: vec![1, 0, 1],
        },
    )
    .unwrap();
    let borrowed: Vec<Option<&str>> = str_col
        .iter_flat_str()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(borrowed, vec![Some("alpha"), None, Some("gamma")]);
    assert!(
        str_col
            .iter_flat_i64()
            .err()
            .unwrap()
            .to_string()
            .contains("got BYTE_ARRAY")
    );

    // Invalid UTF-8 reports failing row index.
    let bad_utf8 = DecodedColumn::new(
        TypedValues::ByteArray(
            ByteArrayBuffer::from_slices([b"ok".as_slice(), &[0xff, 0xfe][..]]).unwrap(),
        ),
        Levels::Optional {
            max_def: 1,
            def: vec![1, 0, 1],
        },
    )
    .unwrap();
    let err = bad_utf8
        .iter_flat_str()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap_err();
    assert!(err.to_string().contains("row 2"), "{err}");

    let i32_col = DecodedColumn::new(
        TypedValues::Int32(vec![-1, 42]),
        Levels::Optional {
            max_def: 1,
            def: vec![1, 0, 1],
        },
    )
    .unwrap();
    assert_eq!(
        i32_col.iter_flat_i64().unwrap().collect::<Vec<_>>(),
        vec![Some(-1), None, Some(42)]
    );
    assert_eq!(
        i32_col.clone().read::<Vec<Option<i32>>>().unwrap(),
        vec![Some(-1), None, Some(42)]
    );
    assert_eq!(
        i32_col.clone().read::<Vec<Option<u32>>>().unwrap(),
        vec![Some(u32::MAX), None, Some(42)]
    );
    assert_eq!(
        i32_col.read::<Vec<Option<u64>>>().unwrap(),
        vec![Some(u64::from(u32::MAX)), None, Some(42)]
    );

    let i64_col = DecodedColumn::new(TypedValues::Int64(vec![-1, 7]), Levels::Required).unwrap();
    assert_eq!(
        i64_col.iter_flat_i64().unwrap().collect::<Vec<_>>(),
        vec![Some(-1), Some(7)]
    );
    assert_eq!(
        i64_col.read::<Vec<Option<u64>>>().unwrap(),
        vec![Some(u64::MAX), Some(7)]
    );

    let f32_col = DecodedColumn::new(
        TypedValues::Float(vec![1.5, -2.5]),
        Levels::Optional {
            max_def: 1,
            def: vec![0, 1, 1],
        },
    )
    .unwrap();
    assert_eq!(
        f32_col.iter_flat_f64().unwrap().collect::<Vec<_>>(),
        vec![None, Some(1.5), Some(-2.5)]
    );
    assert_eq!(
        f32_col.read::<Vec<Option<f32>>>().unwrap(),
        vec![None, Some(1.5), Some(-2.5)]
    );

    let bool_col = DecodedColumn::new(
        TypedValues::Boolean(vec![true, false]),
        Levels::Optional {
            max_def: 1,
            def: vec![1, 0, 1],
        },
    )
    .unwrap();
    assert_eq!(
        bool_col.iter_flat_bool().unwrap().collect::<Vec<_>>(),
        vec![Some(true), None, Some(false)]
    );
}

#[test]
fn required_reads_reuse_dense_storage() {
    let values = vec![3_i64, 5, 8];
    let ptr = values.as_ptr();
    let column = DecodedColumn::new(TypedValues::Int64(values), Levels::Required).unwrap();
    let result = column.read::<Vec<i64>>().unwrap();
    assert_eq!(result, [3, 5, 8]);
    assert_eq!(result.as_ptr(), ptr);

    let raw = [[1; 12], [2; 12]];
    let column = DecodedColumn::new(TypedValues::Int96(raw.to_vec()), Levels::Required).unwrap();
    assert_eq!(column.read::<Vec<[u8; 12]>>().unwrap(), raw);
}
