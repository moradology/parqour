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
    decode_column_chunk(leaf, cm, chunk, cap, &mut unbounded(), None)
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
    assert_eq!(cols.take(0).unwrap().into_flat_i64().unwrap(), [Some(0); 8]);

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
    let (levels, _) = LevelBytes::take_v1(&mut cur, Encoding::BitPacked, 7, 8)
        .unwrap()
        .unwrap()
        .decode(7, 8, None)
        .unwrap();
    assert_eq!(levels, [0, 1, 2, 3, 4, 5, 6, 7]);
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
    // Issue #1180: ~252-byte Parquet file with OPTIONAL BYTE_ARRAY column, huge page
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
        assert!(
            matches!(err, ParquetError::Corrupt { .. }),
            "expected Format error for ({rg_rows}, {col_vals}, {page_vals}), got {err:?}"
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
        assert!(matches!(err, ParquetError::Corrupt { .. }));
        assert!(start.elapsed() < Duration::from_millis(50));
    }

    // Direct decode_rle_hybrid with bit_width == 0 above MAX_PAGE_VALUES must fail.
    let err = decode_rle_hybrid(&[], 0, 1 << 27).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));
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
    // Issue #1180 comment: `plen` from DELTA_BINARY_PACKED must be validated against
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

    let err = decode_delta_byte_array(&buf, 2, None, usize::MAX, &mut admission(&mut unbounded()))
        .unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));
    assert!(err.to_string().contains("prefix overflow"));
}

#[test]
fn rejects_plain_byte_array_and_fixed_len_oversized_counts() {
    // Issue #1180 comment: dictionary / plain BYTE_ARRAY and FIXED_LEN_BYTE_ARRAY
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
    let dict = TypedValues::ByteArray(vec![b"abcdefgh".to_vec()]);
    let mut out = TypedValues::ByteArray(Vec::new());
    let mut decoded_bytes = 0usize;
    let entry_cost = 8 + std::mem::size_of::<Vec<u8>>();
    let cap = entry_cost + 4;
    // First page fits within cap.
    out.extend_from_dict(&dict, &[0], &mut decoded_bytes, cap)
        .expect("first page fits cap");
    assert_eq!(decoded_bytes, entry_cost);
    // Second page individually fits cap, but cumulative 2 * entry_cost > cap must fail.
    let err = out
        .extend_from_dict(&dict, &[0], &mut decoded_bytes, cap)
        .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);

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
fn remaining_plain_is_enforced_for_every_pool() {
    let d = dict_page(&[b"abc".to_vec()]);
    let i = dict_index_page(2);
    let file = dict_file(&[d, i], 2, Some(8));
    let err = decode_leaves(&file, 0, &[0]).unwrap_err();
    assert!(
        err.to_string().contains("exceed declared uncompressed"),
        "{err}"
    );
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
        .decode_file_bytes(&file, &DecodeOptions::new().with_max_column_bytes(1024))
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
        .decode_file_bytes(&file, &DecodeOptions::default())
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
        .decode_file_bytes(&file, &DecodeOptions::new().with_cancel(&cancel))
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
            max_def: 1,
            max_rep: 1,
            def: vec![1, 1],
            rep: vec![0],
        },
        Levels::Repeated {
            max_def: 1,
            max_rep: 1,
            def: vec![1, 1],
            rep: vec![0, 2],
        },
        Levels::Repeated {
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
    let err =
        decode_delta_byte_array(&buf, 2, None, 4, &mut admission(&mut reservation)).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded, "{err}");
    assert_eq!(reservation.bytes(), 10, "reservation must not have grown");

    let ok = decode_delta_byte_array(&buf, 2, None, 5, &mut admission(&mut reservation)).unwrap();
    assert_eq!(ok, vec![b"a".to_vec(), b"abcd".to_vec()]);
}

#[test]
fn dictionary_entry_storage_is_admitted_from_the_dictionary_page_count() {
    // One data row referencing a dictionary of many one-byte entries: the data-value count
    // (1) says nothing about the dictionary's per-entry `Vec<u8>` descriptors and allocations.
    let entries = vec![vec![7u8]; 2000];
    let file = dict_file(&[dict_page(&entries), dict_index_page(1)], 1, None);
    let parquet = ParquetFile::from_slice(&file).unwrap();
    let estimate = parquet
        .plan(0, &[0])
        .unwrap()
        .admit(&Unbounded)
        .unwrap()
        .reserved_bytes();

    // A pool sized to the estimate cannot also hold the dictionary's retained entries.
    let pool = BoundedPool::new(estimate);
    let err = parquet
        .plan(0, &[0])
        .unwrap()
        .admit(&pool)
        .unwrap()
        .decode_file_bytes(&file, &DecodeOptions::default())
        .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded, "{err}");
    assert_eq!(pool.live_bytes(), 0);

    // With headroom for the dictionary storage it decodes, and the reservation grew for it.
    let pool = BoundedPool::new(estimate + 2000 * 48);
    let rg = parquet
        .plan(0, &[0])
        .unwrap()
        .admit(&pool)
        .unwrap()
        .decode_file_bytes(&file, &DecodeOptions::default())
        .unwrap();
    assert!(rg.reserved_bytes() > estimate);
}

#[cfg(all(feature = "writer", feature = "lz4"))]
mod lz4_compat {
    use super::*;
    use crate::codec::{compress, lz4_hadoop_decompress};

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
                let comp = compress(&raw, codec).unwrap();
                assert_eq!(decompress_page(codec, &comp, n).unwrap(), raw, "{codec} n={n}");
                assert!(decompress_page(codec, &comp, n - 1).is_err(), "{codec} n-1 n={n}");
                assert!(decompress_page(codec, &comp, n + 1).is_err(), "{codec} n+1 n={n}");
            }
        }
    }

    #[test]
    fn zero_output_frames() {
        for codec in all_codecs() {
            let comp = compress(&[], codec).unwrap();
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
        let mut comp = compress(&a, CompressionCodec::Gzip).unwrap();
        comp.extend(compress(&b, CompressionCodec::Gzip).unwrap());
        let mut want = a.clone();
        want.extend(&b);
        assert_eq!(
            decompress_page(CompressionCodec::Gzip, &comp, want.len()).unwrap(),
            want
        );
        assert!(decompress_page(CompressionCodec::Gzip, &comp, want.len() - 1).is_err());
        assert!(decompress_page(CompressionCodec::Gzip, &comp, want.len() + 1).is_err());
        // Zero-output member followed by a data member.
        let mut comp = compress(&[], CompressionCodec::Gzip).unwrap();
        comp.extend(compress(&a, CompressionCodec::Gzip).unwrap());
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
        // Trailing garbage.
        let mut trailing = good.clone();
        trailing.extend_from_slice(&[0, 0, 0, 1]);
        assert!(decompress_page(CompressionCodec::Lz4, &trailing, n).is_err());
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
        assert_eq!(CompressionCodec::Lz4.as_str(), "lz4");
        assert_eq!(CompressionCodec::Lz4Raw.as_str(), "lz4_raw");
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
        assert!(compress(&raw, CompressionCodec::Lz4).is_err());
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
