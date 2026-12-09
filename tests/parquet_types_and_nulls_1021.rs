//! Independent Parquet wide-integer, nullability, encoding, compression, and
//! schema/validity parity tests (`Part of #1021`).
//!
//! Exercises [`ParquetFile::from_slice`] and [`ParquetFile::project_row_group`] across:
//! - Native `INT64` and `UINT64` wide integers above `2^53` (`9_007_199_254_740_993`,
//!   `i64::MAX`, `i64::MIN`, `u64::MAX`) without float64 precision loss
//! - Nullable columns with interleaved nulls, all-null pages, and non-null pages across
//!   multiple row groups and across multi-page column chunks
//! - Supported encodings (`PLAIN`, `RLE_DICTIONARY`, `RLE`, `DELTA_BINARY_PACKED`,
//!   `DataPageV2`) and compression codecs (`UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`, `BROTLI`)
//! - Exact schema metadata, definition/repetition levels, and `into_flat_*` / `take_flat_bytes`
//!   validity and type-checking semantics.

use mini_parquet::compact::{CompactType, CompactWriter};
use mini_parquet::writer::{
    ParquetWriterOptions, WriteColumn, WriteColumnData, compress_page, wrap_data_page_v1,
    write_parquet,
};
use mini_parquet::{
    ColumnOrder, CompressionCodec, Encoding, LogicalType, ParquetError, ParquetFile, PhysicalType,
    Repetition, TypedValues,
};

// ---------------------------------------------------------------------------
// Low-level Parquet spec helpers for encodings/logical types not emitted by
// the high-level `write_parquet` writer (UINT64, RLE_DICTIONARY, RLE bool,
// DELTA_BINARY_PACKED, multi-page chunks, DataPageV2).
// ---------------------------------------------------------------------------

fn encode_uleb128(mut v: u32, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn encode_zigzag_i64(v: i64, out: &mut Vec<u8>) {
    let mut zz = ((v << 1) ^ (v >> 63)) as u64;
    loop {
        let mut byte = (zz & 0x7f) as u8;
        zz >>= 7;
        if zz != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if zz == 0 {
            break;
        }
    }
}

/// Encode 1-bit definition levels (0 = null, 1 = present) in Parquet RLE/bit-packed hybrid
/// format (without the 4-byte length prefix).
fn encode_rle_def_levels_1bit(present: &[bool]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < present.len() {
        let val = present[i];
        let mut run = 1usize;
        while i + run < present.len() && present[i + run] == val {
            run += 1;
        }
        encode_uleb128((run as u32) << 1, &mut out);
        out.push(u8::from(val));
        i += run;
    }
    out
}

/// Wrap a DictionaryPage (`page_type = 2`) with Thrift `PageHeader`.
fn wrap_dict_page(
    uncompressed_len: usize,
    compressed_payload: &[u8],
    num_values: usize,
    encoding: Encoding,
) -> Vec<u8> {
    let mut hdr = CompactWriter::new();
    let mut last = 0i16;
    hdr.write_i32_field(&mut last, 1, 2); // PageType::DICTIONARY_PAGE
    hdr.write_i32_field(&mut last, 2, uncompressed_len as i32);
    hdr.write_i32_field(&mut last, 3, compressed_payload.len() as i32);
    hdr.write_field_hdr(&mut last, 7, CompactType::Struct); // dictionary_page_header
    let mut dl = 0i16;
    hdr.write_i32_field(&mut dl, 1, num_values as i32);
    hdr.write_i32_field(&mut dl, 2, encoding as i32);
    hdr.write_stop();
    hdr.write_stop();

    let mut page = hdr.buf;
    page.extend_from_slice(compressed_payload);
    page
}

/// Wrap a `DataPageV2` (`page_type = 3`) with Thrift `PageHeader`.
fn wrap_data_page_v2(
    num_values: usize,
    num_nulls: usize,
    num_rows: usize,
    encoding: Encoding,
    def_levels_bytes: &[u8],
    raw_values: &[u8],
    codec: CompressionCodec,
) -> Vec<u8> {
    let is_compressed = codec != CompressionCodec::Uncompressed;
    let comp_values = if is_compressed {
        compress_page(raw_values, codec, 3).expect("compress v2 values")
    } else {
        raw_values.to_vec()
    };
    let uncompressed_page_size = def_levels_bytes.len() + raw_values.len();
    let compressed_page_size = def_levels_bytes.len() + comp_values.len();

    let mut hdr = CompactWriter::new();
    let mut last = 0i16;
    hdr.write_i32_field(&mut last, 1, 3); // PageType::DATA_PAGE_V2
    hdr.write_i32_field(&mut last, 2, uncompressed_page_size as i32);
    hdr.write_i32_field(&mut last, 3, compressed_page_size as i32);
    hdr.write_field_hdr(&mut last, 8, CompactType::Struct); // data_page_header_v2
    let mut v2 = 0i16;
    hdr.write_i32_field(&mut v2, 1, num_values as i32);
    hdr.write_i32_field(&mut v2, 2, num_nulls as i32);
    hdr.write_i32_field(&mut v2, 3, num_rows as i32);
    hdr.write_i32_field(&mut v2, 4, encoding as i32);
    hdr.write_i32_field(&mut v2, 5, def_levels_bytes.len() as i32);
    hdr.write_i32_field(&mut v2, 6, 0); // rep_levels_byte_len
    hdr.write_bool_field(&mut v2, 7, is_compressed);
    hdr.write_stop();
    hdr.write_stop();

    let mut page = hdr.buf;
    page.extend_from_slice(def_levels_bytes);
    page.extend_from_slice(&comp_values);
    page
}

struct SingleColChunk {
    chunk_bytes: Vec<u8>,
    num_values: i64,
    uncompressed_size: i64,
    compressed_size: i64,
    dict_page_offset: Option<i64>,
    data_page_offset_rel: i64,
    encodings: Vec<Encoding>,
    stats_min: Option<Vec<u8>>,
    stats_max: Option<Vec<u8>>,
    stats_null_count: Option<i64>,
}

/// Assemble a valid single-column Parquet file from pre-encoded row-group chunks.
fn assemble_single_column_parquet(
    col_name: &str,
    physical_type: PhysicalType,
    repetition: Repetition,
    logical_int: Option<(u8, bool)>,
    converted_type: Option<i32>,
    codec: CompressionCodec,
    chunks: &[SingleColChunk],
) -> Vec<u8> {
    use mini_parquet::fixture::{
        FixtureChunk, FixtureColumnOrders, FixtureLogicalType, FixtureSchema, ParquetFixtureBuilder,
    };

    let mut builder = ParquetFixtureBuilder::new();
    let logical_type = match logical_int {
        Some((bit_width, is_signed)) => FixtureLogicalType::Integer {
            bit_width,
            is_signed,
        },
        None => FixtureLogicalType::None,
    };
    builder.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 1),
        FixtureSchema::typed_leaf(
            col_name,
            physical_type,
            repetition,
            None,
            converted_type,
            logical_type,
        ),
    ]);
    for ch in chunks {
        let rg_start = builder.len();
        let base_off = builder.write_page_bytes(&ch.chunk_bytes);
        builder.push_row_group(
            rg_start,
            ch.num_values,
            ch.uncompressed_size,
            vec![FixtureChunk {
                pt: physical_type,
                path: vec![col_name.to_string()],
                codec,
                encoding: ch.encodings[0],
                offset: base_off + ch.data_page_offset_rel,
                uncomp: ch.uncompressed_size as usize,
                comp: ch.compressed_size as usize,
                num_values: ch.num_values as usize,
                min_value: ch.stats_min.clone(),
                max_value: ch.stats_max.clone(),
                null_count: ch.stats_null_count,
            }],
        );
        if let Some(d_rel) = ch.dict_page_offset {
            builder.with_last_rg_dict_offsets(vec![Some(base_off + d_rel)]);
        }
        if ch.encodings.len() > 1 {
            builder.with_last_rg_encodings(vec![ch.encodings.clone()]);
        }
    }
    builder.set_column_orders(FixtureColumnOrders::TypeDefined(1));
    builder.finish().0
}

// ---------------------------------------------------------------------------
// 1. Wide INT64 and UINT64 precision tests (> 2^53)
// ---------------------------------------------------------------------------

#[test]
fn wide_int64_above_2_53_preserves_bit_exact_values_and_stats() {
    // Values specifically chosen where f64 loses LSB precision (2^53 = 9_007_199_254_740_992).
    const TWO_53: i64 = 1i64 << 53;
    let expected: Vec<Option<i64>> = vec![
        Some(i64::MIN),
        Some(i64::MIN + 1),
        Some(-TWO_53 - 1),
        Some(-TWO_53),
        Some(-1),
        Some(0),
        Some(TWO_53),
        Some(TWO_53 + 1), // 9_007_199_254_740_993 — rounds to 2^53 if cast through f64
        Some(TWO_53 + 3),
        Some(i64::MAX - 1),
        Some(i64::MAX),
    ];
    let optional_expected: Vec<Option<i64>> = vec![
        Some(TWO_53 + 1),
        None,
        Some(i64::MAX),
        None,
        Some(i64::MIN),
        Some(TWO_53 + 7),
        None,
        Some(-TWO_53 - 5),
        Some(0),
        None,
        Some(i64::MAX - 2),
    ];

    // Confirm float64 would indeed have corrupted 9_007_199_254_740_993.
    assert_eq!((TWO_53 + 1) as f64 as i64, TWO_53);

    let cols = [
        WriteColumn::required("req_i64", WriteColumnData::Int64(expected.clone())),
        WriteColumn::optional("opt_i64", WriteColumnData::Int64(optional_expected.clone())),
    ];
    let bytes = write_parquet(
        &cols,
        &ParquetWriterOptions {
            compression: CompressionCodec::Zstd,
            row_group_size: 4,
            ..Default::default()
        },
    )
    .expect("write wide INT64 parquet");

    let file = ParquetFile::from_slice(&bytes).expect("open wide INT64 parquet");
    assert_eq!(file.num_rows(), expected.len() as i64);
    assert_eq!(file.num_row_groups(), 3);

    let mut got_req = Vec::new();
    let mut got_opt = Vec::new();
    for rg in 0..file.num_row_groups() {
        let plan = file
            .project_row_group(rg, &[&["req_i64"], &["opt_i64"]])
            .expect("project wide INT64 row group");

        let req_dec = plan.columns()[0]
            .decode(plan.columns()[0].range().slice(&bytes).unwrap())
            .expect("decode req_i64");
        assert_eq!(req_dec.max_def_level, 0);
        assert_eq!(req_dec.max_rep_level, 0);
        got_req.extend(req_dec.into_flat_i64().expect("into_flat_i64 req"));

        let opt_dec = plan.columns()[1]
            .decode(plan.columns()[1].range().slice(&bytes).unwrap())
            .expect("decode opt_i64");
        assert_eq!(opt_dec.max_def_level, 1);
        assert_eq!(opt_dec.max_rep_level, 0);
        got_opt.extend(opt_dec.into_flat_i64().expect("into_flat_i64 opt"));
    }

    assert_eq!(got_req, expected, "required INT64 values must be bit-exact");
    assert_eq!(
        got_opt, optional_expected,
        "optional INT64 values and null positions must be bit-exact"
    );

    // Verify row-group 0 and row-group 2 statistics retain exact i64::MIN / i64::MAX bounds.
    let meta = file.metadata();
    let leaf_req = meta.leaf_by_path(&["req_i64"]).unwrap();
    let stats_rg0 = meta.row_groups[0].columns[leaf_req.leaf_index]
        .meta_data
        .as_ref()
        .unwrap()
        .statistics
        .as_ref()
        .unwrap();
    assert_eq!(
        stats_rg0.min_max_i64(leaf_req, meta.column_order(leaf_req.leaf_index)),
        Some((i64::MIN, -TWO_53))
    );
    let stats_rg2 = meta.row_groups[2].columns[leaf_req.leaf_index]
        .meta_data
        .as_ref()
        .unwrap()
        .statistics
        .as_ref()
        .unwrap();
    assert_eq!(
        stats_rg2.min_max_i64(leaf_req, meta.column_order(leaf_req.leaf_index)),
        Some((TWO_53 + 3, i64::MAX))
    );
}

#[test]
fn wide_uint64_preserves_bit_exact_values_and_logical_unsigned_metadata() {
    let u64_vals: [Option<u64>; 6] = [
        Some(0),
        Some(9_007_199_254_740_993), // 2^53 + 1
        None,
        Some((1u64 << 63) + 1), // above i64::MAX
        Some(u64::MAX - 1),
        Some(u64::MAX),
    ];

    let present: Vec<bool> = u64_vals.iter().map(Option::is_some).collect();
    let rle_defs = encode_rle_def_levels_1bit(&present);
    let mut raw = Vec::new();
    raw.extend_from_slice(&(rle_defs.len() as u32).to_le_bytes());
    raw.extend_from_slice(&rle_defs);
    for v in u64_vals.iter().flatten() {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let comp = compress_page(&raw, CompressionCodec::Snappy, 3).unwrap();
    let (page, uncomp_sz, comp_sz) =
        wrap_data_page_v1(raw.len(), &comp, u64_vals.len(), Encoding::Plain);

    let chunk = SingleColChunk {
        chunk_bytes: page,
        num_values: u64_vals.len() as i64,
        uncompressed_size: uncomp_sz as i64,
        compressed_size: comp_sz as i64,
        dict_page_offset: None,
        data_page_offset_rel: 0,
        encodings: vec![Encoding::Plain, Encoding::Rle],
        stats_min: Some(0u64.to_le_bytes().to_vec()),
        stats_max: Some(u64::MAX.to_le_bytes().to_vec()),
        stats_null_count: Some(1),
    };

    let bytes = assemble_single_column_parquet(
        "uid",
        PhysicalType::Int64,
        Repetition::Optional,
        Some((64, false)), // LogicalType::Integer { bit_width: 64, is_signed: false }
        Some(14),          // ConvertedType::UINT_64
        CompressionCodec::Snappy,
        &[chunk],
    );

    let file = ParquetFile::from_slice(&bytes).expect("open UINT64 parquet");
    let leaf = file.metadata().leaf_by_path(&["uid"]).unwrap();
    assert_eq!(
        leaf.logical_type,
        Some(LogicalType::Integer {
            bit_width: 64,
            is_signed: false
        })
    );
    assert!(leaf.is_unsigned_int());
    assert_eq!(
        file.metadata().column_order(leaf.leaf_index),
        ColumnOrder::TypeDefinedOrder
    );

    // Signed stats helper must refuse to misinterpret UINT64 bounds as signed i64.
    let stats = file.metadata().row_groups[0].columns[0]
        .meta_data
        .as_ref()
        .unwrap()
        .statistics
        .as_ref()
        .unwrap();
    assert_eq!(
        stats.min_max_i64(leaf, file.metadata().column_order(0)),
        None,
        "min_max_i64 must not reinterpret unsigned UINT64 stats as signed"
    );
    assert_eq!(stats.null_count, Some(1));

    let plan = file.project_row_group(0, &[&["uid"]]).unwrap();
    let decoded = plan.columns()[0]
        .decode(plan.columns()[0].range().slice(&bytes).unwrap())
        .expect("decode UINT64 column");
    assert_eq!(decoded.def_levels, vec![1, 1, 0, 1, 1, 1]);
    let flat_u64: Vec<Option<u64>> = decoded
        .into_flat_i64()
        .expect("into_flat_i64")
        .into_iter()
        .map(|opt| opt.map(|v| v as u64))
        .collect();
    assert_eq!(flat_u64, u64_vals);
}

// ---------------------------------------------------------------------------
// 2. Interleaved nulls, all-null pages, and non-null pages across row groups
// ---------------------------------------------------------------------------

#[test]
fn nullable_columns_interleaved_all_null_and_non_null_across_row_groups() {
    // 3 row groups of 4 rows each (12 total rows):
    //   RG 0: interleaved nulls [Some, None, Some, None]
    //   RG 1: all-null page     [None, None, None, None]
    //   RG 2: all-non-null page [Some, Some, Some, Some]
    let bools = vec![
        Some(true),
        None,
        Some(false),
        None,
        None,
        None,
        None,
        None,
        Some(false),
        Some(true),
        Some(true),
        Some(false),
    ];
    let i32s = vec![
        Some(-100),
        None,
        Some(42),
        None,
        None,
        None,
        None,
        None,
        Some(i32::MIN),
        Some(0),
        Some(1),
        Some(i32::MAX),
    ];
    let i64s = vec![
        Some(9_007_199_254_740_993),
        None,
        Some(-9_007_199_254_740_995),
        None,
        None,
        None,
        None,
        None,
        Some(i64::MIN),
        Some(0),
        Some(1),
        Some(i64::MAX),
    ];
    let f32s = vec![
        Some(1.25f32),
        None,
        Some(-0.5f32),
        None,
        None,
        None,
        None,
        None,
        Some(0.0f32),
        Some(3.5f32),
        Some(-10.25f32),
        Some(42.0f32),
    ];
    let f64s = vec![
        Some(12.5),
        None,
        Some(-0.125),
        None,
        None,
        None,
        None,
        None,
        Some(0.0),
        Some(1e-9),
        Some(1e9),
        Some(-999.5),
    ];
    let strs: Vec<Option<String>> = vec![
        Some("alpha".into()),
        None,
        Some(String::new()),
        None,
        None,
        None,
        None,
        None,
        Some("rg2_0".into()),
        Some("rg2_1".into()),
        Some("rg2_2".into()),
        Some("rg2_3".into()),
    ];
    let bins: Vec<Option<Vec<u8>>> = vec![
        Some(vec![0x00, 0xff, 0x10]),
        None,
        Some(vec![]),
        None,
        None,
        None,
        None,
        None,
        Some(vec![1]),
        Some(vec![2, 3]),
        Some(vec![4, 5, 6]),
        Some(vec![7, 8, 9, 10]),
    ];

    let cols = [
        WriteColumn::optional("b", WriteColumnData::Bool(bools.clone())),
        WriteColumn::optional("i32", WriteColumnData::Int32(i32s.clone())),
        WriteColumn::optional("i64", WriteColumnData::Int64(i64s.clone())),
        WriteColumn::optional("f32", WriteColumnData::Float32(f32s.clone())),
        WriteColumn::optional("f64", WriteColumnData::Float64(f64s.clone())),
        WriteColumn::optional("s", WriteColumnData::Utf8(strs.clone())),
        WriteColumn::optional("bin", WriteColumnData::Binary(bins.clone())),
    ];

    let bytes = write_parquet(
        &cols,
        &ParquetWriterOptions {
            compression: CompressionCodec::Snappy,
            row_group_size: 4,
            ..Default::default()
        },
    )
    .expect("write nullable multi-rg parquet");

    let file = ParquetFile::from_slice(&bytes).expect("open nullable multi-rg parquet");
    assert_eq!(file.num_row_groups(), 3);
    assert_eq!(file.num_rows(), 12);

    let expected_null_counts = [2i64, 4, 0];
    let expected_def_levels = [
        vec![1u16, 0, 1, 0],
        vec![0u16, 0, 0, 0],
        vec![1u16, 1, 1, 1],
    ];

    for rg in 0..3 {
        let lo = rg * 4;
        let hi = lo + 4;
        let plan = file
            .project_row_group(
                rg,
                &[
                    &["b"],
                    &["i32"],
                    &["i64"],
                    &["f32"],
                    &["f64"],
                    &["s"],
                    &["bin"],
                ],
            )
            .expect("project all 7 nullable columns");
        assert_eq!(plan.num_rows(), 4);

        // Verify exact null_count stats per column in this row group.
        for col_idx in 0..7 {
            let stats = file.metadata().row_groups[rg].columns[col_idx]
                .meta_data
                .as_ref()
                .unwrap()
                .statistics
                .as_ref()
                .unwrap();
            assert_eq!(
                stats.null_count,
                Some(expected_null_counts[rg]),
                "RG {rg} col {col_idx} null_count mismatch"
            );
            if rg == 1 {
                assert!(
                    stats.min_value.is_none() && stats.max_value.is_none(),
                    "all-null RG {rg} col {col_idx} must have no min/max stats"
                );
            }
        }

        let decode = |i: usize| {
            let c = &plan.columns()[i];
            let dc = c.decode(c.range().slice(&bytes).unwrap()).unwrap();
            assert_eq!(dc.max_def_level, 1);
            assert_eq!(dc.max_rep_level, 0);
            assert_eq!(dc.def_levels, expected_def_levels[rg]);
            dc
        };

        assert_eq!(decode(0).into_flat_bool().unwrap(), bools[lo..hi]);
        let expected_i32_as_i64: Vec<Option<i64>> =
            i32s[lo..hi].iter().map(|v| v.map(i64::from)).collect();
        assert_eq!(decode(1).into_flat_i64().unwrap(), expected_i32_as_i64);
        assert_eq!(decode(2).into_flat_i64().unwrap(), i64s[lo..hi]);
        let expected_f32_as_f64: Vec<Option<f64>> =
            f32s[lo..hi].iter().map(|v| v.map(f64::from)).collect();
        assert_eq!(decode(3).into_flat_f64().unwrap(), expected_f32_as_f64);
        assert_eq!(decode(4).into_flat_f64().unwrap(), f64s[lo..hi]);
        assert_eq!(decode(5).into_flat_strings().unwrap(), strs[lo..hi]);
        assert_eq!(decode(6).take_flat_bytes().unwrap(), bins[lo..hi]);
    }
}

#[test]
fn single_row_group_multi_page_chunk_concatenates_interleaved_all_null_and_dense_pages() {
    // One column chunk with 3 consecutive DataPage v1 pages:
    //   Page 0: [Some(10), None, Some(30)]
    //   Page 1: [None, None] (all-null page)
    //   Page 2: [Some(9_007_199_254_740_993), Some(i64::MAX)] (all non-null)
    let pages_data: [&[Option<i64>]; 3] = [
        &[Some(10), None, Some(30)],
        &[None, None],
        &[Some(9_007_199_254_740_993), Some(i64::MAX)],
    ];

    let mut chunk_bytes = Vec::new();
    let mut total_uncomp = 0usize;
    let mut total_comp = 0usize;
    for page_vals in pages_data {
        let present: Vec<bool> = page_vals.iter().map(Option::is_some).collect();
        let def_rle = encode_rle_def_levels_1bit(&present);
        let mut raw = Vec::new();
        raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
        raw.extend_from_slice(&def_rle);
        for v in page_vals.iter().flatten() {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let comp = compress_page(&raw, CompressionCodec::Zstd, 3).unwrap();
        let (pg, u, c) = wrap_data_page_v1(raw.len(), &comp, page_vals.len(), Encoding::Plain);
        chunk_bytes.extend_from_slice(&pg);
        total_uncomp += u;
        total_comp += c;
    }

    let chunk = SingleColChunk {
        chunk_bytes,
        num_values: 7,
        uncompressed_size: total_uncomp as i64,
        compressed_size: total_comp as i64,
        dict_page_offset: None,
        data_page_offset_rel: 0,
        encodings: vec![Encoding::Plain, Encoding::Rle],
        stats_min: Some(10i64.to_le_bytes().to_vec()),
        stats_max: Some(i64::MAX.to_le_bytes().to_vec()),
        stats_null_count: Some(3),
    };

    let bytes = assemble_single_column_parquet(
        "multi_page_i64",
        PhysicalType::Int64,
        Repetition::Optional,
        None,
        None,
        CompressionCodec::Zstd,
        &[chunk],
    );

    let file = ParquetFile::from_slice(&bytes).expect("open multi-page parquet");
    let plan = file.project_row_group(0, &[&["multi_page_i64"]]).unwrap();
    let dec = plan.columns()[0]
        .decode(plan.columns()[0].range().slice(&bytes).unwrap())
        .expect("decode multi-page chunk");
    assert_eq!(dec.def_levels, vec![1, 0, 1, 0, 0, 1, 1]);
    assert_eq!(
        dec.into_flat_i64().unwrap(),
        vec![
            Some(10),
            None,
            Some(30),
            None,
            None,
            Some(9_007_199_254_740_993),
            Some(i64::MAX),
        ]
    );
}

// ---------------------------------------------------------------------------
// 3. Compression codecs and encodings parity
// ---------------------------------------------------------------------------

#[test]
fn all_supported_compression_codecs_roundtrip_identically() {
    #[cfg_attr(not(feature = "brotli"), allow(unused_mut))]
    let mut codecs = vec![
        CompressionCodec::Uncompressed,
        CompressionCodec::Snappy,
        CompressionCodec::Gzip,
        CompressionCodec::Zstd,
    ];
    #[cfg(feature = "brotli")]
    codecs.push(CompressionCodec::Brotli);

    let i64_vals: Vec<Option<i64>> = vec![
        Some(i64::MIN),
        None,
        Some(9_007_199_254_740_993),
        Some(9_007_199_254_740_994),
        None,
        Some(i64::MAX),
    ];
    let str_vals: Vec<Option<String>> = vec![
        Some("sentinel-2-l2a".into()),
        Some("sentinel-2-l2a".into()),
        None,
        Some("landsat-c2-l2".into()),
        Some("".into()),
        None,
    ];
    let f64_vals: Vec<Option<f64>> = vec![
        Some(-122.4194),
        Some(37.7749),
        None,
        Some(0.0),
        Some(179.9999),
        Some(-89.5),
    ];
    let cols = [
        WriteColumn::optional("id", WriteColumnData::Int64(i64_vals.clone())),
        WriteColumn::optional("collection", WriteColumnData::Utf8(str_vals.clone())),
        WriteColumn::optional("coord", WriteColumnData::Float64(f64_vals.clone())),
    ];

    for codec in codecs {
        let bytes = write_parquet(
            &cols,
            &ParquetWriterOptions {
                compression: codec,
                row_group_size: 2,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("write_parquet failed for codec {codec}: {e}"));

        let file = ParquetFile::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("ParquetFile::from_slice failed for codec {codec}: {e}"));
        assert_eq!(file.num_row_groups(), 3);

        let mut got_id = Vec::new();
        let mut got_col = Vec::new();
        let mut got_coord = Vec::new();
        for rg in 0..3 {
            let plan = file
                .project_row_group(rg, &[&["id"], &["collection"], &["coord"]])
                .unwrap();
            got_id.extend(
                plan.columns()[0]
                    .decode(plan.columns()[0].range().slice(&bytes).unwrap())
                    .unwrap()
                    .into_flat_i64()
                    .unwrap(),
            );
            got_col.extend(
                plan.columns()[1]
                    .decode(plan.columns()[1].range().slice(&bytes).unwrap())
                    .unwrap()
                    .into_flat_strings()
                    .unwrap(),
            );
            got_coord.extend(
                plan.columns()[2]
                    .decode(plan.columns()[2].range().slice(&bytes).unwrap())
                    .unwrap()
                    .into_flat_f64()
                    .unwrap(),
            );
        }

        assert_eq!(got_id, i64_vals, "id mismatch for codec {codec}");
        assert_eq!(got_col, str_vals, "collection mismatch for codec {codec}");
        assert_eq!(got_coord, f64_vals, "coord mismatch for codec {codec}");
    }
}

#[test]
fn rle_dictionary_encoding_with_nulls_and_wide_int64() {
    // Dictionary entries: [9_007_199_254_740_993, i64::MAX, i64::MIN]
    let dict_vals = [9_007_199_254_740_993_i64, i64::MAX, i64::MIN];
    let mut dict_raw = Vec::new();
    for v in dict_vals {
        dict_raw.extend_from_slice(&v.to_le_bytes());
    }
    let dict_comp = compress_page(&dict_raw, CompressionCodec::Zstd, 3).unwrap();
    let dict_page = wrap_dict_page(dict_raw.len(), &dict_comp, dict_vals.len(), Encoding::Plain);

    // 6 rows: [Some(dict[0]), None, Some(dict[2]), Some(dict[0]), None, Some(dict[1])]
    let present = [true, false, true, true, false, true];
    let def_rle = encode_rle_def_levels_1bit(&present);

    // RLE-encoded dictionary indices for the 4 non-null entries: [0, 2, 0, 1]
    // bit_width = 2 (covers 0..=3), bit-packed run of 1 group (8 values, 2 bytes):
    // header = (1 << 1) | 1 = 3; packed 2-bit values: 0 | (2 << 2) | (0 << 4) | (1 << 6) = 0x48
    let mut data_raw = Vec::new();
    data_raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
    data_raw.extend_from_slice(&def_rle);
    data_raw.push(2u8); // index bit_width
    data_raw.push(0x03u8); // bit-packed run of 1*8 values
    data_raw.push(0x48u8); // indices 0, 2, 0, 1
    data_raw.push(0x00u8); // trailing padding for the 8-value group

    let data_comp = compress_page(&data_raw, CompressionCodec::Zstd, 3).unwrap();
    let (data_page, _, _) = wrap_data_page_v1(
        data_raw.len(),
        &data_comp,
        present.len(),
        Encoding::RleDictionary,
    );

    let data_offset_rel = dict_page.len() as i64;
    let total_uncomp = (dict_page.len() - dict_comp.len() + dict_raw.len())
        + (data_page.len() - data_comp.len() + data_raw.len());
    let mut chunk_bytes = dict_page;
    chunk_bytes.extend_from_slice(&data_page);
    let total_comp = chunk_bytes.len();

    let chunk = SingleColChunk {
        chunk_bytes,
        num_values: present.len() as i64,
        uncompressed_size: total_uncomp as i64,
        compressed_size: total_comp as i64,
        dict_page_offset: Some(0),
        data_page_offset_rel: data_offset_rel,
        encodings: vec![Encoding::Plain, Encoding::RleDictionary, Encoding::Rle],
        stats_min: Some(i64::MIN.to_le_bytes().to_vec()),
        stats_max: Some(i64::MAX.to_le_bytes().to_vec()),
        stats_null_count: Some(2),
    };

    let bytes = assemble_single_column_parquet(
        "dict_i64",
        PhysicalType::Int64,
        Repetition::Optional,
        None,
        None,
        CompressionCodec::Zstd,
        &[chunk],
    );

    let file = ParquetFile::from_slice(&bytes).expect("open RLE_DICTIONARY parquet");
    let plan = file.project_row_group(0, &[&["dict_i64"]]).unwrap();
    let dec = plan.columns()[0]
        .decode(plan.columns()[0].range().slice(&bytes).unwrap())
        .expect("decode RLE_DICTIONARY column");
    assert_eq!(dec.def_levels, vec![1, 0, 1, 1, 0, 1]);
    assert_eq!(
        dec.into_flat_i64().unwrap(),
        vec![
            Some(9_007_199_254_740_993),
            None,
            Some(i64::MIN),
            Some(9_007_199_254_740_993),
            None,
            Some(i64::MAX),
        ]
    );
}

#[test]
fn delta_binary_packed_and_rle_bool_and_datapage_v2_roundtrip() {
    // (a) DELTA_BINARY_PACKED INT64 above 2^53: [2^53 + 1, 2^53 + 4, 2^53 + 7, 2^53 + 10]
    let base = (1i64 << 53) + 1;
    let mut delta = Vec::new();
    encode_uleb128(128, &mut delta); // block_size
    encode_uleb128(4, &mut delta); // miniblocks_per_block
    encode_uleb128(4, &mut delta); // total_count
    encode_zigzag_i64(base, &mut delta); // first_value
    encode_zigzag_i64(3, &mut delta); // min_delta = +3
    delta.extend_from_slice(&[0, 0, 0, 0]); // constant delta -> bit_width = 0

    let (pg, u, c) = wrap_data_page_v1(delta.len(), &delta, 4, Encoding::DeltaBinaryPacked);
    let delta_file = assemble_single_column_parquet(
        "delta_i64",
        PhysicalType::Int64,
        Repetition::Required,
        None,
        None,
        CompressionCodec::Uncompressed,
        &[SingleColChunk {
            chunk_bytes: pg,
            num_values: 4,
            uncompressed_size: u as i64,
            compressed_size: c as i64,
            dict_page_offset: None,
            data_page_offset_rel: 0,
            encodings: vec![Encoding::DeltaBinaryPacked],
            stats_min: None,
            stats_max: None,
            stats_null_count: None,
        }],
    );
    let pf = ParquetFile::from_slice(&delta_file).unwrap();
    let plan = pf.project_row_group(0, &[&["delta_i64"]]).unwrap();
    let vals = plan.columns()[0]
        .decode(plan.columns()[0].range().slice(&delta_file).unwrap())
        .unwrap()
        .into_flat_i64()
        .unwrap();
    assert_eq!(
        vals,
        vec![Some(base), Some(base + 3), Some(base + 6), Some(base + 9)]
    );

    // (b) RLE-encoded BOOLEAN column: [true, true, false, false, false]
    let bool_rle = encode_rle_def_levels_1bit(&[true, true, false, false, false]);
    let mut bool_raw = Vec::new();
    bool_raw.extend_from_slice(&(bool_rle.len() as u32).to_le_bytes());
    bool_raw.extend_from_slice(&bool_rle);
    let (bpg, bu, bc) = wrap_data_page_v1(bool_raw.len(), &bool_raw, 5, Encoding::Rle);
    let bool_file = assemble_single_column_parquet(
        "flags",
        PhysicalType::Boolean,
        Repetition::Required,
        None,
        None,
        CompressionCodec::Uncompressed,
        &[SingleColChunk {
            chunk_bytes: bpg,
            num_values: 5,
            uncompressed_size: bu as i64,
            compressed_size: bc as i64,
            dict_page_offset: None,
            data_page_offset_rel: 0,
            encodings: vec![Encoding::Rle],
            stats_min: None,
            stats_max: None,
            stats_null_count: None,
        }],
    );
    let pf = ParquetFile::from_slice(&bool_file).unwrap();
    let plan = pf.project_row_group(0, &[&["flags"]]).unwrap();
    let bvals = plan.columns()[0]
        .decode(plan.columns()[0].range().slice(&bool_file).unwrap())
        .unwrap()
        .into_flat_bool()
        .unwrap();
    assert_eq!(
        bvals,
        vec![
            Some(true),
            Some(true),
            Some(false),
            Some(false),
            Some(false)
        ]
    );

    // (c) DataPageV2 optional column with interleaved nulls and Snappy compression
    let v2_present = [false, true, false, true];
    let v2_defs = encode_rle_def_levels_1bit(&v2_present);
    let mut v2_vals_raw = Vec::new();
    v2_vals_raw.extend_from_slice(&(9_007_199_254_740_993_i64).to_le_bytes());
    v2_vals_raw.extend_from_slice(&i64::MIN.to_le_bytes());
    let v2_page = wrap_data_page_v2(
        4,
        2,
        4,
        Encoding::Plain,
        &v2_defs,
        &v2_vals_raw,
        CompressionCodec::Snappy,
    );
    let v2_len = v2_page.len() as i64;
    let v2_file = assemble_single_column_parquet(
        "v2_i64",
        PhysicalType::Int64,
        Repetition::Optional,
        None,
        None,
        CompressionCodec::Snappy,
        &[SingleColChunk {
            chunk_bytes: v2_page,
            num_values: 4,
            uncompressed_size: v2_len,
            compressed_size: v2_len,
            dict_page_offset: None,
            data_page_offset_rel: 0,
            encodings: vec![Encoding::Plain],
            stats_min: None,
            stats_max: None,
            stats_null_count: Some(2),
        }],
    );
    let pf = ParquetFile::from_slice(&v2_file).unwrap();
    let plan = pf.project_row_group(0, &[&["v2_i64"]]).unwrap();
    let dec = plan.columns()[0]
        .decode(plan.columns()[0].range().slice(&v2_file).unwrap())
        .unwrap();
    assert_eq!(dec.def_levels, vec![0, 1, 0, 1]);
    assert_eq!(
        dec.into_flat_i64().unwrap(),
        vec![None, Some(9_007_199_254_740_993), None, Some(i64::MIN)]
    );
}

// ---------------------------------------------------------------------------
// 4. Schema & validity bitmap / typed-column conversion checks
// ---------------------------------------------------------------------------

#[test]
fn typed_column_conversions_enforce_type_and_utf8_validity() {
    let cols = [
        WriteColumn::required("i64_col", WriteColumnData::Int64(vec![Some(7), Some(8)])),
        WriteColumn::required(
            "f64_col",
            WriteColumnData::Float64(vec![Some(1.5), Some(2.5)]),
        ),
        WriteColumn::optional(
            "raw_bin",
            WriteColumnData::Binary(vec![Some(vec![0xff, 0xfe]), None]),
        ),
    ];
    let bytes = write_parquet(&cols, &ParquetWriterOptions::default()).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let plan = file
        .project_row_group(0, &[&["raw_bin"], &["f64_col"], &["i64_col"]])
        .unwrap();

    // Projection preserves caller order and supports named lookup.
    assert_eq!(plan.columns()[0].path(), &["raw_bin"]);
    assert_eq!(plan.columns()[1].path(), &["f64_col"]);
    assert_eq!(plan.columns()[2].path(), &["i64_col"]);
    assert!(plan.column(&["i64_col"]).is_some());
    assert!(plan.column(&["nonexistent"]).is_none());

    let raw_col = plan.columns()[0]
        .decode(plan.columns()[0].range().slice(&bytes).unwrap())
        .unwrap();
    assert!(matches!(raw_col.values, TypedValues::ByteArray(ref v) if v.len() == 1));
    // Invalid UTF-8 bytes must fail `into_flat_strings` while succeeding via `take_flat_bytes`.
    assert!(matches!(
        raw_col.clone().into_flat_strings(),
        Err(ParquetError::Format(_))
    ));
    assert_eq!(
        raw_col.take_flat_bytes().unwrap(),
        vec![Some(vec![0xff, 0xfe]), None]
    );

    // Cross-type mismatches must return `ParquetError::Format`.
    let f64_col = plan.columns()[1]
        .decode(plan.columns()[1].range().slice(&bytes).unwrap())
        .unwrap();
    assert!(matches!(
        f64_col.clone().into_flat_i64(),
        Err(ParquetError::Format(_))
    ));
    assert!(matches!(
        f64_col.into_flat_bool(),
        Err(ParquetError::Format(_))
    ));

    let i64_col = plan.columns()[2]
        .decode(plan.columns()[2].range().slice(&bytes).unwrap())
        .unwrap();
    assert!(matches!(
        i64_col.clone().into_flat_f64(),
        Err(ParquetError::Format(_))
    ));
    assert!(matches!(
        i64_col.into_flat_strings(),
        Err(ParquetError::Format(_))
    ));

    // Unknown column path must return `ParquetError::UnknownColumn`.
    assert!(matches!(
        file.project_row_group(0, &[&["does_not_exist"]]),
        Err(ParquetError::UnknownColumn { path }) if path == vec!["does_not_exist"]
    ));
}
