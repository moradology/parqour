//! Independent Parquet wide-integer, nullability, encoding, compression, and
//! schema/validity parity tests.
//!
//! Exercises [`ParquetFile::from_slice`], [`ParquetFile::plan`] and row-group decoding across:
//! - Native `INT64` and `UINT64` wide integers above `2^53` (`9_007_199_254_740_993`,
//!   `i64::MAX`, `i64::MIN`, `u64::MAX`) without float64 precision loss
//! - Nullable columns with interleaved nulls, all-null pages, and non-null pages across
//!   multiple row groups and across multi-page column chunks
//! - Supported encodings (`PLAIN`, `RLE_DICTIONARY`, `RLE`, `DELTA_BINARY_PACKED`,
//!   `DataPageV2`) and compression codecs (`UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`, `BROTLI`)
//! - Exact schema metadata, definition/repetition levels, and typed reads
//!   validity and type-checking semantics.

#[path = "../src/test_support/mod.rs"]
mod common;

use common::decode_path;
use common::pages::{encode_uleb128, encode_v1_def_levels, encode_zigzag_i64, wrap_data_page_v1};
use parqour::{CompressionCodec, Encoding, PhysicalType, Repetition};

use common::decode_leaves;
use common::writer::{Column, ColumnData, Values, WriterOptions, write_parquet};
use parqour::ParquetFile;

// ---------------------------------------------------------------------------
// Low-level Parquet spec helpers for encodings/logical types not emitted by
// the high-level `write_parquet` writer (UINT64, RLE_DICTIONARY, RLE bool,
// DELTA_BINARY_PACKED, multi-page chunks, DataPageV2).
// ---------------------------------------------------------------------------

fn writer_options(codec: CompressionCodec, row_group_size: usize) -> WriterOptions {
    WriterOptions::default()
        .with_compression(codec)
        .with_row_group_size(row_group_size)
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
    use common::fixture::{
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

#[cfg(feature = "zstd")]
#[test]
fn wide_int64_above_2_53_preserves_bit_exact_values_and_stats() {
    // Values specifically chosen where f64 loses LSB precision (2^53 = 9_007_199_254_740_992).
    const TWO_53: i64 = 1i64 << 53;
    let expected: Vec<i64> = vec![
        i64::MIN,
        i64::MIN + 1,
        -TWO_53 - 1,
        -TWO_53,
        -1,
        0,
        TWO_53,
        TWO_53 + 1, // 9_007_199_254_740_993 — rounds to 2^53 if cast through f64
        TWO_53 + 3,
        i64::MAX - 1,
        i64::MAX,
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
        Column::new(
            "req_i64",
            ColumnData::Int64(Values::Required(expected.clone())),
        ),
        Column::new(
            "opt_i64",
            ColumnData::Int64(Values::Optional(optional_expected.clone())),
        ),
    ];
    let bytes = write_parquet(&cols, &writer_options(CompressionCodec::Zstd, 4))
        .expect("write wide INT64 parquet");

    let file = ParquetFile::from_slice(&bytes).expect("open wide INT64 parquet");
    assert_eq!(file.num_rows(), expected.len() as u64);
    assert_eq!(file.num_row_groups(), 3);

    let req_leaf = file.leaf_index(&["req_i64"]).unwrap();
    let opt_leaf = file.leaf_index(&["opt_i64"]).unwrap();

    let mut got_req = Vec::new();
    let mut got_opt = Vec::new();
    for rg in 0..file.num_row_groups() {
        let mut decoded =
            decode_leaves(&bytes, rg, &[req_leaf, opt_leaf]).expect("decode wide INT64 row group");

        let req_dec = decoded.take(req_leaf).expect("req_i64 decoded");
        assert_eq!(req_dec.levels().max_def_level(), 0);
        assert_eq!(req_dec.levels().max_rep_level(), 0);
        got_req.extend(req_dec.read::<Vec<Option<i64>>>().expect("read i64 req"));

        let opt_dec = decoded.take(opt_leaf).expect("opt_i64 decoded");
        assert_eq!(opt_dec.levels().max_def_level(), 1);
        assert_eq!(opt_dec.levels().max_rep_level(), 0);
        got_opt.extend(opt_dec.read::<Vec<Option<i64>>>().expect("read i64 opt"));
    }

    let expected_some: Vec<Option<i64>> = expected.iter().copied().map(Some).collect();
    assert_eq!(
        got_req, expected_some,
        "required INT64 values must be bit-exact"
    );
    assert_eq!(
        got_opt, optional_expected,
        "optional INT64 values and null positions must be bit-exact"
    );

    // Verify row-group 0 and row-group 2 statistics retain exact i64::MIN / i64::MAX bounds.
    let meta = file.metadata();
    let leaf_req = meta.leaf_by_path(&["req_i64"]).unwrap();

    assert_eq!(
        file.min_max::<i64>(0, leaf_req.leaf_index()),
        Some((i64::MIN, -TWO_53))
    );

    assert_eq!(
        file.min_max::<i64>(2, leaf_req.leaf_index()),
        Some((TWO_53 + 3, i64::MAX))
    );
}

#[cfg(feature = "snappy")]
#[test]
fn wide_uint64_preserves_bit_exact_values_and_logical_unsigned_metadata() {
    use parqour::{ColumnOrder, LogicalType, ParquetFile};

    let u64_vals: [Option<u64>; 6] = [
        Some(0),
        Some(9_007_199_254_740_993), // 2^53 + 1
        None,
        Some((1u64 << 63) + 1), // above i64::MAX
        Some(u64::MAX - 1),
        Some(u64::MAX),
    ];

    let present: Vec<bool> = u64_vals.iter().map(Option::is_some).collect();
    let mut raw = encode_v1_def_levels(&present);
    for v in u64_vals.iter().flatten() {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let comp = common::codecs::compress(&raw, CompressionCodec::Snappy);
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
        leaf.logical_type(),
        Some(&LogicalType::Integer {
            bit_width: 64,
            is_signed: false,
        })
    );
    assert!(leaf.is_unsigned_int());
    assert_eq!(
        file.metadata().column_order(leaf.leaf_index()),
        ColumnOrder::TypeDefinedOrder
    );

    // Signed stats helper must refuse to misinterpret UINT64 bounds as signed i64.
    let stats = file.metadata().row_groups()[0]
        .column(0)
        .unwrap()
        .statistics()
        .unwrap();
    assert_eq!(
        file.min_max::<i64>(0, 0),
        None,
        "min_max_i64 must not reinterpret unsigned UINT64 stats as signed"
    );
    assert_eq!(stats.null_count(), Some(1));

    let decoded = decode_path(&bytes, 0, &["uid"]).expect("decode UINT64 column");
    assert_eq!(
        decoded.levels().def_levels(),
        Some(&[1u16, 1, 0, 1, 1, 1][..])
    );
    let (values, levels) = decoded.clone().into_parts();
    let rebuilt = parqour::DecodedColumn::new(values, levels).unwrap();
    assert!(rebuilt.iter_flat_i64().is_err());
    assert_eq!(rebuilt, decoded);
    let flat_u64 = decoded
        .clone()
        .read::<Vec<Option<u64>>>()
        .expect("read u64");
    assert_eq!(flat_u64, u64_vals);
    // Values above i64::MAX must not silently wrap to negative i64.
    assert!(decoded.iter_flat_i64().is_err());
    let err = decoded.read::<Vec<Option<i64>>>().unwrap_err();
    assert!(err.to_string().contains("UINT_64"), "{err}");

    // Same through `DecodedRowGroup::read`.
    let leaf_idx = file.leaf_index(&["uid"]).unwrap();
    let opts = parqour::DecodeOptions::default();
    let mut rg = file.decode_slice(0, &[leaf_idx], &bytes, &opts).unwrap();
    assert!(rg.read::<Vec<Option<i64>>>(leaf_idx).is_err());
    let mut rg = file.decode_slice(0, &[leaf_idx], &bytes, &opts).unwrap();
    assert_eq!(rg.read::<Vec<Option<u64>>>(leaf_idx).unwrap(), u64_vals);
}

#[cfg(feature = "snappy")]
#[test]
fn double_ignores_stray_unsigned_annotation() {
    let value = -12.5_f64;
    let (bytes, _, file) = single_required_int_file(
        PhysicalType::Double,
        64,
        14,
        value.to_le_bytes().to_vec(),
        1,
    );
    assert!(
        file.metadata()
            .leaf_by_path(&["v"])
            .unwrap()
            .is_unsigned_int()
    );
    let decoded = decode_path(&bytes, 0, &["v"]).unwrap();
    let (parts, _) = decoded.into_parts();
    assert_eq!(parts.values, parqour::TypedValues::Double(vec![value]));
    assert!(!parts.unsigned);
}

#[cfg(feature = "snappy")]
#[test]
fn uint64_within_i64_range_reads_as_i64_and_u64() {
    let vals = [0u64, 5, i64::MAX as u64];
    let (bytes, leaf_idx, file) = single_required_int_file(
        PhysicalType::Int64,
        64,
        14,
        vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        vals.len(),
    );
    let opts = parqour::DecodeOptions::default();
    let mut rg = file.decode_slice(0, &[leaf_idx], &bytes, &opts).unwrap();
    assert_eq!(
        rg.column(leaf_idx)
            .unwrap()
            .iter_flat_i64()
            .unwrap()
            .collect::<Vec<_>>(),
        [Some(0), Some(5), Some(i64::MAX)]
    );
    assert_eq!(rg.read::<Vec<i64>>(leaf_idx).unwrap(), vec![0, 5, i64::MAX]);
    let mut rg = file.decode_slice(0, &[leaf_idx], &bytes, &opts).unwrap();
    assert_eq!(rg.read::<Vec<u64>>(leaf_idx).unwrap(), vals.to_vec());
}

#[cfg(feature = "snappy")]
#[test]
fn uint32_above_i32_max_reads_zero_extended_as_i64_and_as_u32() {
    let vals = [0u32, 7, 3_000_000_000, u32::MAX];
    let (bytes, leaf_idx, file) = single_required_int_file(
        PhysicalType::Int32,
        32,
        13,
        vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        vals.len(),
    );
    let opts = parqour::DecodeOptions::default();

    let mut rg = file.decode_slice(0, &[leaf_idx], &bytes, &opts).unwrap();
    assert_eq!(
        rg.column(leaf_idx)
            .unwrap()
            .iter_flat_i64()
            .unwrap()
            .collect::<Vec<_>>(),
        vals.map(|v| Some(i64::from(v)))
    );
    let as_i64: Vec<i64> = rg.read(leaf_idx).unwrap();
    assert_eq!(as_i64, vec![0, 7, 3_000_000_000, u32::MAX as i64]);

    let mut rg = file.decode_slice(0, &[leaf_idx], &bytes, &opts).unwrap();
    let as_u32: Vec<u32> = rg.read(leaf_idx).unwrap();
    assert_eq!(as_u32, vals.to_vec());

    let mut rg = file.decode_slice(0, &[leaf_idx], &bytes, &opts).unwrap();
    let as_opt_u32: Vec<Option<u32>> = rg.read(leaf_idx).unwrap();
    assert_eq!(
        as_opt_u32,
        vals.iter().map(|v| Some(*v)).collect::<Vec<_>>()
    );

    assert_eq!(file.min_max::<i64>(0, 0), Some((0, u32::MAX as i64)));
}

/// Build a one-column REQUIRED unsigned-integer file with a single PLAIN uncompressed page.
#[cfg(feature = "snappy")]
fn single_required_int_file(
    pt: PhysicalType,
    bit_width: u8,
    converted: i32,
    raw: Vec<u8>,
    n: usize,
) -> (Vec<u8>, usize, parqour::ParquetFile) {
    let (page, uncomp_sz, comp_sz) = wrap_data_page_v1(raw.len(), &raw, n, Encoding::Plain);
    let (min, max) = if bit_width == 32 {
        (0u32.to_le_bytes().to_vec(), u32::MAX.to_le_bytes().to_vec())
    } else {
        (0u64.to_le_bytes().to_vec(), u64::MAX.to_le_bytes().to_vec())
    };
    let chunk = SingleColChunk {
        chunk_bytes: page,
        num_values: n as i64,
        uncompressed_size: uncomp_sz as i64,
        compressed_size: comp_sz as i64,
        dict_page_offset: None,
        data_page_offset_rel: 0,
        encodings: vec![Encoding::Plain],
        stats_min: Some(min),
        stats_max: Some(max),
        stats_null_count: Some(0),
    };
    let bytes = assemble_single_column_parquet(
        "v",
        pt,
        Repetition::Required,
        Some((bit_width, false)),
        Some(converted),
        CompressionCodec::Uncompressed,
        &[chunk],
    );
    let file = parqour::ParquetFile::from_slice(&bytes).unwrap();
    let leaf = file.leaf_index(&["v"]).unwrap();
    (bytes, leaf, file)
}

// ---------------------------------------------------------------------------
// 2. Interleaved nulls, all-null pages, and non-null pages across row groups
// ---------------------------------------------------------------------------

#[cfg(feature = "snappy")]
#[test]
fn nullable_columns_interleaved_all_null_and_non_null_across_row_groups() {
    use parqour::Bounds;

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
        Column::new("b", ColumnData::Bool(Values::Optional(bools.clone()))),
        Column::new("i32", ColumnData::Int32(Values::Optional(i32s.clone()))),
        Column::new("i64", ColumnData::Int64(Values::Optional(i64s.clone()))),
        Column::new("f32", ColumnData::Float(Values::Optional(f32s.clone()))),
        Column::new("f64", ColumnData::Double(Values::Optional(f64s.clone()))),
        Column::new("s", ColumnData::Utf8(Values::Optional(strs.clone()))),
        Column::new("bin", ColumnData::Binary(Values::Optional(bins.clone()))),
    ];

    let bytes = write_parquet(&cols, &writer_options(CompressionCodec::Snappy, 4))
        .expect("write nullable multi-rg parquet");

    let file = ParquetFile::from_slice(&bytes).expect("open nullable multi-rg parquet");
    assert_eq!(file.num_row_groups(), 3);
    assert_eq!(file.num_rows(), 12);

    let names = ["b", "i32", "i64", "f32", "f64", "s", "bin"];
    let leaves: Vec<usize> = names
        .iter()
        .map(|n| file.leaf_index(&[n]).unwrap())
        .collect();

    let expected_null_counts = [2u64, 4, 0];
    let expected_def_levels = [
        vec![1u16, 0, 1, 0],
        vec![0u16, 0, 0, 0],
        vec![1u16, 1, 1, 1],
    ];

    for rg in 0..3 {
        let lo = rg * 4;
        let hi = lo + 4;
        let mut decoded =
            decode_leaves(&bytes, rg, &leaves).expect("decode all 7 nullable columns");
        assert_eq!(decoded.num_rows(), 4);

        // Verify exact null_count stats per column in this row group.
        for col_idx in 0..7 {
            let stats = file.metadata().row_groups()[rg]
                .column(col_idx)
                .unwrap()
                .statistics()
                .unwrap();
            assert_eq!(
                stats.null_count(),
                Some(expected_null_counts[rg]),
                "RG {rg} col {col_idx} null_count mismatch"
            );
            if rg == 1 {
                assert_eq!(
                    stats.bounds(),
                    Bounds::Missing,
                    "all-null RG {rg} col {col_idx} must have no min/max stats"
                );
            }
        }

        let mut decode = |i: usize| {
            let dc = decoded.take(leaves[i]).unwrap();
            assert_eq!(dc.levels().max_def_level(), 1);
            assert_eq!(dc.levels().max_rep_level(), 0);
            assert_eq!(
                dc.levels().def_levels(),
                Some(expected_def_levels[rg].as_slice())
            );
            dc
        };

        assert_eq!(
            decode(0).read::<Vec<Option<bool>>>().unwrap(),
            bools[lo..hi]
        );
        let expected_i32_as_i64: Vec<Option<i64>> =
            i32s[lo..hi].iter().map(|v| v.map(i64::from)).collect();
        assert_eq!(
            decode(1).read::<Vec<Option<i64>>>().unwrap(),
            expected_i32_as_i64
        );
        assert_eq!(decode(2).read::<Vec<Option<i64>>>().unwrap(), i64s[lo..hi]);
        let expected_f32_as_f64: Vec<Option<f64>> =
            f32s[lo..hi].iter().map(|v| v.map(f64::from)).collect();
        assert_eq!(
            decode(3).read::<Vec<Option<f64>>>().unwrap(),
            expected_f32_as_f64
        );
        assert_eq!(decode(4).read::<Vec<Option<f64>>>().unwrap(), f64s[lo..hi]);
        assert_eq!(
            decode(5).read::<Vec<Option<String>>>().unwrap(),
            strs[lo..hi]
        );
        assert_eq!(
            decode(6).read::<Vec<Option<Vec<u8>>>>().unwrap(),
            bins[lo..hi]
        );
    }
}

#[cfg(feature = "zstd")]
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
        let mut raw = encode_v1_def_levels(&present);
        for v in page_vals.iter().flatten() {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let comp = common::codecs::compress(&raw, CompressionCodec::Zstd);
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

    let dec = decode_path(&bytes, 0, &["multi_page_i64"]).expect("decode multi-page chunk");
    assert_eq!(
        dec.levels().def_levels(),
        Some(&[1u16, 0, 1, 0, 0, 1, 1][..])
    );
    assert_eq!(
        dec.read::<Vec<Option<i64>>>().unwrap(),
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
    #[cfg_attr(
        not(any(
            feature = "snappy",
            feature = "gzip",
            feature = "zstd",
            feature = "brotli"
        )),
        allow(unused_mut)
    )]
    let mut codecs = vec![CompressionCodec::Uncompressed];
    #[cfg(feature = "snappy")]
    codecs.push(CompressionCodec::Snappy);
    #[cfg(feature = "gzip")]
    codecs.push(CompressionCodec::Gzip);
    #[cfg(feature = "zstd")]
    codecs.push(CompressionCodec::Zstd);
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
        Column::new("id", ColumnData::Int64(Values::Optional(i64_vals.clone()))),
        Column::new(
            "collection",
            ColumnData::Utf8(Values::Optional(str_vals.clone())),
        ),
        Column::new(
            "coord",
            ColumnData::Double(Values::Optional(f64_vals.clone())),
        ),
    ];

    for codec in codecs {
        let bytes = write_parquet(&cols, &writer_options(codec, 2))
            .unwrap_or_else(|e| panic!("write_parquet failed for codec {codec}: {e}"));

        let file = ParquetFile::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("ParquetFile::from_slice failed for codec {codec}: {e}"));
        assert_eq!(file.num_row_groups(), 3);
        let id = file.leaf_index(&["id"]).unwrap();
        let collection = file.leaf_index(&["collection"]).unwrap();
        let coord = file.leaf_index(&["coord"]).unwrap();

        let mut got_id = Vec::new();
        let mut got_col = Vec::new();
        let mut got_coord = Vec::new();
        for rg in 0..3 {
            let mut decoded = decode_leaves(&bytes, rg, &[id, collection, coord])
                .unwrap_or_else(|e| panic!("decode failed for codec {codec}: {e}"));
            got_id.extend(decoded.read::<Vec<Option<i64>>>(id).unwrap());
            got_col.extend(decoded.read::<Vec<Option<String>>>(collection).unwrap());
            got_coord.extend(decoded.read::<Vec<Option<f64>>>(coord).unwrap());
        }

        assert_eq!(got_id, i64_vals, "id mismatch for codec {codec}");
        assert_eq!(got_col, str_vals, "collection mismatch for codec {codec}");
        assert_eq!(got_coord, f64_vals, "coord mismatch for codec {codec}");
    }
}

#[cfg(feature = "zstd")]
#[test]
fn rle_dictionary_encoding_with_nulls_and_wide_int64() {
    use common::codecs::compress;
    use common::pages::wrap_dict_page;

    // Dictionary entries: [9_007_199_254_740_993, i64::MAX, i64::MIN]
    let dict_vals = [9_007_199_254_740_993_i64, i64::MAX, i64::MIN];
    let mut dict_raw = Vec::new();
    for v in dict_vals {
        dict_raw.extend_from_slice(&v.to_le_bytes());
    }
    let dict_comp = compress(&dict_raw, CompressionCodec::Zstd);
    let dict_page = wrap_dict_page(dict_raw.len(), &dict_comp, dict_vals.len(), Encoding::Plain);

    // 6 rows: [Some(dict[0]), None, Some(dict[2]), Some(dict[0]), None, Some(dict[1])]
    let present = [true, false, true, true, false, true];

    // RLE-encoded dictionary indices for the 4 non-null entries: [0, 2, 0, 1]
    // bit_width = 2 (covers 0..=3), bit-packed run of 1 group (8 values, 2 bytes):
    // header = (1 << 1) | 1 = 3; packed 2-bit values: 0 | (2 << 2) | (0 << 4) | (1 << 6) = 0x48
    let mut data_raw = encode_v1_def_levels(&present);
    data_raw.push(2u8); // index bit_width
    data_raw.push(0x03u8); // bit-packed run of 1*8 values
    data_raw.push(0x48u8); // indices 0, 2, 0, 1
    data_raw.push(0x00u8); // trailing padding for the 8-value group

    let data_comp = compress(&data_raw, CompressionCodec::Zstd);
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

    let dec = decode_path(&bytes, 0, &["dict_i64"]).expect("decode RLE_DICTIONARY column");
    assert_eq!(dec.levels().def_levels(), Some(&[1u16, 0, 1, 1, 0, 1][..]));
    assert_eq!(
        dec.read::<Vec<Option<i64>>>().unwrap(),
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
    let vals = decode_path(&delta_file, 0, &["delta_i64"])
        .unwrap()
        .read::<Vec<Option<i64>>>()
        .unwrap();
    assert_eq!(
        vals,
        vec![Some(base), Some(base + 3), Some(base + 6), Some(base + 9)]
    );

    // (b) RLE-encoded BOOLEAN column: [true, true, false, false, false]
    let bool_raw = encode_v1_def_levels(&[true, true, false, false, false]);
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
    let bvals = decode_path(&bool_file, 0, &["flags"])
        .unwrap()
        .read::<Vec<Option<bool>>>()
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
    #[cfg(feature = "snappy")]
    {
        use common::pages::{encode_rle_bits, wrap_data_page_v2};

        let v2_present = [false, true, false, true];
        let v2_defs = encode_rle_bits(&v2_present);
        let mut v2_vals_raw = Vec::new();
        v2_vals_raw.extend_from_slice(&(9_007_199_254_740_993_i64).to_le_bytes());
        v2_vals_raw.extend_from_slice(&i64::MIN.to_le_bytes());
        let v2_vals_comp = common::codecs::compress(&v2_vals_raw, CompressionCodec::Snappy);
        let v2_page = wrap_data_page_v2(
            4,
            2,
            4,
            Encoding::Plain,
            &v2_defs,
            &v2_vals_comp,
            v2_vals_raw.len(),
            true,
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
        let dec = decode_path(&v2_file, 0, &["v2_i64"]).unwrap();
        assert_eq!(dec.levels().def_levels(), Some(&[0u16, 1, 0, 1][..]));
        assert_eq!(
            dec.read::<Vec<Option<i64>>>().unwrap(),
            vec![None, Some(9_007_199_254_740_993), None, Some(i64::MIN)]
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Schema & validity bitmap / typed-column conversion checks
// ---------------------------------------------------------------------------

#[cfg(feature = "snappy")]
#[test]
fn typed_column_conversions_enforce_type_and_utf8_validity() {
    use parqour::{ErrorKind, ParquetError, Stage, TypedValues};

    let cols = [
        Column::new("i64_col", ColumnData::Int64(Values::Required(vec![7, 8]))),
        Column::new(
            "f64_col",
            ColumnData::Double(Values::Required(vec![1.5, 2.5])),
        ),
        Column::new(
            "raw_bin",
            ColumnData::Binary(Values::Optional(vec![Some(vec![0xff, 0xfe]), None])),
        ),
    ];
    let bytes = write_parquet(&cols, &WriterOptions::default()).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let raw_bin = file.leaf_index(&["raw_bin"]).unwrap();
    let f64_leaf = file.leaf_index(&["f64_col"]).unwrap();
    let i64_leaf = file.leaf_index(&["i64_col"]).unwrap();

    // Leaf indices resolve to the right schema paths; plans are sorted into schema order
    // regardless of caller order.
    let leaves = file.metadata().leaves();
    assert_eq!(leaves[raw_bin].path(), ["raw_bin"]);
    assert_eq!(leaves[f64_leaf].path(), ["f64_col"]);
    assert_eq!(leaves[i64_leaf].path(), ["i64_col"]);
    let plan = file.plan(0, &[raw_bin, f64_leaf, i64_leaf]).unwrap();
    assert_eq!(
        plan.leaves().collect::<Vec<_>>(),
        vec![i64_leaf, f64_leaf, raw_bin]
    );

    let mut decoded = decode_leaves(&bytes, 0, &[raw_bin, f64_leaf, i64_leaf]).unwrap();
    assert!(decoded.column(i64_leaf).is_some());
    assert!(decoded.column(leaves.len()).is_none());

    let raw_col = decoded.take(raw_bin).unwrap();
    assert!(matches!(raw_col.values(), TypedValues::ByteArray(v) if v.len() == 1));
    // Invalid UTF-8 bytes must fail `read strings` while succeeding via `read bytes`.
    let err = raw_col.clone().read::<Vec<Option<String>>>().unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Corrupt);
    assert_eq!(err.stage(), Some(Stage::Encoding));
    assert_eq!(
        raw_col.read::<Vec<Option<Vec<u8>>>>().unwrap(),
        vec![Some(vec![0xff, 0xfe]), None]
    );

    // Cross-type mismatches must return `ErrorKind::InvalidInput`.
    let f64_col = decoded.take(f64_leaf).unwrap();
    assert_eq!(
        f64_col
            .clone()
            .read::<Vec<Option<i64>>>()
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        f64_col.read::<Vec<Option<bool>>>().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let i64_col = decoded.take(i64_leaf).unwrap();
    assert_eq!(
        i64_col
            .clone()
            .read::<Vec<Option<f64>>>()
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        i64_col.read::<Vec<Option<String>>>().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Unknown column path must return `ParquetError::UnknownColumn`.
    assert!(matches!(
        file.leaf_index(&["does_not_exist"]),
        Err(ParquetError::UnknownColumn { path }) if path == vec!["does_not_exist"]
    ));
}
