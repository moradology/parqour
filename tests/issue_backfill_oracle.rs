//! Backfilled `#[ignore]` oracle tests proving open issues #87, #89, and #97–#101 in `parqour`.
//! (Issues #88 and #90 are already closed/fixed on `origin/main`.)
//!
//! Each test asserts the **correct** post-fix behavior and MUST FAIL on current code when run
//! with `cargo test --all-features --test issue_backfill_oracle -- --ignored`.

#[path = "../src/test_support/mod.rs"]
mod common;

use common::fixture::{FixtureChunk, FixtureSchema, ParquetFixtureBuilder};
use common::pages::{
    encode_rle_bits, encode_uleb128, encode_v1_def_levels, encode_zigzag_i64, wrap_data_page_v1,
    wrap_data_page_v2,
};
use common::thrift::{CompactType, CompactWriter};
use parqour::{CompressionCodec, Encoding, PhysicalType, Repetition, Stage};

#[allow(clippy::too_many_arguments)]
fn single_col_file(
    pt: PhysicalType,
    rep: Repetition,
    codec: CompressionCodec,
    encoding: Encoding,
    page: &[u8],
    uncomp: usize,
    num_values: usize,
    num_rows: i64,
) -> Vec<u8> {
    let mut b = ParquetFixtureBuilder::new();
    b.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 1),
        FixtureSchema::leaf("x", pt, rep),
    ]);
    let start = b.len();
    let offset = b.write_page_bytes(page);
    let comp = page.len();
    b.push_row_group(
        start,
        num_rows,
        comp as i64,
        vec![FixtureChunk {
            pt,
            path: vec!["x".into()],
            codec,
            encoding,
            offset,
            uncomp,
            comp,
            num_values,
            min_value: None,
            max_value: None,
            null_count: None,
        }],
    );
    b.finish().0
}

#[test]
fn issue_87_missing_required_data_page_encoding_field_rejected() {
    // Hand-build a DataPage v1 header omitting required field 2 (`encoding`).
    let payload = 42i32.to_le_bytes();
    let mut hdr = CompactWriter::new();
    let mut last = 0i16;
    hdr.write_i32_field(&mut last, 1, 0); // DATA_PAGE
    hdr.write_i32_field(&mut last, 2, payload.len() as i32);
    hdr.write_i32_field(&mut last, 3, payload.len() as i32);
    hdr.write_field_hdr(&mut last, 5, CompactType::Struct);
    let mut dh = 0i16;
    hdr.write_i32_field(&mut dh, 1, 1); // num_values = 1
    // Field 2 (encoding) intentionally omitted!
    hdr.write_i32_field(&mut dh, 3, i32::from(Encoding::Rle)); // def_encoding
    hdr.write_i32_field(&mut dh, 4, i32::from(Encoding::Rle)); // rep_encoding
    hdr.write_stop();
    hdr.write_stop();
    let mut page = hdr.buf;
    page.extend_from_slice(&payload);

    let file = single_col_file(
        PhysicalType::Int32,
        Repetition::Required,
        CompressionCodec::Uncompressed,
        Encoding::Plain,
        &page,
        payload.len(),
        1,
        1,
    );
    common::decode_path(&file, 0, &["x"])
        .expect_err("DataPageHeader omitting required field 2 (encoding) must be rejected");
}

#[test]
fn issue_89_delta_binary_packed_rejects_trailing_garbage_bytes() {
    // Valid DELTA_BINARY_PACKED encoding of 1 value [42], followed by 2 trailing garbage bytes.
    let mut payload = Vec::new();
    encode_uleb128(128, &mut payload); // block_size
    encode_uleb128(4, &mut payload); // miniblocks_per_block
    encode_uleb128(1, &mut payload); // total_value_count
    encode_zigzag_i64(42, &mut payload); // first_value
    payload.extend_from_slice(&[0xDE, 0xAD]); // trailing garbage

    let (page, uncomp, _) =
        wrap_data_page_v1(payload.len(), &payload, 1, Encoding::DeltaBinaryPacked);
    let file = single_col_file(
        PhysicalType::Int32,
        Repetition::Required,
        CompressionCodec::Uncompressed,
        Encoding::DeltaBinaryPacked,
        &page,
        uncomp,
        1,
        1,
    );
    common::decode_path(&file, 0, &["x"])
        .expect_err("DELTA_BINARY_PACKED page with trailing bytes must be rejected");
}

#[cfg(feature = "geoparquet")]
#[test]
fn issue_97_unresolved_crs_multi_row_y_pruning_and_float_roundtrip() {
    use common::writer::{Column, WriterOptions, encode_wkb_point, write_parquet};
    use parqour::ParquetFile;
    use parqour::geoparquet::GeoParquetSpatialIndex;
    use serde_json::json;

    // Part 1: Two disjoint-X points under `"crs": null` (CrsSemantics::Unresolved) must still
    // allow Y-only pruning when query Y is completely disjoint from row-group Y=[0, 0].
    let cols = [
        Column::binary(
            "geometry",
            vec![encode_wkb_point(0.0, 0.0), encode_wkb_point(1.0, 0.0)],
        ),
        Column::bbox("bbox", [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]]),
    ];
    let geo = json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Point"],
                "crs": null,
                "covering": {
                    "bbox": {
                        "xmin": ["bbox", "xmin"],
                        "ymin": ["bbox", "ymin"],
                        "xmax": ["bbox", "xmax"],
                        "ymax": ["bbox", "ymax"]
                    }
                }
            }
        }
    });
    let bytes = write_parquet(
        &cols,
        &WriterOptions::default().with_key_value("geo", geo.to_string()),
    )
    .unwrap();
    let meta = ParquetFile::from_slice(&bytes).unwrap().into_metadata();
    let idx = GeoParquetSpatialIndex::from_meta(&meta).unwrap();
    assert!(
        idx.can_prune_row_group(0, [0.0, 10.0, 1.0, 20.0]),
        "multi-row Unresolved CRS row group with Y=[0,0] must prune disjoint Y=[10,20] query"
    );

    // Part 2: serde_json must preserve exact f64 roundtrip on file bbox xmin.
    let exact_xmin = 12.345678901234587_f64;
    let geo_exact = json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Point"],
                "bbox": [exact_xmin, 0.0, 20.0, 10.0]
            }
        }
    });
    let bytes2 = write_parquet(
        &[Column::binary(
            "geometry",
            vec![encode_wkb_point(15.0, 5.0)],
        )],
        &WriterOptions::default().with_key_value("geo", geo_exact.to_string()),
    )
    .unwrap();
    let meta2 = ParquetFile::from_slice(&bytes2).unwrap().into_metadata();
    let idx2 = GeoParquetSpatialIndex::from_meta(&meta2).unwrap();
    assert_eq!(
        idx2.primary_meta().unwrap().bbox().unwrap()[0].to_bits(),
        exact_xmin.to_bits(),
        "GeoParquet JSON bbox xmin must round-trip bit-identically (float_roundtrip)"
    );
}

#[cfg(feature = "lz4")]
#[test]
fn issue_98_hadoop_lz4_accepts_terminal_zero_length_frame() {
    let raw: Vec<u8> = [1i32, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let compressed_block = lz4_flex::block::compress(&raw);

    // Valid Hadoop LZ4 frame: [uncomp_len: u32 BE][comp_len: u32 BE][comp_bytes] + terminal [0; 4].
    let mut framed = Vec::new();
    framed.extend_from_slice(&(raw.len() as u32).to_be_bytes());
    framed.extend_from_slice(&(compressed_block.len() as u32).to_be_bytes());
    framed.extend_from_slice(&compressed_block);
    framed.extend_from_slice(&0u32.to_be_bytes()); // terminal zero-length frame

    let (page, uncomp, _) = wrap_data_page_v1(raw.len(), &framed, 4, Encoding::Plain);
    let file = single_col_file(
        PhysicalType::Int32,
        Repetition::Required,
        CompressionCodec::Lz4,
        Encoding::Plain,
        &page,
        uncomp,
        4,
        4,
    );
    let col = common::decode_path(&file, 0, &["x"])
        .expect("Hadoop LZ4 stream with terminal 4-byte zero-length frame must decode");
    assert!(matches!(
        col.values(),
        parqour::TypedValues::Int32(v) if v.as_slice() == [1, 2, 3, 4]
    ));
}

#[test]
fn issue_99_all_null_page_validation_and_rle_value_bit_width() {
    // Part 1: All-null INT32 page claiming unsupported Encoding::Rle with junk payload must fail.
    let mut payload = encode_v1_def_levels(&[false, false]);
    payload.extend_from_slice(&[0xFF, 0xFF]);
    let (page, uncomp, _) = wrap_data_page_v1(payload.len(), &payload, 2, Encoding::Rle);
    let file = single_col_file(
        PhysicalType::Int32,
        Repetition::Optional,
        CompressionCodec::Uncompressed,
        Encoding::Rle,
        &page,
        uncomp,
        2,
        2,
    );
    common::decode_path(&file, 0, &["x"])
        .expect_err("all-null INT32 page with unsupported Encoding::Rle must be rejected");

    // Part 2: Required BOOLEAN RLE page with bit_width=1 and repeat value 2 (header=0x02, val=0x02).
    let mut bool_payload = Vec::new();
    bool_payload.extend_from_slice(&2u32.to_le_bytes()); // RLE payload length = 2
    bool_payload.extend_from_slice(&[0x02, 0x02]); // repeat run count=1, value=2 (> 1-bit max 1)
    let (bool_page, bool_uncomp, _) =
        wrap_data_page_v1(bool_payload.len(), &bool_payload, 1, Encoding::Rle);
    let bool_file = single_col_file(
        PhysicalType::Boolean,
        Repetition::Required,
        CompressionCodec::Uncompressed,
        Encoding::Rle,
        &bool_page,
        bool_uncomp,
        1,
        1,
    );
    common::decode_path(&bool_file, 0, &["x"])
        .expect_err("RLE repeated value 2 exceeding declared bit_width=1 must be rejected");
}

#[test]
fn issue_144_v2_delta_int32_signed_and_unsigned_first_values() {
    for (first, expected) in [
        (i64::from(i32::MIN), i32::MIN),
        (1 << 31, i32::MIN),
        (3_000_000_000, -1_294_967_296),
        (i64::from(u32::MAX), -1),
    ] {
        let mut raw = vec![0x80, 1, 4, 3];
        encode_zigzag_i64(first, &mut raw);
        encode_zigzag_i64(1, &mut raw);
        raw.extend_from_slice(&[0; 4]); // Two +1 deltas, including UINT32_MAX -> 0.
        let encoding = Encoding::DeltaBinaryPacked;
        let page = wrap_data_page_v2(3, 0, 3, encoding, &[], &raw, raw.len(), false);
        let file = single_col_file(
            PhysicalType::Int32,
            Repetition::Required,
            CompressionCodec::Uncompressed,
            encoding,
            &page,
            page.len(),
            3,
            3,
        );
        let col = common::decode_path(&file, 0, &["x"]).unwrap();
        assert_eq!(
            col.read::<Vec<Option<i32>>>().unwrap(),
            [Some(expected), Some(expected + 1), Some(expected + 2)],
            "first = {first}"
        );
    }
}

#[test]
fn issue_100_delta_binary_packed_int32_overflow_and_error_stage() {
    // Part 1: INT32 DELTA_BINARY_PACKED with out-of-range i64 first_value (u32::MAX + 1).
    let mut payload = Vec::new();
    encode_uleb128(128, &mut payload); // block_size
    encode_uleb128(4, &mut payload); // miniblocks_per_block
    encode_uleb128(1, &mut payload); // total_value_count
    encode_zigzag_i64(i64::from(u32::MAX) + 1, &mut payload);

    let (page, uncomp, _) =
        wrap_data_page_v1(payload.len(), &payload, 1, Encoding::DeltaBinaryPacked);
    let file = single_col_file(
        PhysicalType::Int32,
        Repetition::Required,
        CompressionCodec::Uncompressed,
        Encoding::DeltaBinaryPacked,
        &page,
        uncomp,
        1,
        1,
    );
    common::decode_path(&file, 0, &["x"])
        .expect_err("INT32 DELTA_BINARY_PACKED with first_value > u32::MAX must be rejected");

    // Part 2: Truncated DELTA_BINARY_PACKED header must report Stage::Encoding, not Stage::Footer.
    let trunc = [0x80u8];
    let (tpage, tuncomp, _) =
        wrap_data_page_v1(trunc.len(), &trunc, 1, Encoding::DeltaBinaryPacked);
    let tfile = single_col_file(
        PhysicalType::Int32,
        Repetition::Required,
        CompressionCodec::Uncompressed,
        Encoding::DeltaBinaryPacked,
        &tpage,
        tuncomp,
        1,
        1,
    );
    let err = common::decode_path(&tfile, 0, &["x"]).expect_err("truncated DELTA must fail");
    assert_eq!(
        err.stage(),
        Some(Stage::Encoding),
        "truncated DELTA_BINARY_PACKED error must have Stage::Encoding, got {:?}",
        err.stage()
    );
}

#[test]
fn issue_101_data_page_v2_rows_may_span_pages_but_not_absent_ancestors() {
    // Helper to build a DataPageV2 with both rep_levels and def_levels (uncompressed).
    let make_v2_page = |rep: &[bool], def: &[bool], vals: &[i32], num_rows: i32| -> Vec<u8> {
        let rep_bytes = encode_rle_bits(rep);
        let def_bytes = encode_rle_bits(def);
        let val_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let total_len = rep_bytes.len() + def_bytes.len() + val_bytes.len();

        let mut hdr = CompactWriter::new();
        let mut last = 0i16;
        hdr.write_i32_field(&mut last, 1, 3); // DATA_PAGE_V2
        hdr.write_i32_field(&mut last, 2, total_len as i32);
        hdr.write_i32_field(&mut last, 3, total_len as i32);
        hdr.write_field_hdr(&mut last, 8, CompactType::Struct);
        let mut v2 = 0i16;
        hdr.write_i32_field(&mut v2, 1, rep.len() as i32); // num_values
        hdr.write_i32_field(&mut v2, 2, 0); // num_nulls
        hdr.write_i32_field(&mut v2, 3, num_rows); // num_rows
        hdr.write_i32_field(&mut v2, 4, i32::from(Encoding::Plain));
        hdr.write_i32_field(&mut v2, 5, def_bytes.len() as i32);
        hdr.write_i32_field(&mut v2, 6, rep_bytes.len() as i32);
        hdr.write_bool_field(&mut v2, 7, false); // is_compressed = false
        hdr.write_stop();
        hdr.write_stop();
        let mut out = hdr.buf;
        out.extend_from_slice(&rep_bytes);
        out.extend_from_slice(&def_bytes);
        out.extend_from_slice(&val_bytes);
        out
    };

    let file = |pages: &[u8]| {
        single_col_file(
            PhysicalType::Int32,
            Repetition::Repeated,
            CompressionCodec::Uncompressed,
            Encoding::Plain,
            pages,
            pages.len(),
            4,
            2,
        )
    };

    // Page 1: rep=[0, 1] (1 row with 2 items). Page 2: rep=[1, 0] continues that row.
    // The format asks V2 writers to start pages at row boundaries, but pyarrow 6-11 split list
    // pages mid-row and PyArrow / arrow-rs read them (#125), so this decodes like the V1
    // equivalent: rows [[10, 20, 30], [40]].
    let mut pages = make_v2_page(&[false, true], &[true, true], &[10, 20], 1);
    pages.extend(make_v2_page(&[true, false], &[true, true], &[30, 40], 1));
    let col = common::decode_path(&file(&pages), 0, &["x"])
        .expect("DataPageV2 continuing the previous page's row decodes");
    assert_eq!(col.levels().rep_levels(), Some(&[0, 1, 1, 0][..]));
    let parqour::TypedValues::Int32(values) = col.values() else {
        panic!("expected INT32 values");
    };
    assert_eq!(values, &[10, 20, 30, 40]);

    // The (rep, def) structure is still checked across the page boundary: page 2 cannot
    // continue a row whose list was empty (def=0) at the end of page 1.
    let mut pages = make_v2_page(&[false, false], &[true, false], &[10], 2);
    pages.extend(make_v2_page(&[true, false], &[true, true], &[30, 40], 1));
    let err = common::decode_path(&file(&pages), 0, &["x"])
        .expect_err("continuing an absent repeated ancestor across pages must be rejected");
    assert!(
        err.to_string().contains("absent repeated ancestor"),
        "{err}"
    );

    // The column's first page still has no row to continue.
    let mut pages = make_v2_page(&[true, false], &[true, true], &[10, 20], 1);
    pages.extend(make_v2_page(&[false, true], &[true, true], &[30, 40], 1));
    let err = common::decode_path(&file(&pages), 0, &["x"])
        .expect_err("a column starting with rep=1 must be rejected");
    assert!(err.to_string().contains("does not start a row"), "{err}");
}
