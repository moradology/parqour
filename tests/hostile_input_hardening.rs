//! Regression tests for hostile-input hardening (issue #2, findings 2 and 3).

#[path = "../src/test_support/mod.rs"]
mod common;

use common::block_on;
use common::fixture::{FixtureChunk, FixtureSchema, ParquetFixtureBuilder};
use common::pages::{encode_uleb128, wrap_data_page_v1, wrap_footer};
use parqour::limits::MAX_ROW_GROUPS;
use parqour::{
    CompressionCodec, DecodedColumn, Encoding, ErrorKind, Levels, ParquetError, ParquetFile,
    PhysicalType, ReadError, Repetition, Stage, TypedValues,
};

const REPEATED: &[u8] = include_bytes!("fixtures/repeated_projection.parquet");
const LIST: &[&str] = &["values", "list", "element"];

fn map_column(
    rep: Vec<u16>,
    def: Vec<u16>,
    values: &[&str],
) -> Result<DecodedColumn, ParquetError> {
    DecodedColumn::new(
        TypedValues::ByteArray(parqour::ByteArrayBuffer::from_slices(values).unwrap()),
        Levels::Repeated {
            repeated_def_level: None,
            max_def: 2,
            max_rep: 1,
            def,
            rep,
        },
    )
}

// --- Finding 2: repeated-row cardinality -------------------------------------------------

#[test]
fn row_grouping_accepts_exact_row_count() {
    let col = map_column(vec![0, 1, 0, 0], vec![2, 2, 0, 2], &["a", "b", "c"]).unwrap();
    let rows = col.into_row_grouped_strings_at(3, 2).unwrap();
    assert_eq!(
        rows,
        vec![
            vec![Some("a".to_string()), Some("b".to_string())],
            vec![],
            vec![Some("c".to_string())],
        ]
    );
}

#[test]
fn row_grouping_rejects_excessive_num_rows_without_allocating() {
    let col = map_column(vec![0, 1], vec![2, 2], &["a", "b"]).unwrap();
    // Previously `Vec::with_capacity(usize::MAX)` -> capacity-overflow panic.
    let err = col.clone().into_row_grouped_strings_at(usize::MAX, 2);
    assert_eq!(err.unwrap_err().kind(), ErrorKind::InvalidInput);
    // Previously padded silently with empty rows.
    let err = col.into_row_grouped_strings(2);
    assert_eq!(err.unwrap_err().kind(), ErrorKind::InvalidInput);
}

#[test]
fn row_grouping_rejects_undersized_num_rows() {
    let col = map_column(vec![0, 0, 0], vec![2, 2, 2], &["a", "b", "c"]).unwrap();
    assert_eq!(
        col.into_row_grouped_strings_at(2, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn row_grouping_rejects_inconsistent_levels() {
    // First entry continues a row that never started.
    let col = map_column(vec![1, 0], vec![2, 2], &["a", "b"]).unwrap();
    assert!(col.into_row_grouped_strings_at(1, 2).is_err());
    // Rep/def level vectors that disagree in length cannot even be constructed.
    let err = map_column(vec![0], vec![2, 2], &["a", "b"]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

/// RLE/bit-packed hybrid encoding of `levels` as one RLE run per level (bit width <= 8).
fn rle_runs(levels: &[u16]) -> Vec<u8> {
    let mut out = Vec::new();
    for &level in levels {
        encode_uleb128(1 << 1, &mut out);
        out.push(level as u8);
    }
    out
}

/// A single-row-group file with an `optional group values (LIST) { repeated group list {
/// optional int32 element } }` column whose row group claims `num_rows` rows. The column holds
/// four rows `[12, 13]`, null, `[]`, `[19]` in five level slots.
fn repeated_file_with_rows(num_rows: i64) -> Vec<u8> {
    let rep = rle_runs(&[0, 1, 0, 0, 0]);
    let def = rle_runs(&[3, 3, 0, 1, 3]);
    let mut payload = Vec::new();
    for levels in [&rep, &def] {
        payload.extend_from_slice(&(levels.len() as u32).to_le_bytes());
        payload.extend_from_slice(levels);
    }
    for v in [12i32, 13, 19] {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let (page, uncomp, comp) = wrap_data_page_v1(payload.len(), &payload, 5, Encoding::Plain);

    let mut b = ParquetFixtureBuilder::new();
    b.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 1),
        FixtureSchema::group("values", Repetition::Optional, 1),
        FixtureSchema::group("list", Repetition::Repeated, 1),
        FixtureSchema::leaf("element", PhysicalType::Int32, Repetition::Optional),
    ]);
    let start = b.len();
    let offset = b.write_page_bytes(&page);
    b.push_row_group(
        start,
        num_rows,
        comp as i64,
        vec![FixtureChunk {
            pt: PhysicalType::Int32,
            path: LIST.iter().map(|s| s.to_string()).collect(),
            codec: CompressionCodec::Uncompressed,
            encoding: Encoding::Plain,
            offset,
            uncomp,
            comp,
            num_values: 5,
            min_value: None,
            max_value: None,
            null_count: None,
        }],
    );
    b.finish().0
}

#[test]
fn repeated_leaf_must_match_row_group_rows() {
    let ok = repeated_file_with_rows(4);
    let col = common::decode_path(&ok, 0, LIST).unwrap();
    assert_eq!(col.levels().rep_levels(), Some(&[0, 1, 0, 0, 0][..]));
    assert_eq!(col.values(), &TypedValues::Int32(vec![12, 13, 19]));

    for rows in [3, 5] {
        let err = common::decode_path(&repeated_file_with_rows(rows), 0, LIST).unwrap_err();
        assert!(err.to_string().contains("repeated column"), "{rows}: {err}");
        assert_eq!(err.kind(), ErrorKind::Corrupt, "{rows}: {err}");
    }
}

#[test]
fn repeated_leaf_rejects_num_values_below_num_rows_at_plan_time() {
    // 5 level entries cannot encode 6 rows; reject before any bytes are read.
    let bytes = repeated_file_with_rows(6);
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let leaf = file.leaf_index(LIST).unwrap();
    let err = file.plan(0, &[leaf]).unwrap_err();
    assert_eq!(err.stage(), Some(Stage::Plan), "{err}");
}

// --- Finding 3: fetch-callback response length -------------------------------------------

fn open_with_response(
    adjust: impl FnOnce(Vec<u8>) -> Vec<u8>,
) -> Result<ParquetFile, ReadError<ParquetError>> {
    let tail = &REPEATED[REPEATED.len() - 8..];
    block_on(ParquetFile::open_with(
        tail,
        REPEATED.len() as u64,
        |ranges| {
            let range = parqour::ByteRange::try_from(ranges[0].clone()).unwrap();
            let exact = range.slice(REPEATED).unwrap().to_vec();
            std::future::ready(Ok::<_, ParquetError>(vec![adjust(exact)]))
        },
    ))
}

#[test]
fn open_with_requires_exact_response_length() {
    assert_eq!(open_with_response(|v| v).unwrap().num_rows(), 4);
    let short = |mut v: Vec<u8>| {
        v.pop();
        v
    };
    // A backend that ignored the range and returned the whole file.
    let whole = |_| REPEATED.to_vec();
    // Exact bytes followed by trailing junk.
    let junk = |mut v: Vec<u8>| {
        v.extend_from_slice(&[0; 16]);
        v
    };
    for err in [
        open_with_response(short).unwrap_err(),
        open_with_response(whole).unwrap_err(),
        open_with_response(junk).unwrap_err(),
    ] {
        let ReadError::Parquet(err) = err else {
            panic!("length mismatch is a Parquet error, not a fetch error");
        };
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
        assert!(err.to_string().contains("expected exactly"), "{err}");
    }
}

// --- Row-group count amplification ---------------------------------------------------------

fn file_with_empty_row_groups(count: usize) -> Vec<u8> {
    let mut b = vec![0x49, 0xFC]; // field 4 (row_groups): list; long-form header, struct elems
    encode_uleb128(count as u64, &mut b);
    b.resize(b.len() + count, 0); // each empty row group is a lone STOP byte
    b.push(0); // end of FileMetaData
    wrap_footer(&b)
}

#[test]
fn footer_rejects_row_group_count_above_limit() {
    let err = ParquetFile::from_slice(&file_with_empty_row_groups(MAX_ROW_GROUPS + 1)).unwrap_err();
    assert!(err.to_string().contains("row group count"), "{err}");
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
}

#[test]
fn footer_accepts_row_group_count_at_limit() {
    let file = ParquetFile::from_slice(&file_with_empty_row_groups(MAX_ROW_GROUPS)).unwrap();
    assert_eq!(file.num_row_groups(), MAX_ROW_GROUPS);
}

/// Write a footer with independently controlled schema, column counts and row totals.
fn cardinality_file(
    root_children: i32,
    leaf_count: usize,
    file_rows: i64,
    groups: &[(usize, i64)],
    external: bool,
) -> Vec<u8> {
    use common::thrift::{CompactType, CompactWriter};
    let mut w = CompactWriter::new();
    let mut file = 0;
    w.write_i32_field(&mut file, 1, 1);
    w.write_field_hdr(&mut file, 2, CompactType::List);
    w.write_list_header(CompactType::Struct, leaf_count + 1);
    let mut root = 0;
    w.write_str_field(&mut root, 4, "schema");
    w.write_i32_field(&mut root, 5, root_children);
    w.write_stop();
    for i in 0..leaf_count {
        let mut leaf = 0;
        w.write_i32_field(&mut leaf, 1, PhysicalType::Int32.into());
        w.write_i32_field(&mut leaf, 3, Repetition::Required as i32);
        w.write_str_field(&mut leaf, 4, &format!("leaf{i}"));
        w.write_stop();
    }
    w.write_i64_field(&mut file, 3, file_rows);
    w.write_field_hdr(&mut file, 4, CompactType::List);
    w.write_list_header(CompactType::Struct, groups.len());
    for &(columns, rows) in groups {
        let mut rg = 0;
        w.write_field_hdr(&mut rg, 1, CompactType::List);
        w.write_list_header(CompactType::Struct, columns);
        for _ in 0..columns {
            if external {
                w.write_str_field(&mut 0, 1, "part-0.parquet");
            }
            w.write_stop();
        }
        w.write_i64_field(&mut rg, 2, 0);
        w.write_i64_field(&mut rg, 3, rows);
        w.write_stop();
    }
    w.write_str_field(&mut file, 42, "unknown extension");
    w.write_stop();
    wrap_footer(&w.buf)
}

fn ranged_open(bytes: &[u8]) -> Result<ParquetFile, ParquetError> {
    match ParquetFile::open(&bytes[bytes.len() - 8..], bytes.len() as u64)? {
        parqour::Open::NeedFooter(req) => req.finish(req.range().slice(bytes).unwrap()),
        parqour::Open::Ready(file) => Ok(file),
    }
}

#[test]
fn footer_rejects_disconnected_schema_and_inconsistent_row_groups() {
    for (bytes, message) in [
        (cardinality_file(0, 1, 0, &[], false), "schema tree"),
        (cardinality_file(1, 2, 0, &[], false), "schema tree"),
        (cardinality_file(1, 1, 0, &[(0, 0)], false), "column chunks"),
        (cardinality_file(1, 1, 0, &[(2, 0)], false), "column chunks"),
        (
            cardinality_file(0, 0, 4, &[(0, 1), (0, 2)], false),
            "row group sum",
        ),
        (
            cardinality_file(0, 0, 0, &[(0, i64::MAX), (0, 1)], false),
            "overflows i64",
        ),
    ] {
        let err = ParquetFile::from_slice(&bytes).unwrap_err();
        assert_eq!(err.stage(), Some(Stage::Footer));
        assert!(err.to_string().contains(message), "{err}");
        assert_eq!(ranged_open(&bytes).unwrap_err(), err);
    }
}

#[test]
fn footer_accepts_empty_row_groups_and_skips_extensions() {
    let bytes = cardinality_file(0, 0, 0, &[(0, 0), (0, 0)], false);
    for file in [
        ParquetFile::from_slice(&bytes).unwrap(),
        ranged_open(&bytes).unwrap(),
    ] {
        assert_eq!((file.num_rows(), file.num_row_groups()), (0, 2));
        assert_eq!(file.plan(1, &[]).unwrap().ranges().len(), 0);
    }
}

#[test]
fn external_summary_chunks_report_the_same_unsupported_layout_on_open() {
    let bytes = cardinality_file(1, 1, 0, &[(1, 0)], true);
    let err = ParquetFile::from_slice(&bytes).unwrap_err();
    assert!(matches!(err, ParquetError::Unsupported(_)));
    assert!(
        err.to_string().contains("external file 'part-0.parquet'"),
        "{err}"
    );
    assert_eq!(
        ParquetFile::open(&bytes, bytes.len() as u64).unwrap_err(),
        err
    );
    assert_eq!(ranged_open(&bytes).unwrap_err(), err);
}

#[test]
fn encrypted_magic_at_either_end_reports_unsupported() {
    for pos in [0, REPEATED.len() - 4] {
        let mut bytes = REPEATED.to_vec();
        bytes[pos..pos + 4].copy_from_slice(b"PARE");
        let err = ParquetFile::from_slice(&bytes).unwrap_err();
        assert!(matches!(err, ParquetError::Unsupported(_)));
        assert!(err.to_string().contains("encrypted"), "{err}");
        assert_eq!(
            ParquetFile::open(&bytes, bytes.len() as u64).unwrap_err(),
            err
        );
        if pos != 0 {
            assert_eq!(ranged_open(&bytes).unwrap_err(), err);
        }
    }
}

/// Parquet format spec oracle (locks down #95):
/// Footer bytes sit strictly between the leading 4-byte `PAR1` magic and the trailing
/// 8-byte `[footer_len: u32][PAR1]` trailer, so `footer_len <= file_len - 12`.
/// Any `footer_len` in `(file_len - 12)..=(file_len - 8)` overlaps the leading `PAR1`
/// magic and must fail consistently across `from_slice`, `open`, and `ranged_open`.
#[test]
fn footer_overlap_with_leading_par1_magic_oracle() {
    let valid_bytes = cardinality_file(0, 0, 0, &[], false);
    assert!(ParquetFile::from_slice(&valid_bytes).is_ok());
    assert!(ranged_open(&valid_bytes).is_ok());

    let file_len = valid_bytes.len();
    let max_valid_footer_len = (file_len - 12) as u32;
    for overlap in 1u32..=4 {
        let mut mutated = valid_bytes.clone();
        let bad_len = max_valid_footer_len + overlap;
        mutated[file_len - 8..file_len - 4].copy_from_slice(&bad_len.to_le_bytes());

        let err_slice = ParquetFile::from_slice(&mutated).unwrap_err();
        assert_eq!(
            err_slice.stage(),
            Some(Stage::Footer),
            "overlap={overlap}: expected Stage::Footer, got {err_slice:?}"
        );
        assert_eq!(err_slice.kind(), ErrorKind::Corrupt);

        let err_open = ParquetFile::open(&mutated, mutated.len() as u64).unwrap_err();
        assert_eq!(err_open.stage(), Some(Stage::Footer));
        assert_eq!(err_open.kind(), ErrorKind::Corrupt);

        let err_ranged = ranged_open(&mutated).unwrap_err();
        assert_eq!(err_ranged.stage(), Some(Stage::Footer));
        assert_eq!(err_ranged.kind(), ErrorKind::Corrupt);
    }
}

/// Parquet format spec oracle (locks down #103):
/// A `DICTIONARY_PAGE` is only valid as the first page of a column chunk. Whether a
/// `DICTIONARY_PAGE` is the first dictionary appearing after a `PLAIN` data page, or a
/// second dictionary appearing after a `DICTIONARY_PAGE -> DATA_PAGE` sequence, decoding
/// the column chunk must fail with `Stage::Encoding` (`ErrorKind::Corrupt`).
#[test]
fn late_dictionary_page_after_data_page_oracle() {
    use common::pages::wrap_dict_page;

    let dict_payload = 42i32.to_le_bytes();
    let dict_page = wrap_dict_page(dict_payload.len(), &dict_payload, 1, Encoding::Plain);
    let dict_uncomp = dict_page.len();
    let dict_comp = dict_page.len();

    // One-row RLE_DICTIONARY data page: bit_width=0 (all indices 0).
    let dict_data_payload = [0u8];
    let (dict_data_page, dict_data_uncomp, dict_data_comp) = wrap_data_page_v1(
        dict_data_payload.len(),
        &dict_data_payload,
        1,
        Encoding::RleDictionary,
    );

    // One-row PLAIN data page: [42i32] (no preceding dictionary page).
    let plain_payload = 42i32.to_le_bytes();
    let (plain_data_page, plain_uncomp, plain_comp) =
        wrap_data_page_v1(plain_payload.len(), &plain_payload, 1, Encoding::Plain);

    let build_chunk = |pages: &[(&[u8], usize, usize)], encoding: Encoding| -> Vec<u8> {
        let mut b = ParquetFixtureBuilder::new();
        b.set_schema(vec![
            FixtureSchema::group("schema", Repetition::Required, 1),
            FixtureSchema::leaf("x", PhysicalType::Int32, Repetition::Required),
        ]);
        let start = b.len();
        let mut first_off = 0i64;
        let mut total_uncomp = 0usize;
        let mut total_comp = 0usize;
        for (i, &(page, uncomp, comp)) in pages.iter().enumerate() {
            let off = b.write_page_bytes(page);
            if i == 0 {
                first_off = off;
            }
            total_uncomp += uncomp;
            total_comp += comp;
        }
        b.push_row_group(
            start,
            1,
            total_comp as i64,
            vec![FixtureChunk {
                pt: PhysicalType::Int32,
                path: vec!["x".to_string()],
                codec: CompressionCodec::Uncompressed,
                encoding,
                offset: first_off,
                uncomp: total_uncomp,
                comp: total_comp,
                num_values: 1,
                min_value: None,
                max_value: None,
                null_count: None,
            }],
        );
        b.finish().0
    };

    // Baseline 1: dictionary page followed by RLE_DICTIONARY data page decodes cleanly to [42].
    let valid_dict = build_chunk(
        &[
            (&dict_page, dict_uncomp, dict_comp),
            (&dict_data_page, dict_data_uncomp, dict_data_comp),
        ],
        Encoding::RleDictionary,
    );
    let col = common::decode_path(&valid_dict, 0, &["x"]).unwrap();
    assert_eq!(col.values(), &TypedValues::Int32(vec![42]));

    // Baseline 2: PLAIN data page alone decodes cleanly to [42].
    let valid_plain = build_chunk(
        &[(&plain_data_page, plain_uncomp, plain_comp)],
        Encoding::Plain,
    );
    let col = common::decode_path(&valid_plain, 0, &["x"]).unwrap();
    assert_eq!(col.values(), &TypedValues::Int32(vec![42]));

    // Hostile 1 (isolates ordering without duplicates): PLAIN data page followed by FIRST dictionary page.
    let late_first_dict = build_chunk(
        &[
            (&plain_data_page, plain_uncomp, plain_comp),
            (&dict_page, dict_uncomp, dict_comp),
        ],
        Encoding::Plain,
    );
    let err = common::decode_path(&late_first_dict, 0, &["x"])
        .expect_err("first dictionary page after PLAIN data page must be rejected");
    assert_eq!(err.kind(), ErrorKind::Corrupt);
    assert_eq!(err.stage(), Some(Stage::Encoding));
    assert!(
        err.to_string().contains("dictionary"),
        "expected dictionary rejection message, got: {err}"
    );

    // Hostile 2: trailing second dictionary page after dict + data page must also be rejected.
    let late_second_dict = build_chunk(
        &[
            (&dict_page, dict_uncomp, dict_comp),
            (&dict_data_page, dict_data_uncomp, dict_data_comp),
            (&dict_page, dict_uncomp, dict_comp),
        ],
        Encoding::RleDictionary,
    );
    let err = common::decode_path(&late_second_dict, 0, &["x"])
        .expect_err("trailing dictionary page after data page must be rejected");
    assert_eq!(err.kind(), ErrorKind::Corrupt);
    assert_eq!(err.stage(), Some(Stage::Encoding));
    assert!(
        err.to_string().contains("dictionary"),
        "expected dictionary rejection message, got: {err}"
    );
}
