use std::time::{Duration, Instant};

use super::*;
use crate::compact::{CompactType, CompactWriter};

/// Build a minimal Parquet file whose schema is a chain of `chain_len` group elements
/// (including the root) each with `num_children = 1`, terminated by one INT64 leaf.
fn build_nested_schema_parquet(chain_len: usize) -> Vec<u8> {
    let total_elems = chain_len + 1;
    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2); // version
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, total_elems);
    for _ in 0..chain_len {
        let mut sl = 0i16;
        fmd.write_i32_field(&mut sl, 5, 1); // num_children = 1 (3 bytes per element)
        fmd.write_stop();
    }
    // Terminal leaf
    let mut sl = 0i16;
    fmd.write_i32_field(&mut sl, 1, i32::from(PhysicalType::Int64));
    fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
    fmd.write_str_field(&mut sl, 4, "leaf");
    fmd.write_stop();

    fmd.write_i64_field(&mut fl, 3, 0); // num_rows
    fmd.write_stop();

    let meta_bytes = fmd.buf;
    let mut file = Vec::with_capacity(12 + meta_bytes.len());
    file.extend_from_slice(PARQUET_MAGIC);
    file.extend_from_slice(&meta_bytes);
    file.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    file.extend_from_slice(PARQUET_MAGIC);
    file
}

#[test]
fn rejects_deeply_nested_20000_schema_chain_on_2mib_stack() {
    // A 20,000-element chain (~60 KB footer) must fail cleanly with a format error
    // without overflowing a 2 MiB worker thread stack.
    let file = build_nested_schema_parquet(20_000);
    assert!(file.len() < 128 * 1024);

    let handle = std::thread::Builder::new()
        .name("parquet-2mib-stack".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let start = Instant::now();
            let err = parse_footer_from_tail(&file, file.len() as u64).unwrap_err();
            assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
            assert!(
                err.to_string().contains("depth"),
                "expected depth error, got {err}"
            );
            assert!(start.elapsed() < Duration::from_millis(200));
        })
        .unwrap();
    handle.join().unwrap();
}

#[test]
fn accepts_schema_at_max_depth_and_rejects_one_deeper() {
    // chain_len = MAX_SCHEMA_DEPTH means root (level 0) + (MAX_SCHEMA_DEPTH - 1) groups + leaf at depth MAX_SCHEMA_DEPTH.
    let ok_file = build_nested_schema_parquet(MAX_SCHEMA_DEPTH);
    let FooterParse::Complete(meta) =
        parse_footer_from_tail(&ok_file, ok_file.len() as u64).unwrap()
    else {
        panic!("expected complete footer");
    };
    assert_eq!(meta.leaves.len(), 1);
    assert_eq!(meta.leaves[0].path.len(), MAX_SCHEMA_DEPTH);

    // One level deeper (MAX_SCHEMA_DEPTH + 1) must be rejected.
    let deep_file = build_nested_schema_parquet(MAX_SCHEMA_DEPTH + 1);
    let err = parse_footer_from_tail(&deep_file, deep_file.len() as u64).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
    assert!(err.to_string().contains("depth"));
}

#[test]
fn rejects_schema_with_excess_or_negative_num_children() {
    // Root declares 5 children when only 1 child element exists.
    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2);
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 2);
    let mut sl = 0i16;
    fmd.write_str_field(&mut sl, 4, "schema");
    fmd.write_i32_field(&mut sl, 5, 5);
    fmd.write_stop();
    let mut sl = 0i16;
    fmd.write_i32_field(&mut sl, 1, i32::from(PhysicalType::Int64));
    fmd.write_str_field(&mut sl, 4, "x");
    fmd.write_stop();
    fmd.write_stop();

    let err = parse_file_metadata(&fmd.buf).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));
    assert!(err.to_string().contains("children"));

    // Negative num_children must also fail.
    let mut fmd_neg = CompactWriter::new();
    let mut fl = 0i16;
    fmd_neg.write_i32_field(&mut fl, 1, 2);
    fmd_neg.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd_neg.write_list_header(CompactType::Struct, 1);
    let mut sl = 0i16;
    fmd_neg.write_str_field(&mut sl, 4, "schema");
    fmd_neg.write_i32_field(&mut sl, 5, -1);
    fmd_neg.write_stop();
    fmd_neg.write_stop();

    let err = parse_file_metadata(&fmd_neg.buf).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));
}

#[test]
fn rejects_footer_overlapping_leading_par1_magic() {
    // 20-byte file: 4-byte leading PAR1 (0..4) + at most 8 bytes metadata (4..12) + 8-byte trailer (12..20).
    let make_tail = |meta_len: u32| -> [u8; 8] {
        let mut tail = [0u8; 8];
        tail[..4].copy_from_slice(&meta_len.to_le_bytes());
        tail[4..8].copy_from_slice(PARQUET_MAGIC);
        tail
    };

    // Exact maximum metadata length (8 bytes -> range 4..12) requests ByteRange(4..12).
    match parse_footer_from_tail(&make_tail(8), 20).unwrap() {
        FooterParse::NeedBytes(range) => {
            assert_eq!(range.start(), 4);
            assert_eq!(range.end(), 12);
        }
        FooterParse::Complete(_) => panic!("expected NeedBytes for 8-byte tail"),
    }

    // Any metadata length > file_len - 12 (e.g. 9..=12 on a 20-byte file) overlaps leading PAR1.
    for meta_len in [9u32, 12u32, 13u32] {
        let err = parse_footer_from_tail(&make_tail(meta_len), 20).unwrap_err();
        assert!(
            matches!(err, ParquetError::Corrupt { .. }),
            "expected Corrupt for meta_len={meta_len} on 20-byte file, got {err:?}"
        );
    }

    // Same rejection when the full 20-byte buffer is passed directly.
    let mut full = Vec::with_capacity(20);
    full.extend_from_slice(PARQUET_MAGIC);
    full.extend_from_slice(&[0u8; 8]);
    full.extend_from_slice(&make_tail(12));
    let err = parse_footer_from_tail(&full, full.len() as u64).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));
}

#[test]
fn rejects_duplicate_list_fields_and_cumulative_row_group_limit_bypass() {
    // Helper: write a minimal 1-leaf schema into FileMetaData.
    let write_min_schema = |w: &mut CompactWriter, last: &mut i16| {
        w.write_field_hdr(last, 2, CompactType::List);
        w.write_list_header(CompactType::Struct, 2);
        let mut sl = 0i16;
        w.write_str_field(&mut sl, 4, "schema");
        w.write_i32_field(&mut sl, 5, 1);
        w.write_stop();
        let mut sl = 0i16;
        w.write_i32_field(&mut sl, 1, i32::from(PhysicalType::Int64));
        w.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
        w.write_str_field(&mut sl, 4, "x");
        w.write_stop();
    };

    // 1. Repeated field 4 (row_groups) whose cumulative count exceeds MAX_ROW_GROUPS
    //    (1 valid empty RowGroup followed by a second field 4 declaring MAX_ROW_GROUPS)
    //    must fail immediately with LimitExceeded without allocating.
    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2);
    write_min_schema(&mut fmd, &mut fl);
    fmd.write_i64_field(&mut fl, 3, 0);
    fmd.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 1);
    fmd.write_stop(); // 1 empty RowGroup
    fmd.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd.write_list_header(CompactType::Struct, MAX_ROW_GROUPS);
    // Provide MAX_ROW_GROUPS 1-byte empty RowGroups (1 MiB) so read_list_header() passes
    // its remaining-bytes check and exercises the cumulative MAX_ROW_GROUPS guard.
    fmd.buf.resize(fmd.buf.len() + MAX_ROW_GROUPS, 0);
    fmd.write_stop();
    let err = parse_file_metadata(&fmd.buf).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
    assert!(err.to_string().contains("row group count"), "{err}");

    // 2. Repeated field 4 (row_groups) within MAX_ROW_GROUPS is rejected as corrupt.
    let mut fmd_dup_rg = CompactWriter::new();
    let mut fl = 0i16;
    fmd_dup_rg.write_i32_field(&mut fl, 1, 2);
    write_min_schema(&mut fmd_dup_rg, &mut fl);
    fmd_dup_rg.write_i64_field(&mut fl, 3, 0);
    for _ in 0..2 {
        fmd_dup_rg.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd_dup_rg.write_list_header(CompactType::Struct, 0);
    }
    fmd_dup_rg.write_stop();
    let err = parse_file_metadata(&fmd_dup_rg.buf).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }), "{err:?}");
    assert!(err.to_string().contains("duplicate row_groups"), "{err}");

    // 3. Repeated field 2 (schema), field 5 (key_value_metadata), and field 7 (column_orders).
    let mut fmd_dup_schema = CompactWriter::new();
    let mut fl = 0i16;
    fmd_dup_schema.write_i32_field(&mut fl, 1, 2);
    write_min_schema(&mut fmd_dup_schema, &mut fl);
    write_min_schema(&mut fmd_dup_schema, &mut fl);
    fmd_dup_schema.write_stop();
    let err = parse_file_metadata(&fmd_dup_schema.buf).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }), "{err:?}");
    assert!(err.to_string().contains("duplicate schema"), "{err}");

    let mut fmd_dup_kv = CompactWriter::new();
    let mut fl = 0i16;
    fmd_dup_kv.write_i32_field(&mut fl, 1, 2);
    write_min_schema(&mut fmd_dup_kv, &mut fl);
    for _ in 0..2 {
        fmd_dup_kv.write_field_hdr(&mut fl, 5, CompactType::List);
        fmd_dup_kv.write_list_header(CompactType::Struct, 0);
    }
    fmd_dup_kv.write_stop();
    let err = parse_file_metadata(&fmd_dup_kv.buf).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }), "{err:?}");
    assert!(
        err.to_string().contains("duplicate key_value_metadata"),
        "{err}"
    );

    let mut fmd_dup_co = CompactWriter::new();
    let mut fl = 0i16;
    fmd_dup_co.write_i32_field(&mut fl, 1, 2);
    write_min_schema(&mut fmd_dup_co, &mut fl);
    for _ in 0..2 {
        fmd_dup_co.write_field_hdr(&mut fl, 7, CompactType::List);
        fmd_dup_co.write_list_header(CompactType::Struct, 0);
    }
    fmd_dup_co.write_stop();
    let err = parse_file_metadata(&fmd_dup_co.buf).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }), "{err:?}");
    assert!(err.to_string().contains("duplicate column_orders"), "{err}");

    // 4. Repeated field 1 (columns) inside a RowGroup.
    let mut fmd_dup_cols = CompactWriter::new();
    let mut fl = 0i16;
    fmd_dup_cols.write_i32_field(&mut fl, 1, 2);
    write_min_schema(&mut fmd_dup_cols, &mut fl);
    fmd_dup_cols.write_i64_field(&mut fl, 3, 0);
    fmd_dup_cols.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd_dup_cols.write_list_header(CompactType::Struct, 1);
    let mut rgl = 0i16;
    for _ in 0..2 {
        fmd_dup_cols.write_field_hdr(&mut rgl, 1, CompactType::List);
        fmd_dup_cols.write_list_header(CompactType::Struct, 0);
    }
    fmd_dup_cols.write_stop(); // end RowGroup
    fmd_dup_cols.write_stop(); // end FileMetaData
    let err = parse_file_metadata(&fmd_dup_cols.buf).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }), "{err:?}");
    assert!(err.to_string().contains("duplicate columns"), "{err}");

    // 5. Repeated encodings, path_in_schema, and geospatial_types inside ColumnMetaData.
    let wrap_col_meta = |write_meta: &dyn Fn(&mut CompactWriter)| {
        let mut fmd = CompactWriter::new();
        let mut fl = 0i16;
        fmd.write_i32_field(&mut fl, 1, 2);
        write_min_schema(&mut fmd, &mut fl);
        fmd.write_i64_field(&mut fl, 3, 0);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut rgl = 0i16;
        fmd.write_field_hdr(&mut rgl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut ccl = 0i16;
        fmd.write_field_hdr(&mut ccl, 3, CompactType::Struct);
        write_meta(&mut fmd);
        fmd.write_stop(); // end ColumnMetaData
        fmd.write_stop(); // end ColumnChunk
        fmd.write_stop(); // end RowGroup
        fmd.write_stop(); // end FileMetaData
        fmd.buf
    };

    let dup_enc = wrap_col_meta(&|w| {
        let mut l = 0i16;
        for _ in 0..2 {
            w.write_field_hdr(&mut l, 2, CompactType::List);
            w.write_list_header(CompactType::I32, 0);
        }
    });
    let err = parse_file_metadata(&dup_enc).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }), "{err:?}");
    assert!(err.to_string().contains("duplicate encodings"), "{err}");

    let dup_path = wrap_col_meta(&|w| {
        let mut l = 0i16;
        for _ in 0..2 {
            w.write_field_hdr(&mut l, 3, CompactType::List);
            w.write_list_header(CompactType::Binary, 1);
            w.buf.extend_from_slice(&[1, b'x']);
        }
    });
    let err = parse_file_metadata(&dup_path).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }), "{err:?}");
    assert!(
        err.to_string().contains("duplicate path_in_schema"),
        "{err}"
    );

    let dup_geo = wrap_col_meta(&|w| {
        let mut l = 0i16;
        w.write_field_hdr(&mut l, 17, CompactType::Struct);
        let mut gl = 0i16;
        for _ in 0..2 {
            w.write_field_hdr(&mut gl, 2, CompactType::List);
            w.write_list_header(CompactType::I32, 0);
        }
        w.write_stop(); // end GeospatialStatistics
    });
    let err = parse_file_metadata(&dup_geo).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }), "{err:?}");
    assert!(
        err.to_string().contains("duplicate geospatial_types"),
        "{err}"
    );
}
