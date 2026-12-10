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
    // Issue #1181: 20,000-element chain (~60 KB footer) must fail cleanly with Format error
    // without overflowing a 2 MiB Tokio-sized worker thread stack.
    let file = build_nested_schema_parquet(20_000);
    assert!(file.len() < 128 * 1024);

    let handle = std::thread::Builder::new()
        .name("parquet-2mib-stack".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let start = Instant::now();
            let err = parse_footer_from_tail(&file, file.len() as u64).unwrap_err();
            assert!(
                matches!(err, ParquetError::Corrupt { .. }),
                "expected Format error, got {err:?}"
            );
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
    assert!(matches!(err, ParquetError::Corrupt { .. }));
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
