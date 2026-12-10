//! Regression tests for aggregate schema-path amplification (issue #2, finding 1).

use super::*;
use crate::compact::{CompactType, CompactWriter};

/// Footer body whose root has one group child named `"a" * name_len` holding `leaves`
/// INT32 leaves. Each leaf path is `[shared, "cN"]`, so materialized path bytes grow
/// as `name_len * leaves` while the serialized footer grows as `name_len + leaves`.
fn shared_ancestor_footer(name_len: usize, leaves: usize) -> Vec<u8> {
    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2);
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, leaves + 2);
    let mut sl = 0i16;
    fmd.write_str_field(&mut sl, 4, "schema");
    fmd.write_i32_field(&mut sl, 5, 1);
    fmd.write_stop();
    let mut sl = 0i16;
    fmd.write_str_field(&mut sl, 4, &"a".repeat(name_len));
    fmd.write_i32_field(&mut sl, 5, leaves as i32);
    fmd.write_stop();
    for i in 0..leaves {
        let mut sl = 0i16;
        fmd.write_i32_field(&mut sl, 1, i32::from(PhysicalType::Int32));
        fmd.write_str_field(&mut sl, 4, &format!("c{i}"));
        fmd.write_stop();
    }
    fmd.write_i64_field(&mut fl, 3, 0);
    fmd.write_stop();
    fmd.buf
}

#[test]
fn long_shared_name_with_few_leaves_parses() {
    let footer = shared_ancestor_footer(64 * 1024, 8);
    let meta = parse_file_metadata(&footer).unwrap();
    assert_eq!(meta.leaves.len(), 8);
    assert_eq!(meta.leaves[7].path[0].len(), 64 * 1024);
    assert_eq!(meta.leaves[7].path[1], "c7");
}

#[test]
fn many_leaves_with_short_shared_name_parse() {
    let footer = shared_ancestor_footer(8, 100_000);
    let meta = parse_file_metadata(&footer).unwrap();
    assert_eq!(meta.leaves.len(), 100_000);
}

#[test]
fn long_shared_name_times_many_leaves_hits_path_budget() {
    // 64 KiB * 1024 leaves = 64 MiB of copied ancestor names from a ~70 KiB footer.
    let name_len = 64 * 1024;
    let leaves = 1024;
    let footer = shared_ancestor_footer(name_len, leaves);
    assert!(footer.len() < 128 * 1024);
    assert!(name_len * leaves > MAX_SCHEMA_PATH_BYTES);
    let err = parse_file_metadata(&footer).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
    assert!(err.to_string().contains("aggregate limit"), "{err}");
}

#[test]
fn path_budget_boundary_tracks_product_not_either_factor() {
    // Same leaf count, shorter name: under budget.
    let ok = shared_ancestor_footer(4 * 1024, 1024);
    assert_eq!(parse_file_metadata(&ok).unwrap().leaves.len(), 1024);
    // Same name length, fewer leaves: under budget.
    let ok = shared_ancestor_footer(64 * 1024, 64);
    assert_eq!(parse_file_metadata(&ok).unwrap().leaves.len(), 64);
}

#[test]
fn direct_metadata_entry_point_enforces_footer_limit() {
    assert!(matches!(
        parse_file_metadata(&[]),
        Err(ParquetError::Corrupt { .. })
    ));
    check_footer_len(MAX_FOOTER_METADATA_BYTES).unwrap();
    let oversized = vec![0u8; MAX_FOOTER_METADATA_BYTES + 1];
    let err = parse_file_metadata(&oversized).unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
    assert!(err.to_string().contains("footer length"), "{err}");
}

#[test]
fn schema_path_budget_is_inclusive() {
    let mut schema = parse_file_metadata(&shared_ancestor_footer(1, 2))
        .unwrap()
        .schema;
    let shared_len = MAX_SCHEMA_PATH_BYTES / 2 - 2 * size_of::<String>() - "c0".len();
    schema[1].name = "a".repeat(shared_len);
    assert_eq!(build_leaves(&schema).unwrap().len(), 2);
    schema[3].name.push('x');
    assert_eq!(
        build_leaves(&schema).unwrap_err().kind(),
        crate::ErrorKind::LimitExceeded
    );
}
