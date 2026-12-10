use super::*;
use crate::compact::{CompactType, CompactWriter};

fn stats(old: (Option<&[u8]>, Option<&[u8]>), new: (Option<&[u8]>, Option<&[u8]>)) -> ColumnStats {
    let mut w = CompactWriter::new();
    let mut l = 0i16;
    for (fid, v) in [(1, old.1), (2, old.0), (5, new.1), (6, new.0)] {
        if let Some(v) = v {
            w.write_field_hdr(&mut l, fid, CompactType::Binary);
            w.write_binary(v);
        }
    }
    w.write_stop();
    read_statistics(&mut CompactReader::new(&w.buf)).unwrap()
}

#[test]
fn absent_bounds_are_not_flagged_legacy() {
    let s = stats((None, None), (None, None));
    assert_eq!(
        (s.min_value, s.max_value, s.is_legacy_min_max),
        (None, None, false)
    );
}

#[test]
fn v2_pair_wins_and_is_not_legacy() {
    let s = stats((Some(b"a"), Some(b"z")), (Some(b"b"), Some(b"y")));
    assert_eq!(s.min_value.as_deref(), Some(&b"b"[..]));
    assert_eq!(s.max_value.as_deref(), Some(&b"y"[..]));
    assert!(!s.is_legacy_min_max);
}

#[test]
fn legacy_pair_is_flagged_legacy() {
    let s = stats((Some(b"a"), Some(b"z")), (None, None));
    assert_eq!(s.min_value.as_deref(), Some(&b"a"[..]));
    assert_eq!(s.max_value.as_deref(), Some(&b"z"[..]));
    assert!(s.is_legacy_min_max);
}

#[test]
fn never_mixes_v2_and_legacy_bounds() {
    // v2 min only + legacy max only: the legacy max must not leak into the result.
    let s = stats((None, Some(b"z")), (Some(b"b"), None));
    assert_eq!(s.min_value.as_deref(), Some(&b"b"[..]));
    assert_eq!(s.max_value, None);
    assert!(!s.is_legacy_min_max);
    // And the reverse.
    let s = stats((Some(b"a"), None), (None, Some(b"y")));
    assert_eq!(s.min_value, None);
    assert_eq!(s.max_value.as_deref(), Some(&b"y"[..]));
    assert!(!s.is_legacy_min_max);
}
