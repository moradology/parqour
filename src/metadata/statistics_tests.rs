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
fn absent_bounds_are_missing() {
    let s = stats((None, None), (None, None));
    assert_eq!(s.bounds(), Bounds::Missing);
}

#[test]
fn v2_pair_wins_and_is_exact() {
    let s = stats((Some(b"a"), Some(b"z")), (Some(b"b"), Some(b"y")));
    assert_eq!(
        s.bounds(),
        Bounds::Exact {
            min: b"b",
            max: b"y"
        }
    );
}

#[test]
fn legacy_pair_is_labelled_legacy() {
    let s = stats((Some(b"a"), Some(b"z")), (None, None));
    assert_eq!(
        s.bounds(),
        Bounds::Legacy {
            min: b"a",
            max: b"z"
        }
    );
}

#[test]
fn never_mixes_v2_and_legacy_bounds() {
    // v2 min only + legacy max only: the legacy max must not leak into the result, and a
    // half-present v2 pair carries no usable bounds.
    let s = stats((None, Some(b"z")), (Some(b"b"), None));
    assert_eq!(s.bounds(), Bounds::Missing);
    // And the reverse.
    let s = stats((Some(b"a"), None), (None, Some(b"y")));
    assert_eq!(s.bounds(), Bounds::Missing);
    // A half-present v2 pair does not fall back to a complete legacy pair either.
    let s = stats((Some(b"a"), Some(b"z")), (Some(b"b"), None));
    assert_eq!(s.bounds(), Bounds::Missing);
}

#[test]
fn negative_counts_are_unrecorded() {
    let mut w = CompactWriter::new();
    let mut l = 0i16;
    w.write_i64_field(&mut l, 3, -1);
    w.write_i64_field(&mut l, 9, -5);
    w.write_stop();
    let s = read_statistics(&mut CompactReader::new(&w.buf)).unwrap();
    assert_eq!((s.null_count(), s.nan_count()), (None, None));
}
