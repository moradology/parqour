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
fn v2_pair_wins_but_omitted_flags_do_not_prove_exactness() {
    let s = stats((Some(b"a"), Some(b"z")), (Some(b"b"), Some(b"y")));
    assert_eq!(
        s.bounds(),
        Bounds::Enclosing {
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

fn leaf(
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    converted_type: Option<i32>,
) -> LeafColumn {
    LeafColumn {
        leaf_index: 0,
        path: vec!["value".into()],
        physical_type,
        type_length: None,
        max_def_level: 0,
        max_rep_level: 0,
        repeated_def_levels: Vec::new(),
        converted_type,
        decimal_params: None,
        logical_type,
    }
}

#[test]
fn modern_bounds_preserve_each_optional_exactness_flag() {
    for min in [None, Some(false), Some(true)] {
        for max in [None, Some(false), Some(true)] {
            let mut w = CompactWriter::new();
            let mut last = 0;
            w.write_binary_field(&mut last, 5, b"z");
            w.write_binary_field(&mut last, 6, b"a");
            for (id, flag) in [(7, max), (8, min)] {
                if let Some(flag) = flag {
                    w.write_field_hdr(
                        &mut last,
                        id,
                        if flag {
                            CompactType::BoolTrue
                        } else {
                            CompactType::BoolFalse
                        },
                    );
                }
            }
            w.write_stop();
            let s = read_statistics(&mut CompactReader::new(&w.buf)).unwrap();
            assert_eq!((s.is_min_value_exact(), s.is_max_value_exact()), (min, max));
            let strings = leaf(PhysicalType::ByteArray, Some(LogicalType::String), None);
            let typed = s.min_max_str(&strings, ColumnOrder::TypeDefinedOrder);
            if min != Some(true) || max != Some(true) {
                assert_eq!(
                    s.bounds(),
                    Bounds::Enclosing {
                        min: b"a",
                        max: b"z"
                    }
                );
                assert_eq!(typed, None);
            } else {
                assert_eq!(
                    s.bounds(),
                    Bounds::Exact {
                        min: b"a",
                        max: b"z"
                    }
                );
                assert_eq!(typed, Some(("a", "z")));
            }
        }
    }
}

#[test]
fn string_bounds_require_text_annotation_and_byte_array_storage() {
    use LogicalType::*;
    use PhysicalType::{ByteArray, FixedLenByteArray};
    let s = ColumnStats {
        bounds: StoredBounds::Modern(b"a".to_vec(), b"z".to_vec()),
        is_min_value_exact: Some(true),
        is_max_value_exact: Some(true),
        ..Default::default()
    };
    for (pt, logical, converted, text) in [
        (ByteArray, Some(String), None, true),
        (ByteArray, Some(Enum), None, true),
        (ByteArray, Some(Json), None, true),
        (ByteArray, None, Some(0), true),
        (ByteArray, None, Some(4), true),
        (ByteArray, None, Some(19), true),
        (ByteArray, None, None, false),
        (ByteArray, None, Some(5), false),
        (ByteArray, Some(Geometry { crs: None }), Some(0), false),
        (FixedLenByteArray, Some(String), None, false),
    ] {
        assert_eq!(
            s.min_max_str(&leaf(pt, logical, converted), ColumnOrder::TypeDefinedOrder),
            text.then_some(("a", "z"))
        );
    }
}

#[test]
fn missing_orders_are_undefined_regardless_of_annotation() {
    use PhysicalType::*;
    let mut meta = parse_file_metadata(&[0]).unwrap();
    for (pt, logical, converted) in [
        (Int32, None, None),
        (Double, None, None),
        (Int64, Some(LogicalType::Other), None),
        (
            Int32,
            Some(LogicalType::Decimal {
                scale: 2,
                precision: 6,
            }),
            Some(5),
        ),
        (Int32, None, Some(5)),
        (Int32, None, Some(21)),
        (Int64, None, Some(14)),
        (Int32, None, Some(99)),
        (Int32, Some(LogicalType::String), None),
        (ByteArray, Some(LogicalType::Geometry { crs: None }), None),
        (
            Int64,
            Some(LogicalType::Geography {
                crs: None,
                algorithm: None,
            }),
            None,
        ),
        (ByteArray, None, None),
        (Int96, None, None),
    ] {
        meta.leaves = vec![leaf(pt, logical, converted)];
        assert_eq!(
            meta.column_order(0),
            ColumnOrder::Undefined,
            "{:?}",
            meta.leaves
        );
    }
    assert_eq!(meta.column_order(1), ColumnOrder::Undefined);
}
