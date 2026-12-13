use super::*;
use crate::Stage;
use crate::compact::{CompactReader, CompactType, CompactWriter};

fn write_valid_column_metadata(omit_field: Option<i16>, extra_unknown: bool) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    if omit_field != Some(1) {
        w.write_i32_field(&mut last, 1, i32::from(PhysicalType::Int32));
    }
    if omit_field != Some(2) {
        w.write_field_hdr(&mut last, 2, CompactType::List);
        w.write_list_header(CompactType::I32, 1);
        w.write_i32(i32::from(Encoding::Plain));
    }
    if omit_field != Some(3) {
        w.write_field_hdr(&mut last, 3, CompactType::List);
        w.write_list_header(CompactType::Binary, 1);
        w.write_binary(b"x");
    }
    if omit_field != Some(4) {
        w.write_i32_field(&mut last, 4, i32::from(CompressionCodec::Uncompressed));
    }
    if omit_field != Some(5) {
        w.write_i64_field(&mut last, 5, 1);
    }
    if omit_field != Some(6) {
        w.write_i64_field(&mut last, 6, 4);
    }
    if omit_field != Some(7) {
        w.write_i64_field(&mut last, 7, 4);
    }
    if omit_field != Some(9) {
        w.write_i64_field(&mut last, 9, 4);
    }
    if extra_unknown {
        w.write_i32_field(&mut last, 99, 12345);
    }
    w.write_stop();
    w.buf
}

#[test]
fn column_metadata_rejects_missing_required_fields_and_skips_unknown_optional() {
    let valid = write_valid_column_metadata(None, true);
    let mut r = CompactReader::new(&valid);
    let cm =
        read_column_metadata(&mut r).expect("valid ColumnMetaData with unknown optional field");
    assert_eq!(cm.physical_type, PhysicalType::Int32);
    assert_eq!(cm.codec, CompressionCodec::Uncompressed);

    for required_field in [1, 2, 3, 4, 5, 6, 7, 9] {
        let bytes = write_valid_column_metadata(Some(required_field), false);
        let mut r = CompactReader::new(&bytes);
        let err = read_column_metadata(&mut r).expect_err(&format!(
            "ColumnMetaData missing field {required_field} must fail"
        ));
        assert_eq!(err.stage(), Some(Stage::Footer));
    }
}

fn write_data_page_v1_header(
    omit_outer: Option<i16>,
    omit_inner: Option<i16>,
    extra_unknown: bool,
) -> Vec<u8> {
    let mut w = CompactWriter::new();
    let mut last = 0i16;
    if omit_outer != Some(1) {
        w.write_i32_field(&mut last, 1, 0); // DATA_PAGE
    }
    if omit_outer != Some(2) {
        w.write_i32_field(&mut last, 2, 4);
    }
    if omit_outer != Some(3) {
        w.write_i32_field(&mut last, 3, 4);
    }
    w.write_field_hdr(&mut last, 5, CompactType::Struct);
    let mut dh = 0i16;
    if omit_inner != Some(1) {
        w.write_i32_field(&mut dh, 1, 1);
    }
    if omit_inner != Some(2) {
        w.write_i32_field(&mut dh, 2, i32::from(Encoding::Plain));
    }
    if omit_inner != Some(3) {
        w.write_i32_field(&mut dh, 3, i32::from(Encoding::Rle));
    }
    if omit_inner != Some(4) {
        w.write_i32_field(&mut dh, 4, i32::from(Encoding::Rle));
    }
    if extra_unknown {
        w.write_i32_field(&mut dh, 99, 7);
    }
    w.write_stop();
    if extra_unknown {
        w.write_i32_field(&mut last, 99, 7);
    }
    w.write_stop();
    w.buf
}

#[test]
fn page_header_v1_and_dict_reject_missing_required_fields() {
    let valid = write_data_page_v1_header(None, None, true);
    let (hdr, _) = read_page_header(&valid).expect("valid v1 header with unknown optional fields");
    assert_eq!(hdr.uncompressed_page_size, 4);
    assert_eq!(hdr.compressed_page_size, 4);

    for outer in [1, 2, 3] {
        let bytes = write_data_page_v1_header(Some(outer), None, false);
        let err = read_page_header(&bytes)
            .expect_err(&format!("PageHeader missing field {outer} must fail"));
        assert_eq!(err.stage(), Some(Stage::PageHeader));
    }
    for inner in [1, 2, 3, 4] {
        let bytes = write_data_page_v1_header(None, Some(inner), false);
        let err = read_page_header(&bytes)
            .expect_err(&format!("DataPageHeader missing field {inner} must fail"));
        assert_eq!(err.stage(), Some(Stage::PageHeader));
    }

    // DictionaryPageHeader missing field 1 or 2.
    for omit in [1i16, 2] {
        let mut w = CompactWriter::new();
        let mut last = 0i16;
        w.write_i32_field(&mut last, 1, 2); // DICTIONARY_PAGE
        w.write_i32_field(&mut last, 2, 4);
        w.write_i32_field(&mut last, 3, 4);
        w.write_field_hdr(&mut last, 7, CompactType::Struct);
        let mut dh = 0i16;
        if omit != 1 {
            w.write_i32_field(&mut dh, 1, 1);
        }
        if omit != 2 {
            w.write_i32_field(&mut dh, 2, i32::from(Encoding::Plain));
        }
        w.write_stop();
        w.write_stop();
        let err = read_page_header(&w.buf).expect_err(&format!(
            "DictionaryPageHeader missing field {omit} must fail"
        ));
        assert_eq!(err.stage(), Some(Stage::PageHeader));
    }
}

#[test]
fn page_header_v2_rejects_missing_required_fields_and_defaults_is_compressed() {
    let build_v2 = |omit_inner: Option<i16>| -> Vec<u8> {
        let mut w = CompactWriter::new();
        let mut last = 0i16;
        w.write_i32_field(&mut last, 1, 3); // DATA_PAGE_V2
        w.write_i32_field(&mut last, 2, 4);
        w.write_i32_field(&mut last, 3, 4);
        w.write_field_hdr(&mut last, 8, CompactType::Struct);
        let mut dh = 0i16;
        if omit_inner != Some(1) {
            w.write_i32_field(&mut dh, 1, 1);
        }
        if omit_inner != Some(2) {
            w.write_i32_field(&mut dh, 2, 0);
        }
        if omit_inner != Some(3) {
            w.write_i32_field(&mut dh, 3, 1);
        }
        if omit_inner != Some(4) {
            w.write_i32_field(&mut dh, 4, i32::from(Encoding::Plain));
        }
        if omit_inner != Some(5) {
            w.write_i32_field(&mut dh, 5, 0);
        }
        if omit_inner != Some(6) {
            w.write_i32_field(&mut dh, 6, 0);
        }
        // Field 7 (`is_compressed`) intentionally omitted: optional with default `true`.
        w.write_stop();
        w.write_stop();
        w.buf
    };

    let (hdr, _) = read_page_header(&build_v2(None)).expect("v2 without optional is_compressed");
    assert!(matches!(
        hdr.kind,
        PageHeaderKind::DataV2 {
            is_compressed: true,
            ..
        }
    ));

    for inner in [1, 2, 3, 4, 5, 6] {
        let err = read_page_header(&build_v2(Some(inner)))
            .expect_err(&format!("DataPageHeaderV2 missing field {inner} must fail"));
        assert_eq!(err.stage(), Some(Stage::PageHeader));
    }
}

#[test]
fn logical_type_validates_required_fields_ranges_and_union_semantics() {
    // Empty LogicalType union rejected.
    let mut empty = CompactWriter::new();
    empty.write_stop();
    read_logical_type(&mut CompactReader::new(&empty.buf))
        .expect_err("empty LogicalType union must be rejected");

    // Multi-member LogicalType union rejected.
    let mut multi = CompactWriter::new();
    let mut last = 0i16;
    multi.write_field_hdr(&mut last, 1, CompactType::Struct);
    multi.write_stop();
    multi.write_field_hdr(&mut last, 12, CompactType::Struct);
    multi.write_stop();
    multi.write_stop();
    read_logical_type(&mut CompactReader::new(&multi.buf))
        .expect_err("multi-member LogicalType union must be rejected");

    // Single unknown LogicalType member preserved as Other.
    let mut unknown = CompactWriter::new();
    let mut last = 0i16;
    unknown.write_field_hdr(&mut last, 99, CompactType::Struct);
    unknown.write_stop();
    unknown.write_stop();
    assert_eq!(
        read_logical_type(&mut CompactReader::new(&unknown.buf)).unwrap(),
        LogicalType::Other
    );

    // Decimal: missing scale, missing precision, invalid precision/scale.
    let build_decimal = |scale: Option<i32>, precision: Option<i32>| -> Vec<u8> {
        let mut w = CompactWriter::new();
        let mut last = 0i16;
        w.write_field_hdr(&mut last, 5, CompactType::Struct);
        let mut dl = 0i16;
        if let Some(s) = scale {
            w.write_i32_field(&mut dl, 1, s);
        }
        if let Some(p) = precision {
            w.write_i32_field(&mut dl, 2, p);
        }
        w.write_stop();
        w.write_stop();
        w.buf
    };
    assert_eq!(
        read_logical_type(&mut CompactReader::new(&build_decimal(Some(2), Some(10)))).unwrap(),
        LogicalType::Decimal {
            scale: 2,
            precision: 10
        }
    );
    for (s, p) in [
        (None, Some(10)),
        (Some(2), None),
        (Some(0), Some(0)),
        (Some(0), Some(-1)),
        (Some(-1), Some(5)),
        (Some(6), Some(5)),
    ] {
        read_logical_type(&mut CompactReader::new(&build_decimal(s, p)))
            .expect_err(&format!("Decimal({s:?}, {p:?}) must be rejected"));
    }

    // Integer: missing fields and invalid bitWidth.
    let build_int = |bw: Option<u8>, signed: Option<bool>| -> Vec<u8> {
        let mut w = CompactWriter::new();
        let mut last = 0i16;
        w.write_field_hdr(&mut last, 10, CompactType::Struct);
        let mut il = 0i16;
        if let Some(b) = bw {
            w.write_field_hdr(&mut il, 1, CompactType::Byte);
            w.buf.push(b);
        }
        if let Some(s) = signed {
            w.write_field_hdr(
                &mut il,
                2,
                if s {
                    CompactType::BoolTrue
                } else {
                    CompactType::BoolFalse
                },
            );
        }
        w.write_stop();
        w.write_stop();
        w.buf
    };
    for bw in [8u8, 16, 32, 64] {
        assert_eq!(
            read_logical_type(&mut CompactReader::new(&build_int(Some(bw), Some(false)))).unwrap(),
            LogicalType::Integer {
                bit_width: bw as i8,
                is_signed: false
            }
        );
    }
    for (bw, signed) in [
        (None, Some(true)),
        (Some(32), None),
        (Some(0), Some(true)),
        (Some(24), Some(true)),
        (Some(128), Some(true)),
    ] {
        read_logical_type(&mut CompactReader::new(&build_int(bw, signed)))
            .expect_err(&format!("IntType({bw:?}, {signed:?}) must be rejected"));
    }

    // Timestamp: missing isAdjustedToUTC, missing unit, empty TimeUnit, multi-member TimeUnit, single unknown TimeUnit.
    let build_ts = |utc: Option<bool>, units: Option<&[i16]>| -> Vec<u8> {
        let mut w = CompactWriter::new();
        let mut last = 0i16;
        w.write_field_hdr(&mut last, 8, CompactType::Struct);
        let mut tl = 0i16;
        if let Some(u) = utc {
            w.write_field_hdr(
                &mut tl,
                1,
                if u {
                    CompactType::BoolTrue
                } else {
                    CompactType::BoolFalse
                },
            );
        }
        if let Some(unit_fids) = units {
            w.write_field_hdr(&mut tl, 2, CompactType::Struct);
            let mut ul = 0i16;
            for &ufid in unit_fids {
                w.write_field_hdr(&mut ul, ufid, CompactType::Struct);
                w.write_stop();
            }
            w.write_stop();
        }
        w.write_stop();
        w.write_stop();
        w.buf
    };
    assert_eq!(
        read_logical_type(&mut CompactReader::new(&build_ts(Some(true), Some(&[2])))).unwrap(),
        LogicalType::Timestamp {
            is_adjusted_to_utc: true,
            unit: TimeUnit::Micros
        }
    );
    assert_eq!(
        read_logical_type(&mut CompactReader::new(&build_ts(Some(false), Some(&[99])))).unwrap(),
        LogicalType::Other
    );
    for (utc, units) in [
        (None, Some(&[1i16][..])),
        (Some(true), None),
        (Some(true), Some(&[][..])),
        (Some(true), Some(&[1, 2][..])),
    ] {
        read_logical_type(&mut CompactReader::new(&build_ts(utc, units)))
            .expect_err(&format!("Timestamp({utc:?}, {units:?}) must be rejected"));
    }
}
