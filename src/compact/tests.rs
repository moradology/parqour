use std::time::{Duration, Instant};

use super::*;
use crate::metadata::{PARQUET_MAGIC, parse_footer_from_tail};

#[test]
fn full_field_id_delta_spans_i16_range() {
    let mut writer = CompactWriter::new();
    let mut last = i16::MAX;
    writer.write_field_hdr(&mut last, i16::MIN, CompactType::I32);
    assert_eq!(writer.buf, [0x05, 0xff, 0xff, 0x03]);
}

/// Build a minimal Parquet file wrapping `meta_bytes` as the Thrift footer.
fn wrap_parquet_footer(meta_bytes: &[u8]) -> Vec<u8> {
    let mut file = Vec::with_capacity(12 + meta_bytes.len());
    file.extend_from_slice(PARQUET_MAGIC);
    file.extend_from_slice(meta_bytes);
    file.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    file.extend_from_slice(PARQUET_MAGIC);
    file
}

#[test]
fn rejects_list_and_set_with_stop_or_invalid_elem_type() {
    // Empty list with Stop element type (0x00) is emitted by fastparquet / thriftpy.
    let mut r = CompactReader::new(&[0x00]);
    assert_eq!(r.read_list_header().unwrap(), (CompactType::Stop, 0));

    // Non-empty list with Stop element type (0x10) must still be rejected.
    let mut r = CompactReader::new(&[0x10, 0x00]);
    assert!(matches!(
        r.read_list_header(),
        Err(ParquetError::Corrupt { .. })
    ));

    // 4_294_967_295-element list with Stop element type
    let huge_stop_list = [0xf0, 0xff, 0xff, 0xff, 0xff, 0x0f];
    let mut r = CompactReader::new(&huge_stop_list);
    assert!(matches!(
        r.read_list_header(),
        Err(ParquetError::Corrupt { .. })
    ));

    // Invalid element wire types 13, 14, 15
    for nibble in 13u8..=15 {
        let buf = [nibble];
        let mut r = CompactReader::new(&buf);
        assert!(matches!(
            r.read_list_header(),
            Err(ParquetError::Corrupt { .. })
        ));
    }

    // Skipping LIST and SET with Stop element type and u32::MAX count fails immediately
    for container in [CompactType::List, CompactType::Set] {
        let start = Instant::now();
        let mut r = CompactReader::new(&huge_stop_list);
        let res = r.skip_value(container);
        assert!(matches!(res, Err(ParquetError::Corrupt { .. })));
        assert!(start.elapsed() < Duration::from_millis(50));
    }
}

#[test]
fn rejects_list_and_set_count_exceeding_remaining() {
    // Valid element types (Byte, I32, Struct, BoolFalse) with u32::MAX count
    for elem in [
        CompactType::Byte,
        CompactType::I32,
        CompactType::Struct,
        CompactType::BoolFalse,
    ] {
        let buf = [0xf0 | (elem as u8), 0xff, 0xff, 0xff, 0xff, 0x0f];
        let mut r = CompactReader::new(&buf);
        assert!(matches!(
            r.read_list_header(),
            Err(ParquetError::Corrupt { .. })
        ));

        for container in [CompactType::List, CompactType::Set] {
            let start = Instant::now();
            let mut r = CompactReader::new(&buf);
            let res = r.skip_value(container);
            assert!(matches!(res, Err(ParquetError::Corrupt { .. })));
            assert!(start.elapsed() < Duration::from_millis(50));
        }
    }

    // Inline count 3 with only 2 remaining bytes fails
    let mut r = CompactReader::new(&[0x33, 0x01, 0x02]);
    assert!(matches!(
        r.read_list_header(),
        Err(ParquetError::Corrupt { .. })
    ));

    // Inline count 3 with 3 remaining bytes succeeds
    let mut r = CompactReader::new(&[0x33, 0x01, 0x02, 0x03]);
    assert_eq!(r.read_list_header().unwrap(), (CompactType::Byte, 3));
}

#[test]
fn empty_map_succeeds_and_invalid_or_oversized_maps_fail() {
    // Empty map (count == 0, no key/val type byte) succeeds per Thrift Compact Protocol spec
    let mut r = CompactReader::new(&[0x00]);
    assert_eq!(
        r.read_map_header().unwrap(),
        (CompactType::Stop, CompactType::Stop, 0)
    );
    let mut r = CompactReader::new(&[0x00]);
    r.skip_value(CompactType::Map).unwrap();
    assert_eq!(r.remaining(), 0);

    // Non-empty map with Stop key or Stop value fails
    for kv_byte in [0x00u8, 0x03, 0x30] {
        let buf = [0x01, kv_byte, 0x00, 0x00];
        let mut r = CompactReader::new(&buf);
        assert!(matches!(
            r.read_map_header(),
            Err(ParquetError::Corrupt { .. })
        ));
    }

    // u32::MAX map with Stop key/val types fails immediately
    let huge_stop_map = [0xff, 0xff, 0xff, 0xff, 0x0f, 0x00];
    let start = Instant::now();
    let mut r = CompactReader::new(&huge_stop_map);
    assert!(matches!(
        r.skip_value(CompactType::Map),
        Err(ParquetError::Corrupt { .. })
    ));
    assert!(start.elapsed() < Duration::from_millis(50));

    // Non-empty map with invalid key/val wire type nibbles (13..=15) fails
    for nibble in 13u8..=15 {
        let bad_key = [0x01, (nibble << 4) | 3, 0x00, 0x00];
        let mut r = CompactReader::new(&bad_key);
        assert!(matches!(
            r.read_map_header(),
            Err(ParquetError::Corrupt { .. })
        ));
        let bad_val = [0x01, (3 << 4) | nibble, 0x00, 0x00];
        let mut r = CompactReader::new(&bad_val);
        assert!(matches!(
            r.read_map_header(),
            Err(ParquetError::Corrupt { .. })
        ));
    }

    // Valid key/val types with u32::MAX count fails immediately
    for kv_byte in [
        ((CompactType::Byte as u8) << 4) | (CompactType::Byte as u8),
        ((CompactType::I32 as u8) << 4) | (CompactType::Struct as u8),
        ((CompactType::BoolFalse as u8) << 4) | (CompactType::BoolTrue as u8),
    ] {
        let buf = [0xff, 0xff, 0xff, 0xff, 0x0f, kv_byte];
        let start = Instant::now();
        let mut r = CompactReader::new(&buf);
        assert!(matches!(
            r.skip_value(CompactType::Map),
            Err(ParquetError::Corrupt { .. })
        ));
        assert!(start.elapsed() < Duration::from_millis(50));
    }

    // 1-entry map requires at least 2 remaining bytes (1 key + 1 value)
    let mut r = CompactReader::new(&[0x01, 0x33, 0xaa]);
    assert!(matches!(
        r.read_map_header(),
        Err(ParquetError::Corrupt { .. })
    ));

    // Valid 1-entry map with Bool key and Byte value skips cleanly and consumes both bytes
    let mut r = CompactReader::new(&[0x01, 0x23, 0x01, 0x42]);
    r.skip_value(CompactType::Map).unwrap();
    assert_eq!(r.remaining(), 0);
}

#[test]
fn rejects_field_header_with_stop_wire_type() {
    let mut r = CompactReader::new(&[0x10]);
    let mut last = 0i16;
    assert!(matches!(
        r.read_field_header(&mut last),
        Err(ParquetError::Corrupt { .. })
    ));
}

#[test]
fn end_to_end_20_byte_parquet_footer_dos_fails_immediately() {
    // Exact 20-byte Parquet file from issue #1182:
    // 4B "PAR1" + 8B Thrift footer (unknown field 9 LIST of Stop, count = u32::MAX, Stop)
    // + 4B footer_len (8) + 4B "PAR1".
    let meta = [0x99, 0xf0, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00];
    let file = wrap_parquet_footer(&meta);
    assert_eq!(file.len(), 20);

    let start = Instant::now();
    let err = parse_footer_from_tail(&file, file.len() as u64).unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt { .. }));
    assert!(start.elapsed() < Duration::from_millis(50));

    // Same for unknown SET field (wire type 10 = 0x0a) and valid elem type (Byte = 3)
    for meta in [
        [0x9a, 0xf0, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00], // SET of Stop, u32::MAX
        [0x9a, 0xf3, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00], // SET of Byte, u32::MAX
        [0x99, 0xfc, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00], // LIST of Struct, u32::MAX
        [0x29, 0xfc, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00], // field 2 (schema) LIST of Struct, u32::MAX
        [0x9b, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x00, 0x00], // MAP of Stop/Stop, u32::MAX
        [0x9b, 0xff, 0xff, 0xff, 0xff, 0x0f, 0x33, 0x00], // MAP of Byte/Byte, u32::MAX
    ] {
        let file = wrap_parquet_footer(&meta);
        let start = Instant::now();
        let err = parse_footer_from_tail(&file, file.len() as u64).unwrap_err();
        assert!(matches!(err, ParquetError::Corrupt { .. }));
        assert!(start.elapsed() < Duration::from_millis(50));
    }
}
