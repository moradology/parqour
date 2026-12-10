use super::*;

#[test]
fn compression_codec_display_and_from_str_roundtrip() {
    for c in [
        CompressionCodec::Uncompressed,
        CompressionCodec::Snappy,
        CompressionCodec::Gzip,
        CompressionCodec::Lzo,
        CompressionCodec::Brotli,
        CompressionCodec::Zstd,
        CompressionCodec::Lz4,
        CompressionCodec::Lz4Raw,
    ] {
        assert_eq!(c.to_string().parse::<CompressionCodec>().unwrap(), c);
    }
    assert_eq!(
        "none".parse::<CompressionCodec>().unwrap(),
        CompressionCodec::Uncompressed
    );
    assert_eq!(i32::from(CompressionCodec::Lzo), 3);
    assert_eq!(CompressionCodec::from(3), CompressionCodec::Lzo);
    let err = "unknown-codec".parse::<CompressionCodec>().unwrap_err();
    assert!(err.to_string().contains("zstd"));
}

#[test]
fn unknown_wire_ids_preserve_signed_values() {
    for id in [i32::MIN, -1, 99, i32::MAX] {
        assert_eq!(PhysicalType::from(id), PhysicalType::Unknown(id));
        assert_eq!(Encoding::from(id), Encoding::Unknown(id));
        assert_eq!(CompressionCodec::from(id), CompressionCodec::Unknown(id));
        assert_eq!(i32::from(PhysicalType::from(id)), id);
        assert_eq!(i32::from(Encoding::from(id)), id);
        assert_eq!(i32::from(CompressionCodec::from(id)), id);
    }
}
