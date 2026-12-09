use super::*;

#[test]
fn compression_codec_display_and_from_str_roundtrip() {
    for c in [
        CompressionCodec::Uncompressed,
        CompressionCodec::Snappy,
        CompressionCodec::Gzip,
        CompressionCodec::Brotli,
        CompressionCodec::Zstd,
    ] {
        assert_eq!(c.to_string().parse::<CompressionCodec>().unwrap(), c);
    }
    assert_eq!(
        "none".parse::<CompressionCodec>().unwrap(),
        CompressionCodec::Uncompressed
    );
    let err = "lz4".parse::<CompressionCodec>().unwrap_err();
    assert!(err.to_string().contains("zstd"));
}
