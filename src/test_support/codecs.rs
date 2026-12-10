//! Page compression for hand-built fixtures, independent of the crate's own writer.

use std::io::Write;

use mini_parquet::CompressionCodec;

/// Compress `raw` with `codec`.
pub fn compress(raw: &[u8], codec: CompressionCodec) -> Vec<u8> {
    match codec {
        CompressionCodec::Snappy => snap::raw::Encoder::new().compress_vec(raw).unwrap(),
        CompressionCodec::Gzip => {
            let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
            enc.write_all(raw).unwrap();
            enc.finish().unwrap()
        }
        CompressionCodec::Zstd => {
            ruzstd::encoding::compress_to_vec(raw, ruzstd::encoding::CompressionLevel::Fastest)
        }
        CompressionCodec::Brotli => {
            let mut out = Vec::new();
            {
                let mut w = brotli::CompressorWriter::new(&mut out, 4096, 4, 22);
                w.write_all(raw).unwrap();
            }
            out
        }
        CompressionCodec::Lz4Raw => lz4_flex::block::compress(raw),
        _ => raw.to_vec(),
    }
}
