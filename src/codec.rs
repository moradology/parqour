//! Page-level compression codecs backed by pure-Rust crates, each behind its own feature.

use crate::{ParquetError, Unsupported};

#[allow(dead_code)]
fn disabled(feature: &'static str) -> ParquetError {
    Unsupported::FeatureDisabled(feature).into()
}

/// Read `reader` to the end, erroring if more than `max_bytes` are produced.
#[cfg(any(feature = "gzip", feature = "zstd", feature = "brotli"))]
fn read_capped(
    reader: &mut dyn std::io::Read,
    init_cap: usize,
    max_bytes: usize,
    name: &str,
) -> Result<Vec<u8>, ParquetError> {
    let mut out = Vec::with_capacity(init_cap.min(max_bytes));
    let mut buf = [0u8; 8192];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| ParquetError::codec(format!("{name} decompress error: {e}")))?;
        if n == 0 {
            return Ok(out);
        }
        if out.len().saturating_add(n) > max_bytes {
            return Err(ParquetError::codec(format!(
                "{name} decompress error: output exceeds {max_bytes} bytes"
            )));
        }
        out.extend_from_slice(&buf[..n]);
    }
}

#[cfg(feature = "snappy")]
pub(crate) fn snappy_decompress(
    src: &[u8],
    expected_len: usize,
    max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    let decoded_len = snap::raw::decompress_len(src)
        .map_err(|e| ParquetError::codec(format!("snappy header error: {e}")))?;
    if decoded_len != expected_len {
        return Err(ParquetError::codec(
            "Snappy payload length disagrees with page header".into(),
        ));
    }
    if decoded_len > max_bytes {
        return Err(ParquetError::codec(format!(
            "snappy page length {decoded_len} exceeds cap"
        )));
    }
    snap::raw::Decoder::new()
        .decompress_vec(src)
        .map_err(|e| ParquetError::codec(format!("snappy decompress error: {e}")))
}

#[cfg(not(feature = "snappy"))]
pub(crate) fn snappy_decompress(
    _src: &[u8],
    _expected_len: usize,
    _max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    Err(disabled("snappy"))
}

#[cfg(feature = "gzip")]
pub(crate) fn gzip_decompress(src: &[u8], max_bytes: usize) -> Result<Vec<u8>, ParquetError> {
    if src.len() < 18 || src[0] != 0x1f || src[1] != 0x8b {
        return Err(ParquetError::codec(
            "gzip decompress error: invalid or truncated gzip header".into(),
        ));
    }
    read_capped(
        &mut flate2::read::MultiGzDecoder::new(src),
        src.len(),
        max_bytes,
        "gzip",
    )
}

#[cfg(not(feature = "gzip"))]
pub(crate) fn gzip_decompress(_src: &[u8], _max_bytes: usize) -> Result<Vec<u8>, ParquetError> {
    Err(disabled("gzip"))
}

#[cfg(feature = "zstd")]
pub(crate) fn zstd_decompress(src: &[u8], max_bytes: usize) -> Result<Vec<u8>, ParquetError> {
    if src.len() < 4 {
        return Err(ParquetError::codec(
            "zstd decompress error: truncated zstd frame".into(),
        ));
    }
    let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    if magic != 0xFD2F_B528 && (magic & 0xFFFF_FFF0) != 0x184D_2A50 {
        return Err(ParquetError::codec(
            "zstd decompress error: corrupt zstd frame header".into(),
        ));
    }
    let mut dec = ruzstd::decoding::StreamingDecoder::new(src)
        .map_err(|e| ParquetError::codec(format!("zstd decompress error: {e}")))?;
    read_capped(&mut dec, src.len(), max_bytes, "zstd")
}

#[cfg(not(feature = "zstd"))]
pub(crate) fn zstd_decompress(_src: &[u8], _max_bytes: usize) -> Result<Vec<u8>, ParquetError> {
    Err(disabled("zstd"))
}

#[cfg(feature = "brotli")]
pub(crate) fn brotli_decompress(src: &[u8], max_bytes: usize) -> Result<Vec<u8>, ParquetError> {
    read_capped(
        &mut brotli::Decompressor::new(src, 4096),
        src.len(),
        max_bytes,
        "brotli",
    )
}

#[cfg(not(feature = "brotli"))]
pub(crate) fn brotli_decompress(_src: &[u8], _max_bytes: usize) -> Result<Vec<u8>, ParquetError> {
    Err(disabled("brotli"))
}

/// Compress `raw` with `codec`, or report the Cargo feature it needs.
#[cfg(feature = "writer")]
pub(crate) fn compress(
    raw: &[u8],
    codec: crate::CompressionCodec,
) -> Result<Vec<u8>, ParquetError> {
    use crate::CompressionCodec as C;
    match codec {
        C::Unknown(_) => Err(crate::Unsupported::Codec(codec.to_string()).into()),
        C::Uncompressed => Ok(raw.to_vec()),
        #[cfg(feature = "snappy")]
        C::Snappy => snap::raw::Encoder::new()
            .compress_vec(raw)
            .map_err(|e| ParquetError::codec(format!("snappy compress error: {e}"))),
        #[cfg(feature = "gzip")]
        C::Gzip => {
            use std::io::Write;
            let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
            enc.write_all(raw)
                .and_then(|()| enc.finish())
                .map_err(|e| ParquetError::codec(format!("gzip compress error: {e}")))
        }
        // The pure-Rust `ruzstd` encoder implements only its `Fastest` level (~zstd level 1).
        #[cfg(feature = "zstd")]
        C::Zstd => Ok(ruzstd::encoding::compress_to_vec(
            raw,
            ruzstd::encoding::CompressionLevel::Fastest,
        )),
        #[cfg(feature = "brotli")]
        C::Brotli => {
            use std::io::Write;
            let mut out = Vec::with_capacity(raw.len() / 2);
            {
                let mut w = brotli::CompressorWriter::new(&mut out, 4096, 4, 22);
                w.write_all(raw)
                    .map_err(|e| ParquetError::codec(format!("brotli compress error: {e}")))?;
            }
            Ok(out)
        }
        #[allow(unreachable_patterns)]
        other => Err(disabled(match other {
            C::Snappy => "snappy",
            C::Gzip => "gzip",
            C::Zstd => "zstd",
            _ => "brotli",
        })),
    }
}
