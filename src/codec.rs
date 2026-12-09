//! Page-level compression codecs backed by pure-Rust crates.

use std::io::{Read, Write};

use crate::ParquetError;

/// Read `reader` to the end, erroring if more than `max_bytes` are produced.
fn read_capped(
    reader: &mut dyn Read,
    init_cap: usize,
    max_bytes: usize,
    name: &str,
) -> Result<Vec<u8>, ParquetError> {
    let mut out = Vec::with_capacity(init_cap.min(max_bytes));
    let mut buf = [0u8; 8192];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| ParquetError::Codec(format!("{name} decompress error: {e}")))?;
        if n == 0 {
            return Ok(out);
        }
        if out.len().saturating_add(n) > max_bytes {
            return Err(ParquetError::Codec(format!(
                "{name} decompress error: output exceeds {max_bytes} bytes"
            )));
        }
        out.extend_from_slice(&buf[..n]);
    }
}

pub(crate) fn gzip_decompress(src: &[u8], max_bytes: usize) -> Result<Vec<u8>, ParquetError> {
    if src.len() < 18 || src[0] != 0x1f || src[1] != 0x8b {
        return Err(ParquetError::Codec(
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

pub(crate) fn zstd_decompress(src: &[u8], max_bytes: usize) -> Result<Vec<u8>, ParquetError> {
    if src.len() < 4 {
        return Err(ParquetError::Codec(
            "zstd decompress error: truncated zstd frame".into(),
        ));
    }
    let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    if magic != 0xFD2F_B528 && (magic & 0xFFFF_FFF0) != 0x184D_2A50 {
        return Err(ParquetError::Codec(
            "zstd decompress error: corrupt zstd frame header".into(),
        ));
    }
    let mut dec = ruzstd::decoding::StreamingDecoder::new(src)
        .map_err(|e| ParquetError::Codec(format!("zstd decompress error: {e}")))?;
    read_capped(&mut dec, src.len(), max_bytes, "zstd")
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
    Err(ParquetError::Unsupported(
        "brotli decompression requires the `brotli` feature".into(),
    ))
}

pub(crate) fn gzip_compress(raw: &[u8]) -> Result<Vec<u8>, ParquetError> {
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
    enc.write_all(raw)
        .map_err(|e| ParquetError::Codec(format!("gzip compress error: {e}")))?;
    enc.finish()
        .map_err(|e| ParquetError::Codec(format!("gzip compress error: {e}")))
}

/// Compress into a Zstd frame. The pure-Rust `ruzstd` encoder implements only `Uncompressed`
/// and `Fastest` (~zstd level 1): `level <= 0` stores raw blocks, any positive level uses
/// `Fastest`.
pub(crate) fn zstd_compress(raw: &[u8], level: i32) -> Result<Vec<u8>, ParquetError> {
    let lvl = if level <= 0 {
        ruzstd::encoding::CompressionLevel::Uncompressed
    } else {
        ruzstd::encoding::CompressionLevel::Fastest
    };
    Ok(ruzstd::encoding::compress_to_vec(raw, lvl))
}

#[cfg(feature = "brotli")]
pub(crate) fn brotli_compress(raw: &[u8]) -> Result<Vec<u8>, ParquetError> {
    let mut out = Vec::with_capacity(raw.len() / 2);
    {
        let mut w = brotli::CompressorWriter::new(&mut out, 4096, 4, 22);
        w.write_all(raw)
            .map_err(|e| ParquetError::Codec(format!("brotli compress error: {e}")))?;
    }
    Ok(out)
}

#[cfg(not(feature = "brotli"))]
pub(crate) fn brotli_compress(_raw: &[u8]) -> Result<Vec<u8>, ParquetError> {
    Err(ParquetError::Unsupported(
        "brotli compress unavailable: requires the `brotli` feature".into(),
    ))
}
