//! Page-level compression codecs backed by pure-Rust crates, each behind its own feature.

use crate::{ParquetError, Unsupported};

#[allow(dead_code)]
fn disabled(feature: &'static str) -> ParquetError {
    Unsupported::FeatureDisabled(feature).into()
}

/// Read `reader` to EOF, requiring exactly `expected_len` bytes (and never more than `max_bytes`).
#[cfg(any(feature = "gzip", feature = "zstd", feature = "brotli"))]
fn read_exact_len(
    reader: &mut dyn std::io::Read,
    init_cap: usize,
    expected_len: usize,
    max_bytes: usize,
    name: &str,
) -> Result<Vec<u8>, ParquetError> {
    if expected_len > max_bytes {
        return Err(ParquetError::LimitExceeded(format!(
            "{name} page length {expected_len} exceeds cap {max_bytes}"
        )));
    }
    let out = read_capped(reader, init_cap, expected_len, name)?;
    if out.len() != expected_len {
        return Err(ParquetError::codec(format!(
            "{name} decompress error: produced {} bytes, page header declares {expected_len}",
            out.len()
        )));
    }
    Ok(out)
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
        return Err(ParquetError::LimitExceeded(format!(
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
pub(crate) fn gzip_decompress(
    src: &[u8],
    expected_len: usize,
    max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    if src.len() < 18 || src[0] != 0x1f || src[1] != 0x8b {
        return Err(ParquetError::codec(
            "gzip decompress error: invalid or truncated gzip header".into(),
        ));
    }
    read_exact_len(
        &mut flate2::read::MultiGzDecoder::new(src),
        src.len(),
        expected_len,
        max_bytes,
        "gzip",
    )
}

#[cfg(not(feature = "gzip"))]
pub(crate) fn gzip_decompress(
    _src: &[u8],
    _expected_len: usize,
    _max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    Err(disabled("gzip"))
}

#[cfg(feature = "zstd")]
pub(crate) fn zstd_decompress(
    src: &[u8],
    expected_len: usize,
    max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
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
    read_exact_len(&mut dec, src.len(), expected_len, max_bytes, "zstd")
}

#[cfg(not(feature = "zstd"))]
pub(crate) fn zstd_decompress(
    _src: &[u8],
    _expected_len: usize,
    _max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    Err(disabled("zstd"))
}

#[cfg(feature = "brotli")]
pub(crate) fn brotli_decompress(
    src: &[u8],
    expected_len: usize,
    max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    read_exact_len(
        &mut brotli::Decompressor::new(src, 4096),
        src.len(),
        expected_len,
        max_bytes,
        "brotli",
    )
}

#[cfg(not(feature = "brotli"))]
pub(crate) fn brotli_decompress(
    _src: &[u8],
    _expected_len: usize,
    _max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    Err(disabled("brotli"))
}

/// Decompress a bare LZ4 block into exactly `expected_len` bytes.
#[cfg(feature = "lz4")]
fn lz4_block_exact(src: &[u8], expected_len: usize) -> Result<Vec<u8>, ParquetError> {
    let out = lz4_flex::block::decompress(src, expected_len)
        .map_err(|e| ParquetError::codec(format!("lz4 decompress error: {e}")))?;
    if out.len() != expected_len {
        return Err(ParquetError::codec(format!(
            "lz4 decompress error: produced {} bytes, expected {expected_len}",
            out.len()
        )));
    }
    Ok(out)
}

#[cfg(feature = "lz4")]
fn check_lz4_cap(expected_len: usize, max_bytes: usize) -> Result<(), ParquetError> {
    if expected_len > max_bytes {
        return Err(ParquetError::LimitExceeded(format!(
            "lz4 page length {expected_len} exceeds cap"
        )));
    }
    Ok(())
}

/// `LZ4_RAW` (wire ID 7): one bare LZ4 block.
#[cfg(feature = "lz4")]
pub(crate) fn lz4_raw_decompress(
    src: &[u8],
    expected_len: usize,
    max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    check_lz4_cap(expected_len, max_bytes)?;
    lz4_block_exact(src, expected_len)
}

#[cfg(not(feature = "lz4"))]
pub(crate) fn lz4_raw_decompress(
    _src: &[u8],
    _expected_len: usize,
    _max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    Err(disabled("lz4"))
}

/// Parse Hadoop `Lz4Codec` framing: repeated `[BE u32 frame_len]` followed by sub-blocks
/// `[BE u32 comp_len][lz4 block]` until `frame_len` bytes are produced. Must consume all of
/// `src` and produce exactly `expected_len` bytes.
#[cfg(feature = "lz4")]
fn lz4_hadoop_frames(src: &[u8], expected_len: usize) -> Result<Vec<u8>, ParquetError> {
    fn be_u32(src: &[u8], pos: &mut usize) -> Result<usize, ParquetError> {
        let end = pos.checked_add(4).filter(|&e| e <= src.len());
        let end = end.ok_or_else(|| ParquetError::codec("lz4 hadoop frame truncated".into()))?;
        let v = u32::from_be_bytes([src[*pos], src[*pos + 1], src[*pos + 2], src[*pos + 3]]);
        *pos = end;
        Ok(v as usize)
    }
    let bad = |m: &str| ParquetError::codec(format!("lz4 hadoop frame error: {m}"));
    let mut out = Vec::with_capacity(expected_len);
    let mut pos = 0;
    while out.len() < expected_len {
        let frame_len = be_u32(src, &mut pos)?;
        if frame_len == 0 || frame_len > expected_len - out.len() {
            return Err(bad("frame length is zero or exceeds remaining output"));
        }
        let frame_end = out.len() + frame_len;
        while out.len() < frame_end {
            let comp_len = be_u32(src, &mut pos)?;
            let end = pos
                .checked_add(comp_len)
                .filter(|&e| e <= src.len())
                .ok_or_else(|| bad("compressed block exceeds input"))?;
            let want = frame_end - out.len();
            let block = lz4_flex::block::decompress(&src[pos..end], want)
                .map_err(|e| bad(&format!("{e}")))?;
            if block.is_empty() || block.len() > want {
                return Err(bad("block produced empty or oversized output"));
            }
            out.extend_from_slice(&block);
            pos = end;
        }
    }
    if pos != src.len() {
        return Err(bad("trailing bytes after final frame"));
    }
    Ok(out)
}

/// Legacy `LZ4` (wire ID 5, read-only): Hadoop framing, falling back to a bare LZ4 block
/// (old `parquet-cpp`) only when framing fails and the raw block yields exactly `expected_len`.
#[cfg(feature = "lz4")]
pub(crate) fn lz4_hadoop_decompress(
    src: &[u8],
    expected_len: usize,
    max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    check_lz4_cap(expected_len, max_bytes)?;
    match lz4_hadoop_frames(src, expected_len) {
        Ok(v) => Ok(v),
        Err(framing_err) => lz4_block_exact(src, expected_len).map_err(|_| framing_err),
    }
}

#[cfg(not(feature = "lz4"))]
pub(crate) fn lz4_hadoop_decompress(
    _src: &[u8],
    _expected_len: usize,
    _max_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    Err(disabled("lz4"))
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
        #[cfg(feature = "lz4")]
        C::Lz4Raw => Ok(lz4_flex::block::compress(raw)),
        C::Lz4 => Err(ParquetError::Unsupported(Unsupported::Codec(
            "LZ4 (legacy Hadoop framing) is read-only; use LZ4_RAW".into(),
        ))),
        #[allow(unreachable_patterns)]
        other => Err(disabled(match other {
            C::Snappy => "snappy",
            C::Gzip => "gzip",
            C::Zstd => "zstd",
            C::Lz4Raw => "lz4",
            _ => "brotli",
        })),
    }
}
