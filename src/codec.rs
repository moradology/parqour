//! Page-level compression codecs backed by pure-Rust crates, each behind its own feature.

use crate::{ParquetError, Unsupported};

#[allow(dead_code)]
fn disabled(feature: &'static str) -> ParquetError {
    Unsupported::FeatureDisabled(feature).into()
}

/// Read `reader` to EOF, requiring exactly `expected_len` bytes (and never more than `max_bytes`).
#[cfg(any(feature = "gzip", feature = "brotli"))]
fn read_exact_len(
    reader: &mut dyn std::io::Read,
    expected_len: usize,
    max_bytes: usize,
    name: &str,
) -> Result<Vec<u8>, ParquetError> {
    if expected_len > max_bytes {
        return Err(ParquetError::LimitExceeded(format!(
            "{name} page length {expected_len} exceeds cap {max_bytes}"
        )));
    }
    let out = read_capped(reader, expected_len, expected_len, name)?;
    if out.len() != expected_len {
        return Err(ParquetError::codec(format!(
            "{name} decompress error: produced {} bytes, page header declares {expected_len}",
            out.len()
        )));
    }
    Ok(out)
}

/// Read `reader` to the end, erroring if more than `max_bytes` are produced.
///
/// Fills an 8 KiB stack buffer before pre-allocating `init_cap.min(max_bytes)`, so
/// high-ratio pages allocate once without repeated growth while hostile truncated streams
/// never trigger a large up-front allocation.
#[cfg(any(feature = "gzip", feature = "brotli"))]
fn read_capped(
    reader: &mut dyn std::io::Read,
    init_cap: usize,
    max_bytes: usize,
    name: &str,
) -> Result<Vec<u8>, ParquetError> {
    let mut buf = [0u8; 8192];
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = reader
            .read(&mut buf[filled..])
            .map_err(|e| ParquetError::codec(format!("{name} decompress error: {e}")))?;
        if n == 0 {
            return Ok(buf[..filled].to_vec());
        }
        filled += n;
        if filled > max_bytes {
            return Err(ParquetError::codec(format!(
                "{name} decompress error: output exceeds {max_bytes} bytes"
            )));
        }
    }
    let mut out = Vec::with_capacity(init_cap.min(max_bytes).max(filled));
    out.extend_from_slice(&buf[..filled]);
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

/// Decompress a raw Snappy block into exactly `dst.len()` bytes.
#[cfg(feature = "snappy")]
pub(crate) fn snappy_decompress_into(src: &[u8], dst: &mut [u8]) -> Result<(), ParquetError> {
    let decoded_len = snap::raw::decompress_len(src)
        .map_err(|e| ParquetError::codec(format!("snappy header error: {e}")))?;
    if decoded_len != dst.len() {
        return Err(ParquetError::codec(
            "Snappy payload length disagrees with page header".into(),
        ));
    }
    let n = snap::raw::Decoder::new()
        .decompress(src, dst)
        .map_err(|e| ParquetError::codec(format!("snappy decompress error: {e}")))?;
    if n != decoded_len {
        return Err(ParquetError::codec(format!(
            "snappy decompress error: produced {n} bytes, expected {decoded_len}"
        )));
    }
    Ok(())
}

#[cfg(not(feature = "snappy"))]
pub(crate) fn snappy_decompress_into(_src: &[u8], _dst: &mut [u8]) -> Result<(), ParquetError> {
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

/// Zstandard frame decoder kept across pages so its window and tables are allocated once.
#[derive(Default)]
pub(crate) struct ZstdDecoder {
    #[cfg(feature = "zstd")]
    frame: ruzstd::decoding::FrameDecoder,
}

/// Decompress one Zstandard frame into exactly `dst.len()` bytes.
#[cfg(feature = "zstd")]
pub(crate) fn zstd_decompress_into(
    decoder: &mut ZstdDecoder,
    src: &[u8],
    dst: &mut [u8],
) -> Result<(), ParquetError> {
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
    use ruzstd::decoding::BlockDecodingStrategy;
    use std::io::Read;
    let fail =
        |e: &dyn std::fmt::Display| ParquetError::codec(format!("zstd decompress error: {e}"));
    let frame = &mut decoder.frame;
    // One frame, decoded block by block straight out of the reused decoder's buffer. Bytes
    // after the frame are not decoded (as with a streaming read of the first frame).
    let mut input = src;
    frame.reset(&mut input).map_err(|e| fail(&e))?;
    let mut filled = 0;
    loop {
        // Decode about what still fits (at least one block, at most 1 MiB per step), so a frame
        // that inflates past the page buffers at most one step beyond its window.
        let want = (dst.len() - filled).clamp(1, 1 << 20);
        frame
            .decode_blocks(&mut input, BlockDecodingStrategy::UptoBytes(want))
            .map_err(|e| fail(&e))?;
        filled += frame.read(&mut dst[filled..]).map_err(|e| fail(&e))?;
        // `read` drains everything collectable into a non-full `dst`.
        if frame.can_collect() > 0 {
            return Err(ParquetError::codec(format!(
                "zstd decompress error: output exceeds {} bytes",
                dst.len()
            )));
        }
        if frame.is_finished() {
            break;
        }
    }
    if filled != dst.len() {
        return Err(ParquetError::codec(format!(
            "zstd decompress error: produced {filled} bytes, page header declares {}",
            dst.len()
        )));
    }
    Ok(())
}

#[cfg(not(feature = "zstd"))]
pub(crate) fn zstd_decompress_into(
    _decoder: &mut ZstdDecoder,
    _src: &[u8],
    _dst: &mut [u8],
) -> Result<(), ParquetError> {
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

#[cfg(any(feature = "lz4", feature = "lzo"))]
fn check_block_cap(codec: &str, expected_len: usize, max_bytes: usize) -> Result<(), ParquetError> {
    if expected_len > max_bytes {
        return Err(ParquetError::LimitExceeded(format!(
            "{codec} page length {expected_len} exceeds cap"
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
    check_block_cap("lz4", expected_len, max_bytes)?;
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

/// Each Hadoop frame declares its total output size. Sub-blocks have independent
/// dictionaries and declare only their compressed size.
#[cfg(any(feature = "lz4", feature = "lzo"))]
fn hadoop_frames(
    mut src: &[u8],
    expected_len: usize,
    decode: impl Fn(&[u8], &mut [u8]) -> Result<usize, ParquetError>,
) -> Result<Vec<u8>, ParquetError> {
    fn length(src: &mut &[u8]) -> Result<usize, ParquetError> {
        let (bytes, rest) = src
            .split_first_chunk()
            .ok_or_else(|| ParquetError::codec("truncated Hadoop length".into()))?;
        *src = rest;
        Ok(u32::from_be_bytes(*bytes) as usize)
    }
    let mut out = vec![0; expected_len];
    let mut remaining = out.as_mut_slice();
    while !remaining.is_empty() {
        let frame_len = length(&mut src)?;
        let mut frame = remaining
            .split_off_mut(..frame_len)
            .filter(|f| !f.is_empty())
            .ok_or_else(|| ParquetError::codec("invalid Hadoop frame length".into()))?;
        while !frame.is_empty() {
            let compressed = length(&mut src)?;
            let block = src
                .split_off(..compressed)
                .ok_or_else(|| ParquetError::codec("truncated Hadoop sub-block".into()))?;
            let produced = decode(block, frame)?;
            frame = frame
                .get_mut(produced..)
                .filter(|_| produced != 0)
                .ok_or_else(|| {
                    ParquetError::codec("invalid Hadoop sub-block output length".into())
                })?;
        }
    }
    if !src.is_empty() {
        return Err(ParquetError::codec(
            "trailing bytes after final Hadoop frame".into(),
        ));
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
    check_block_cap("lz4", expected_len, max_bytes)?;
    match hadoop_frames(src, expected_len, |block, dst| {
        lz4_flex::block::decompress_into(block, dst)
            .map_err(|e| ParquetError::codec(format!("lz4 decompress error: {e}")))
    }) {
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
        C::Lzo => Err(Unsupported::Codec("Hadoop LZO is read-only".into()).into()),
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

#[cfg(feature = "lzo")]
pub(crate) fn lzo_hadoop_decompress(
    src: &[u8],
    expected_len: usize,
    max_uncompressed_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    check_block_cap("lzo", expected_len, max_uncompressed_bytes)?;
    // Hadoop can finish an empty stream with a single zero length.
    if expected_len == 0 && src == [0; 4] {
        return Ok(Vec::new());
    }
    hadoop_frames(src, expected_len, lzo1x_block)
}

#[cfg(not(feature = "lzo"))]
pub(crate) fn lzo_hadoop_decompress(
    _src: &[u8],
    _expected_len: usize,
    _max_uncompressed_bytes: usize,
) -> Result<Vec<u8>, ParquetError> {
    Err(disabled("lzo"))
}

/// Decode one LZO1X block into at most the remaining frame space.
#[cfg(feature = "lzo")]
fn lzo1x_block(mut src: &[u8], dst: &mut [u8]) -> Result<usize, ParquetError> {
    fn bad(msg: &str) -> ParquetError {
        ParquetError::codec(format!("lzo decompress error: {msg}"))
    }
    fn byte(src: &mut &[u8]) -> Result<usize, ParquetError> {
        src.split_off_first()
            .copied()
            .map(usize::from)
            .ok_or_else(|| bad("truncated instruction"))
    }
    fn length(src: &mut &[u8], op: usize, mask: usize, base: usize) -> Result<usize, ParquetError> {
        let short = op & mask;
        if short != 0 {
            return Ok(base + short);
        }
        // Frame lengths are u32 even on a 64-bit host.
        let mut len = (base + mask) as u32;
        loop {
            let b = byte(src)? as u32;
            len = len
                .checked_add(if b == 0 { 255 } else { b })
                .ok_or_else(|| bad("length extension overflow"))?;
            if b != 0 {
                return Ok(len as usize);
            }
        }
    }
    fn literals(
        src: &mut &[u8],
        dst: &mut [u8],
        pos: &mut usize,
        n: usize,
    ) -> Result<(), ParquetError> {
        let input = src
            .split_off(..n)
            .ok_or_else(|| bad("truncated literals"))?;
        let output = dst[*pos..]
            .get_mut(..n)
            .ok_or_else(|| bad("literals exceed frame"))?;
        output.copy_from_slice(input);
        *pos += n;
        Ok(())
    }

    let mut pos = 0;
    // Opcodes below 16 depend on how many literals preceded them.
    let mut previous_literals = 0;
    let mut op = byte(&mut src)?;
    if op > 17 {
        previous_literals = op - 17;
        literals(&mut src, dst, &mut pos, previous_literals)?;
        op = byte(&mut src)?;
    }
    loop {
        let (dist, len, trailing) = match op {
            0..=15 if previous_literals == 0 => {
                previous_literals = length(&mut src, op, 15, 3)?;
                literals(&mut src, dst, &mut pos, previous_literals)?;
                op = byte(&mut src)?;
                continue;
            }
            0..=15 => {
                let offset = (byte(&mut src)? << 2) + (op >> 2);
                if previous_literals < 4 {
                    (1 + offset, 2, op & 3)
                } else {
                    (2049 + offset, 3, op & 3)
                }
            }
            16..=63 => {
                let m4 = op < 32;
                let len = length(&mut src, op, if m4 { 7 } else { 31 }, 2)?;
                let low = byte(&mut src)?;
                let offset = (byte(&mut src)? << 6) + (low >> 2);
                let dist = if m4 {
                    let offset = ((op & 8) << 11) + offset;
                    if offset == 0 {
                        return if op == 17 && low == 0 && src.is_empty() {
                            Ok(pos)
                        } else {
                            Err(bad("invalid end marker or trailing bytes"))
                        };
                    }
                    16384 + offset
                } else {
                    1 + offset
                };
                (dist, len, low & 3)
            }
            _ => (
                1 + ((op >> 2) & 7) + (byte(&mut src)? << 3),
                (op >> 5) + 1,
                op & 3,
            ),
        };
        if dist > pos || len > dst.len() - pos {
            return Err(bad("match outside block"));
        }
        // Forward copying lets an overlapping match repeat its own output.
        for i in pos..pos + len {
            dst[i] = dst[i - dist];
        }
        pos += len;
        literals(&mut src, dst, &mut pos, trailing)?;
        previous_literals = trailing;
        op = byte(&mut src)?;
    }
}

#[cfg(all(test, feature = "lzo"))]
mod lzo_tests;
