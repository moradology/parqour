//! Hand-built Parquet page encoders for encodings and layouts the writer does not emit.

use mini_parquet::Encoding;

use super::thrift::{CompactType, CompactWriter};

/// Wrap an already-compressed payload in a `DataPage` v1 header.
///
/// Returns `(page_bytes, uncompressed_payload_len, total_page_len)`.
pub fn wrap_data_page_v1(
    uncompressed_len: usize,
    compressed_payload: &[u8],
    num_values: usize,
    encoding: Encoding,
) -> (Vec<u8>, usize, usize) {
    let mut hdr = CompactWriter::new();
    let mut last = 0i16;
    hdr.write_i32_field(&mut last, 1, 0); // DATA_PAGE
    hdr.write_i32_field(&mut last, 2, uncompressed_len as i32);
    hdr.write_i32_field(&mut last, 3, compressed_payload.len() as i32);
    hdr.write_field_hdr(&mut last, 5, CompactType::Struct);
    let mut dh = 0i16;
    hdr.write_i32_field(&mut dh, 1, num_values as i32);
    hdr.write_i32_field(&mut dh, 2, i32::from(encoding));
    hdr.write_i32_field(&mut dh, 3, i32::from(Encoding::Rle));
    hdr.write_i32_field(&mut dh, 4, i32::from(Encoding::Rle));
    hdr.write_stop();
    hdr.write_stop();
    let mut out = hdr.buf;
    out.extend_from_slice(compressed_payload);
    let total = out.len();
    (out, uncompressed_len, total)
}

/// Wrap a `DictionaryPage` with its Thrift `PageHeader`.
pub fn wrap_dict_page(
    uncompressed_len: usize,
    compressed_payload: &[u8],
    num_values: usize,
    encoding: Encoding,
) -> Vec<u8> {
    let mut hdr = CompactWriter::new();
    let mut last = 0i16;
    hdr.write_i32_field(&mut last, 1, 2); // DICTIONARY_PAGE
    hdr.write_i32_field(&mut last, 2, uncompressed_len as i32);
    hdr.write_i32_field(&mut last, 3, compressed_payload.len() as i32);
    hdr.write_field_hdr(&mut last, 7, CompactType::Struct);
    let mut dl = 0i16;
    hdr.write_i32_field(&mut dl, 1, num_values as i32);
    hdr.write_i32_field(&mut dl, 2, i32::from(encoding));
    hdr.write_stop();
    hdr.write_stop();
    let mut page = hdr.buf;
    page.extend_from_slice(compressed_payload);
    page
}

/// Wrap a `DataPageV2` with its Thrift `PageHeader`. `values` is already compressed when
/// `is_compressed`; `uncompressed_values_len` is its decompressed length.
#[allow(clippy::too_many_arguments)]
pub fn wrap_data_page_v2(
    num_values: usize,
    num_nulls: usize,
    num_rows: usize,
    encoding: Encoding,
    def_levels: &[u8],
    values: &[u8],
    uncompressed_values_len: usize,
    is_compressed: bool,
) -> Vec<u8> {
    let mut hdr = CompactWriter::new();
    let mut last = 0i16;
    hdr.write_i32_field(&mut last, 1, 3); // DATA_PAGE_V2
    hdr.write_i32_field(
        &mut last,
        2,
        (def_levels.len() + uncompressed_values_len) as i32,
    );
    hdr.write_i32_field(&mut last, 3, (def_levels.len() + values.len()) as i32);
    hdr.write_field_hdr(&mut last, 8, CompactType::Struct);
    let mut v2 = 0i16;
    hdr.write_i32_field(&mut v2, 1, num_values as i32);
    hdr.write_i32_field(&mut v2, 2, num_nulls as i32);
    hdr.write_i32_field(&mut v2, 3, num_rows as i32);
    hdr.write_i32_field(&mut v2, 4, i32::from(encoding));
    hdr.write_i32_field(&mut v2, 5, def_levels.len() as i32);
    hdr.write_i32_field(&mut v2, 6, 0);
    hdr.write_bool_field(&mut v2, 7, is_compressed);
    hdr.write_stop();
    hdr.write_stop();
    let mut page = hdr.buf;
    page.extend_from_slice(def_levels);
    page.extend_from_slice(values);
    page
}

/// Unsigned LEB128.
pub fn encode_uleb128(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Zigzag LEB128.
pub fn encode_zigzag_i64(v: i64, out: &mut Vec<u8>) {
    encode_uleb128(((v << 1) ^ (v >> 63)) as u64, out);
}

/// 1-bit RLE/bit-packed hybrid runs for presence flags (no length prefix).
pub fn encode_rle_bits(present: &[bool]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < present.len() {
        let val = present[i];
        let mut run = 1usize;
        while i + run < present.len() && present[i + run] == val {
            run += 1;
        }
        encode_uleb128((run as u64) << 1, &mut out);
        out.push(u8::from(val));
        i += run;
    }
    out
}

/// [`encode_rle_bits`] with the 4-byte little-endian length prefix used by `DataPage` v1.
pub fn encode_v1_def_levels(present: &[bool]) -> Vec<u8> {
    let rle = encode_rle_bits(present);
    let mut out = (rle.len() as u32).to_le_bytes().to_vec();
    out.extend_from_slice(&rle);
    out
}

/// Frame a Thrift `FileMetaData` body as a complete file: `PAR1 body len PAR1`.
pub fn wrap_footer(body: &[u8]) -> Vec<u8> {
    let mut file = b"PAR1".to_vec();
    file.extend_from_slice(body);
    file.extend_from_slice(&(body.len() as u32).to_le_bytes());
    file.extend_from_slice(b"PAR1");
    file
}
