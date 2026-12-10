//! Structured + adversarial fuzzer for `mini-parquet` encodings, `DataPageV2`, all 8 physical
//! types, all compression codecs (including `blosc_decode::zstd`), `RLE_DICTIONARY` fast paths
//! (with multi-page dict-to-PLAIN fallback), `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`,
//! `BYTE_STREAM_SPLIT`, `RLE` booleans, and `Admission::charge_plain_excess`.
#![no_main]

use std::io::Write;

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use mini_parquet::{
    BoundedPool, CompressionCodec, DecodeOptions, Encoding, ParquetFile, PhysicalType, Repetition,
    TypedValues, Unbounded,
};
use mini_parquet_fuzz::assert_decoded_invariants;
use mini_parquet_fuzz::fixture::{
    FixtureChunk, FixtureLogicalType, FixtureSchema, ParquetFixtureBuilder,
};
use mini_parquet_fuzz::pages::{
    encode_rle_bits, encode_uleb128, encode_zigzag_i64, wrap_data_page_v1, wrap_data_page_v2,
    wrap_dict_page,
};

#[derive(Arbitrary, Debug, Clone, Copy)]
enum CodecChoice {
    Uncompressed,
    Snappy,
    Gzip,
    Zstd,
    Brotli,
    Lz4Raw,
}

impl CodecChoice {
    fn to_parquet(self) -> CompressionCodec {
        match self {
            Self::Uncompressed => CompressionCodec::Uncompressed,
            Self::Snappy => CompressionCodec::Snappy,
            Self::Gzip => CompressionCodec::Gzip,
            Self::Zstd => CompressionCodec::Zstd,
            Self::Brotli => CompressionCodec::Brotli,
            Self::Lz4Raw => CompressionCodec::Lz4Raw,
        }
    }

    fn compress(self, raw: &[u8]) -> Vec<u8> {
        match self {
            Self::Uncompressed => raw.to_vec(),
            Self::Snappy => snap::raw::Encoder::new().compress_vec(raw).unwrap(),
            Self::Gzip => {
                let mut enc =
                    flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
                enc.write_all(raw).unwrap();
                enc.finish().unwrap()
            }
            Self::Zstd => {
                ruzstd::encoding::compress_to_vec(raw, ruzstd::encoding::CompressionLevel::Fastest)
            }
            Self::Brotli => {
                let mut out = Vec::new();
                {
                    let mut w = brotli::CompressorWriter::new(&mut out, 4096, 1, 20);
                    w.write_all(raw).unwrap();
                }
                out
            }
            Self::Lz4Raw => lz4_flex::block::compress(raw),
        }
    }
}

#[derive(Arbitrary, Debug, Clone, Copy)]
enum EncMode {
    Plain,
    RleDict,
    RleDictThenPlain,
    DeltaBinaryPacked,
    DeltaLengthByteArray,
    DeltaByteArray,
    ByteStreamSplit,
    RleBool,
}

#[derive(Arbitrary, Debug, Clone, Copy)]
enum PhysChoice {
    Bool,
    I32,
    I64,
    I96,
    F32,
    F64,
    ByteArray,
    Flba(u8),
}

#[derive(Arbitrary, Debug)]
struct Input {
    codec: CodecChoice,
    enc: EncMode,
    phys: PhysChoice,
    v2: bool,
    v2_compressed: bool,
    optional: bool,
    underreport_uncomp: bool,
    budget_kib: u8,
    corrupt: Option<(u16, u8)>,
    null_mask: Vec<bool>,
    dict_indices: Vec<u8>,
    raw_i32: Vec<i32>,
    raw_i64: Vec<i64>,
    raw_bytes: Vec<Vec<u8>>,
}

/// Encode RLE/bit-packed hybrid with arbitrary `bit_width` (`0..=8`), mixing RLE and bit-packed
/// runs to exercise both fast paths in `RleRuns`.
fn encode_rle_hybrid(values: &[u32], bit_width: u8) -> Vec<u8> {
    let mut out = Vec::new();
    if bit_width == 0 {
        // RLE run of zeros covering all values.
        if !values.is_empty() {
            encode_uleb128((values.len() as u64) << 1, &mut out);
        }
        return out;
    }
    let bw = usize::from(bit_width);
    let mut i = 0;
    while i < values.len() {
        // Check for a run of >= 8 identical values -> emit RLE run.
        let v = values[i];
        let mut run = 1;
        while i + run < values.len() && values[i + run] == v {
            run += 1;
        }
        if run >= 8 {
            encode_uleb128((run as u64) << 1, &mut out);
            out.push(v as u8);
            i += run;
        } else {
            // Emit bit-packed group(s) of 8 values.
            let mut end = (i + 8).min(values.len());
            while end < values.len() && end - i < 64 {
                let nv = values[end];
                let mut nr = 1;
                while end + nr < values.len() && values[end + nr] == nv && nr < 8 {
                    nr += 1;
                }
                if nr >= 8 {
                    break;
                }
                end = (end + 8).min(values.len());
            }
            let count = end - i;
            let groups = count.div_ceil(8);
            encode_uleb128(((groups as u64) << 1) | 1, &mut out);
            let mut bit_buf = 0u64;
            let mut bit_cnt = 0usize;
            for j in 0..(groups * 8) {
                let val = if i + j < values.len() {
                    u64::from(values[i + j]) & ((1u64 << bw) - 1)
                } else {
                    0
                };
                bit_buf |= val << bit_cnt;
                bit_cnt += bw;
                while bit_cnt >= 8 {
                    out.push(bit_buf as u8);
                    bit_buf >>= 8;
                    bit_cnt -= 8;
                }
            }
            if bit_cnt > 0 {
                out.push(bit_buf as u8);
            }
            i += count;
        }
    }
    out
}

fn encode_delta_binary_packed(values: &[i64]) -> Vec<u8> {
    let mut out = Vec::new();
    const BLOCK_SIZE: usize = 128;
    const MINIBLOCKS: usize = 4;
    const PER_MINI: usize = BLOCK_SIZE / MINIBLOCKS;

    encode_uleb128(BLOCK_SIZE as u64, &mut out);
    encode_uleb128(MINIBLOCKS as u64, &mut out);
    encode_uleb128(values.len() as u64, &mut out);
    encode_zigzag_i64(values.first().copied().unwrap_or(0), &mut out);

    if values.len() <= 1 {
        return out;
    }
    let deltas: Vec<i64> = values
        .windows(2)
        .map(|w| w[1].wrapping_sub(w[0]))
        .collect();
    for block in deltas.chunks(BLOCK_SIZE) {
        let min_delta = block.iter().copied().min().unwrap_or(0);
        encode_zigzag_i64(min_delta, &mut out);
        let adjusted: Vec<u64> = block
            .iter()
            .map(|&d| d.wrapping_sub(min_delta) as u64)
            .collect();
        let mut widths = [0u8; MINIBLOCKS];
        for (m, mini) in adjusted.chunks(PER_MINI).enumerate() {
            let max_v = mini.iter().copied().max().unwrap_or(0);
            widths[m] = (64 - max_v.leading_zeros()) as u8;
        }
        out.extend_from_slice(&widths);
        for (m, mini) in adjusted.chunks(PER_MINI).enumerate() {
            let bw = usize::from(widths[m]);
            if bw == 0 {
                continue;
            }
            let mut bit_buf = 0u128;
            let mut bit_cnt = 0usize;
            for j in 0..PER_MINI {
                let v = mini.get(j).copied().unwrap_or(0) as u128;
                bit_buf |= v << bit_cnt;
                bit_cnt += bw;
                while bit_cnt >= 8 {
                    out.push(bit_buf as u8);
                    bit_buf >>= 8;
                    bit_cnt -= 8;
                }
            }
            if bit_cnt > 0 {
                out.push(bit_buf as u8);
            }
        }
    }
    out
}

fn encode_byte_stream_split(raw: &[u8], elem_size: usize) -> Vec<u8> {
    let n = raw.len() / elem_size;
    let mut out = vec![0u8; raw.len()];
    for i in 0..n {
        for b in 0..elem_size {
            out[b * n + i] = raw[i * elem_size + b];
        }
    }
    out
}

#[derive(Debug, PartialEq)]
enum Expected {
    Bool(Vec<bool>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    I96(Vec<[u8; 12]>),
    F32(Vec<u32>),
    F64(Vec<u64>),
    ByteArray(Vec<Vec<u8>>),
    Flba(usize, Vec<u8>),
}

impl Expected {
    fn plain_bytes(&self) -> Vec<u8> {
        match self {
            Self::Bool(v) => {
                let mut out = vec![0u8; v.len().div_ceil(8)];
                for (i, &b) in v.iter().enumerate() {
                    if b {
                        out[i / 8] |= 1 << (i % 8);
                    }
                }
                out
            }
            Self::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::I96(v) => v.iter().flat_map(|x| *x).collect(),
            Self::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::ByteArray(v) => {
                let mut out = Vec::new();
                for b in v {
                    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                    out.extend_from_slice(b);
                }
                out
            }
            Self::Flba(_, data) => data.clone(),
        }
    }

    fn assert_matches(&self, got: &TypedValues) {
        match (self, got) {
            (Self::Bool(e), TypedValues::Boolean(g)) => assert_eq!(e, g),
            (Self::I32(e), TypedValues::Int32(g)) => assert_eq!(e, g),
            (Self::I64(e), TypedValues::Int64(g)) => assert_eq!(e, g),
            (Self::I96(e), TypedValues::Int96(g)) => assert_eq!(e, g),
            (Self::F32(e), TypedValues::Float(g)) => {
                let gb: Vec<u32> = g.iter().map(|x| x.to_bits()).collect();
                assert_eq!(e, &gb);
            }
            (Self::F64(e), TypedValues::Double(g)) => {
                let gb: Vec<u64> = g.iter().map(|x| x.to_bits()).collect();
                assert_eq!(e, &gb);
            }
            (Self::ByteArray(e), TypedValues::ByteArray(g)) => {
                let got_vec: Vec<Vec<u8>> = g.iter().map(|s| s.to_vec()).collect();
                assert_eq!(e, &got_vec);
            }
            (Self::Flba(el, ed), TypedValues::ByteArray(g)) => {
                assert_eq!(g.data(), ed.as_slice());
                for item in g.iter() {
                    assert_eq!(item.len(), *el);
                }
            }
            (e, g) => panic!("type mismatch: expected {e:?}, got {g:?}"),
        }
    }
}

fuzz_target!(|input: Input| {
    if input.null_mask.is_empty() {
        return;
    }
    let n_rows = input.null_mask.len().min(256);
    let present: Vec<bool> = if input.optional {
        input.null_mask[..n_rows].to_vec()
    } else {
        vec![true; n_rows]
    };
    let non_null = present.iter().filter(|&&p| p).count();
    let num_nulls = n_rows - non_null;

    let (pt, type_len) = match input.phys {
        PhysChoice::Bool => (PhysicalType::Boolean, None),
        PhysChoice::I32 => (PhysicalType::Int32, None),
        PhysChoice::I64 => (PhysicalType::Int64, None),
        PhysChoice::I96 => (PhysicalType::Int96, None),
        PhysChoice::F32 => (PhysicalType::Float, None),
        PhysChoice::F64 => (PhysicalType::Double, None),
        PhysChoice::ByteArray => (PhysicalType::ByteArray, None),
        PhysChoice::Flba(w) => (PhysicalType::FixedLenByteArray, Some(i32::from((w % 16) + 1))),
    };

    // Normalize encoding to one valid for `pt`.
    let enc_mode = match (input.enc, pt) {
        (EncMode::RleBool, PhysicalType::Boolean) => EncMode::RleBool,
        (EncMode::DeltaBinaryPacked, PhysicalType::Int32 | PhysicalType::Int64) => {
            EncMode::DeltaBinaryPacked
        }
        (EncMode::DeltaLengthByteArray, PhysicalType::ByteArray) => EncMode::DeltaLengthByteArray,
        (EncMode::DeltaByteArray, PhysicalType::ByteArray) => EncMode::DeltaByteArray,
        (
            EncMode::ByteStreamSplit,
            PhysicalType::Int32
            | PhysicalType::Int64
            | PhysicalType::Float
            | PhysicalType::Double
            | PhysicalType::FixedLenByteArray,
        ) => EncMode::ByteStreamSplit,
        (EncMode::RleDict, PhysicalType::Boolean) => EncMode::Plain,
        (EncMode::RleDictThenPlain, PhysicalType::Boolean) => EncMode::Plain,
        (EncMode::RleDict, _) => EncMode::RleDict,
        (EncMode::RleDictThenPlain, _) => EncMode::RleDictThenPlain,
        _ => EncMode::Plain,
    };

    // Build dictionary & values.
    let dict_size = (input.dict_indices.first().copied().unwrap_or(1) as usize % 32) + 1;
    let make_val = |idx: usize| -> (i32, i64, Vec<u8>) {
        let a = input.raw_i32.get(idx % input.raw_i32.len().max(1)).copied().unwrap_or(idx as i32);
        let b = input.raw_i64.get(idx % input.raw_i64.len().max(1)).copied().unwrap_or(idx as i64);
        let s = input
            .raw_bytes
            .get(idx % input.raw_bytes.len().max(1))
            .map(|v| v[..v.len().min(32)].to_vec())
            .unwrap_or_else(|| vec![idx as u8]);
        (a, b, s)
    };

    let build_expected = |indices: &[usize]| -> Expected {
        match pt {
            PhysicalType::Boolean => {
                Expected::Bool(indices.iter().map(|&i| (make_val(i).0 & 1) != 0).collect())
            }
            PhysicalType::Int32 => Expected::I32(indices.iter().map(|&i| make_val(i).0).collect()),
            PhysicalType::Int64 => Expected::I64(indices.iter().map(|&i| make_val(i).1).collect()),
            PhysicalType::Int96 => Expected::I96(
                indices
                    .iter()
                    .map(|&i| {
                        let (a, b, _) = make_val(i);
                        let mut out = [0u8; 12];
                        out[..4].copy_from_slice(&a.to_le_bytes());
                        out[4..12].copy_from_slice(&b.to_le_bytes());
                        out
                    })
                    .collect(),
            ),
            PhysicalType::Float => Expected::F32(
                indices
                    .iter()
                    .map(|&i| (make_val(i).0 as f32 * 0.25).to_bits())
                    .collect(),
            ),
            PhysicalType::Double => Expected::F64(
                indices
                    .iter()
                    .map(|&i| (make_val(i).1 as f64 * 0.125).to_bits())
                    .collect(),
            ),
            PhysicalType::ByteArray => {
                Expected::ByteArray(indices.iter().map(|&i| make_val(i).2).collect())
            }
            PhysicalType::FixedLenByteArray => {
                let w = type_len.unwrap() as usize;
                let mut data = Vec::with_capacity(indices.len() * w);
                for &i in indices {
                    let (_, b, _) = make_val(i);
                    let bytes = b.to_le_bytes();
                    for k in 0..w {
                        data.push(bytes[k % 8].wrapping_add(k as u8));
                    }
                }
                Expected::Flba(w, data)
            }
            _ => unreachable!(),
        }
    };

    let mut pages_bytes = Vec::new();
    let mut total_uncomp = 0usize;
    let expected: Expected;
    let chunk_enc: Encoding;

    match enc_mode {
        EncMode::RleDict | EncMode::RleDictThenPlain => {
            chunk_enc = Encoding::RleDictionary;
            let dict_slots: Vec<usize> = (0..dict_size).collect();
            let dict_exp = build_expected(&dict_slots);
            let dict_raw = dict_exp.plain_bytes();
            let dict_comp = input.codec.compress(&dict_raw);
            let dict_page = wrap_dict_page(dict_raw.len(), &dict_comp, dict_size, Encoding::Plain);
            total_uncomp += dict_raw.len();
            pages_bytes.extend_from_slice(&dict_page);

            let bw = if dict_size <= 1 {
                0u8
            } else {
                (usize::BITS - (dict_size - 1).leading_zeros()) as u8
            };

            let all_idx: Vec<usize> = (0..non_null)
                .map(|k| {
                    input
                        .dict_indices
                        .get(k % input.dict_indices.len().max(1))
                        .copied()
                        .unwrap_or(k as u8) as usize
                        % dict_size
                })
                .collect();
            expected = build_expected(&all_idx);

            let split_row = if matches!(enc_mode, EncMode::RleDictThenPlain) && n_rows >= 2 {
                n_rows / 2
            } else {
                n_rows
            };

            // Page 1: RLE_DICTIONARY
            let p1_present = &present[..split_row];
            let p1_non_null = p1_present.iter().filter(|&&p| p).count();
            let p1_nulls = split_row - p1_non_null;
            let p1_idx: Vec<u32> = all_idx[..p1_non_null].iter().map(|&x| x as u32).collect();
            let mut val_bytes = vec![bw];
            val_bytes.extend_from_slice(&encode_rle_hybrid(&p1_idx, bw));

            let def_raw = if input.optional {
                encode_rle_bits(p1_present)
            } else {
                Vec::new()
            };
            if input.v2 {
                let v_comp = if input.v2_compressed {
                    input.codec.compress(&val_bytes)
                } else {
                    val_bytes.clone()
                };
                let page = wrap_data_page_v2(
                    split_row,
                    p1_nulls,
                    split_row,
                    Encoding::RleDictionary,
                    &def_raw,
                    &v_comp,
                    val_bytes.len(),
                    input.v2_compressed,
                );
                total_uncomp += def_raw.len() + val_bytes.len();
                pages_bytes.extend_from_slice(&page);
            } else {
                let mut payload = Vec::new();
                if input.optional {
                    payload.extend_from_slice(&(def_raw.len() as u32).to_le_bytes());
                    payload.extend_from_slice(&def_raw);
                }
                payload.extend_from_slice(&val_bytes);
                let comp = input.codec.compress(&payload);
                let (page, ulen, _) =
                    wrap_data_page_v1(payload.len(), &comp, split_row, Encoding::RleDictionary);
                total_uncomp += ulen;
                pages_bytes.extend_from_slice(&page);
            }

            // Optional Page 2: PLAIN fallback!
            if split_row < n_rows {
                let p2_present = &present[split_row..];
                let p2_rows = p2_present.len();
                let p2_nulls = p2_present.iter().filter(|&&p| !p).count();
                let p2_exp = build_expected(&all_idx[p1_non_null..]);
                let p2_vals = p2_exp.plain_bytes();
                let def2 = if input.optional {
                    encode_rle_bits(p2_present)
                } else {
                    Vec::new()
                };
                if input.v2 {
                    let v_comp = if input.v2_compressed {
                        input.codec.compress(&p2_vals)
                    } else {
                        p2_vals.clone()
                    };
                    let page = wrap_data_page_v2(
                        p2_rows,
                        p2_nulls,
                        p2_rows,
                        Encoding::Plain,
                        &def2,
                        &v_comp,
                        p2_vals.len(),
                        input.v2_compressed,
                    );
                    total_uncomp += def2.len() + p2_vals.len();
                    pages_bytes.extend_from_slice(&page);
                } else {
                    let mut payload = Vec::new();
                    if input.optional {
                        payload.extend_from_slice(&(def2.len() as u32).to_le_bytes());
                        payload.extend_from_slice(&def2);
                    }
                    payload.extend_from_slice(&p2_vals);
                    let comp = input.codec.compress(&payload);
                    let (page, ulen, _) =
                        wrap_data_page_v1(payload.len(), &comp, p2_rows, Encoding::Plain);
                    total_uncomp += ulen;
                    pages_bytes.extend_from_slice(&page);
                }
            }
        }
        _ => {
            let indices: Vec<usize> = (0..non_null).collect();
            expected = build_expected(&indices);
            let (enc, val_bytes) = match enc_mode {
                EncMode::Plain => (Encoding::Plain, expected.plain_bytes()),
                EncMode::RleBool => {
                    let Expected::Bool(ref bs) = expected else {
                        unreachable!()
                    };
                    let rle = encode_rle_bits(bs);
                    let mut out = Vec::with_capacity(4 + rle.len());
                    out.extend_from_slice(&(rle.len() as u32).to_le_bytes());
                    out.extend_from_slice(&rle);
                    (Encoding::Rle, out)
                }
                EncMode::DeltaBinaryPacked => {
                    let vals: Vec<i64> = match &expected {
                        Expected::I32(v) => v.iter().map(|&x| i64::from(x)).collect(),
                        Expected::I64(v) => v.clone(),
                        _ => unreachable!(),
                    };
                    (Encoding::DeltaBinaryPacked, encode_delta_binary_packed(&vals))
                }
                EncMode::DeltaLengthByteArray => {
                    let Expected::ByteArray(ref v) = expected else {
                        unreachable!()
                    };
                    let lens: Vec<i64> = v.iter().map(|s| s.len() as i64).collect();
                    let mut out = encode_delta_binary_packed(&lens);
                    for s in v {
                        out.extend_from_slice(s);
                    }
                    (Encoding::DeltaLengthByteArray, out)
                }
                EncMode::DeltaByteArray => {
                    let Expected::ByteArray(ref v) = expected else {
                        unreachable!()
                    };
                    let mut prefixes = Vec::with_capacity(v.len());
                    let mut suffix_lens = Vec::with_capacity(v.len());
                    let mut suffixes = Vec::new();
                    let mut prev: &[u8] = &[];
                    for s in v {
                        let p = prev
                            .iter()
                            .zip(s.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        prefixes.push(p as i64);
                        suffix_lens.push((s.len() - p) as i64);
                        suffixes.extend_from_slice(&s[p..]);
                        prev = s;
                    }
                    let mut out = encode_delta_binary_packed(&prefixes);
                    out.extend_from_slice(&encode_delta_binary_packed(&suffix_lens));
                    out.extend_from_slice(&suffixes);
                    (Encoding::DeltaByteArray, out)
                }
                EncMode::ByteStreamSplit => {
                    let elem = match pt {
                        PhysicalType::Int32 | PhysicalType::Float => 4,
                        PhysicalType::Int64 | PhysicalType::Double => 8,
                        PhysicalType::FixedLenByteArray => type_len.unwrap() as usize,
                        _ => unreachable!(),
                    };
                    (
                        Encoding::ByteStreamSplit,
                        encode_byte_stream_split(&expected.plain_bytes(), elem),
                    )
                }
                EncMode::RleDict | EncMode::RleDictThenPlain => unreachable!(),
            };
            chunk_enc = enc;
            let def_raw = if input.optional {
                encode_rle_bits(&present)
            } else {
                Vec::new()
            };
            if input.v2 {
                let v_comp = if input.v2_compressed {
                    input.codec.compress(&val_bytes)
                } else {
                    val_bytes.clone()
                };
                let page = wrap_data_page_v2(
                    n_rows,
                    num_nulls,
                    n_rows,
                    enc,
                    &def_raw,
                    &v_comp,
                    val_bytes.len(),
                    input.v2_compressed,
                );
                total_uncomp += def_raw.len() + val_bytes.len();
                pages_bytes.extend_from_slice(&page);
            } else {
                let mut payload = Vec::new();
                if input.optional {
                    payload.extend_from_slice(&(def_raw.len() as u32).to_le_bytes());
                    payload.extend_from_slice(&def_raw);
                }
                payload.extend_from_slice(&val_bytes);
                let comp = input.codec.compress(&payload);
                let (page, ulen, _) = wrap_data_page_v1(payload.len(), &comp, n_rows, enc);
                total_uncomp += ulen;
                pages_bytes.extend_from_slice(&page);
            }
        }
    }

    let declared_uncomp = if input.underreport_uncomp {
        // Under-report total_uncompressed_size to exercise `Admission::charge_plain_excess`!
        total_uncomp / 4
    } else {
        total_uncomp
    };

    let build_file = |chunk_bytes: &[u8]| -> Vec<u8> {
        let mut b = ParquetFixtureBuilder::new();
        let off = b.write_page_bytes(chunk_bytes);
        b.set_schema(vec![
            FixtureSchema::group("root", Repetition::Required, 1),
            FixtureSchema::typed_leaf(
                "c",
                pt,
                if input.optional {
                    Repetition::Optional
                } else {
                    Repetition::Required
                },
                type_len,
                None,
                FixtureLogicalType::None,
            ),
        ]);
        b.push_row_group(
            off as usize,
            n_rows as i64,
            declared_uncomp as i64,
            vec![FixtureChunk {
                pt,
                path: vec!["c".into()],
                codec: input.codec.to_parquet(),
                encoding: chunk_enc,
                offset: off,
                uncomp: declared_uncomp,
                comp: chunk_bytes.len(),
                num_values: n_rows,
                min_value: None,
                max_value: None,
                null_count: Some(num_nulls as i64),
            }],
        );
        b.finish().0
    };

    // 1. Clean decode MUST succeed and match expected values + null mask bit-for-bit!
    let clean_file = build_file(&pages_bytes);
    let pf = ParquetFile::from_slice(&clean_file).expect("clean fixture must open");
    let plan = pf.plan(0, &[0]).expect("clean fixture must plan");
    let admitted = plan.admit(&Unbounded).expect("unbounded admit");
    let bufs: Vec<Vec<u8>> = admitted
        .ranges()
        .map(|r| clean_file[r.start() as usize..r.end() as usize].to_vec())
        .collect();
    let slices: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
    let mut rg = admitted
        .decode(&slices, &DecodeOptions::default())
        .expect("clean fixture must decode");
    let col = rg.take_required(0).unwrap();
    assert_decoded_invariants(&pf.metadata().leaves()[0], &col, n_rows as u64);
    expected.assert_matches(col.values());
    if input.optional {
        let defs = col.levels().def_levels().unwrap();
        let got_present: Vec<bool> = defs.iter().map(|&d| d == 1).collect();
        assert_eq!(got_present, present, "null mask mismatch");
    }

    // 2. Also test with a tight BoundedPool (exercises charge_plain_excess under budget pressure).
    let pool = BoundedPool::new(u64::from(input.budget_kib) * 1024 + 512);
    if let Ok(adm) = pf.plan(0, &[0]).unwrap().admit(&pool) {
        if let Ok(mut rg) = adm.decode(&slices, &DecodeOptions::default()) {
            let col = rg.take_required(0).unwrap();
            assert_decoded_invariants(&pf.metadata().leaves()[0], &col, n_rows as u64);
            expected.assert_matches(col.values());
        }
    }

    // 3. Single-byte corruption in the page stream: must never panic and any Ok must satisfy invariants.
    if let Some((at, xor)) = input.corrupt {
        if !pages_bytes.is_empty() && xor != 0 {
            let mut mutated = pages_bytes;
            let idx = usize::from(at) % mutated.len();
            mutated[idx] ^= xor;
            let mut_file = build_file(&mutated);
            if let Ok(pf) = ParquetFile::from_slice(&mut_file) {
                if let Ok(mut rg) = pf.decode_slice(0, &[0], &mut_file, &DecodeOptions::default()) {
                    if let Ok(col) = rg.take_required(0) {
                        assert_decoded_invariants(&pf.metadata().leaves()[0], &col, n_rows as u64);
                    }
                }
            }
        }
    }
});
