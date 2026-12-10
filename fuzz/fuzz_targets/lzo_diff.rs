//! Differential fuzzer for `mini-parquet`'s pure-Rust Hadoop LZO1X decoder against
//! `lzokay-native`.
//!
//! Mode 0: arbitrary raw LZO1X block wrapped in a single-block Hadoop frame and decoded via
//! `ParquetFile` (`FixedLenByteArray(expected_len)`, `CompressionCodec::Lzo`), compared
//! byte-for-byte and accept/reject against `lzokay_native::decompress_all_bounded`.
//!
//! Mode 1: structured multi-frame / multi-subblock Hadoop LZO stream compressed with
//! `lzokay_native::compress`, tested both unmutated (exact roundtrip) and with optional
//! single-byte corruption, truncation, or trailing bytes.
#![no_main]

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;
use mini_parquet::{
    CompressionCodec, DecodeOptions, Encoding, ParquetFile, PhysicalType, Repetition, TypedValues,
};
use mini_parquet_fuzz::fixture::{FixtureChunk, FixtureLogicalType, FixtureSchema, ParquetFixtureBuilder};
use mini_parquet_fuzz::pages::wrap_data_page_v1;

const MAX_EXPECTED: usize = 65_536;

fn decode_lzo_page(hadoop_payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let (page, uncomp, comp) =
        wrap_data_page_v1(expected_len, hadoop_payload, 1, Encoding::Plain);
    let mut b = ParquetFixtureBuilder::new();
    let off = b.write_page_bytes(&page);
    b.set_schema(vec![
        FixtureSchema::group("root", Repetition::Required, 1),
        FixtureSchema::typed_leaf(
            "x",
            PhysicalType::FixedLenByteArray,
            Repetition::Required,
            Some(expected_len as i32),
            None,
            FixtureLogicalType::None,
        ),
    ]);
    b.push_row_group(
        off as usize,
        1,
        uncomp as i64,
        vec![FixtureChunk {
            pt: PhysicalType::FixedLenByteArray,
            path: vec!["x".into()],
            codec: CompressionCodec::Lzo,
            encoding: Encoding::Plain,
            offset: off,
            uncomp,
            comp,
            num_values: 1,
            min_value: None,
            max_value: None,
            null_count: Some(0),
        }],
    );
    let (bytes, _) = b.finish();
    let file = ParquetFile::from_slice(&bytes).map_err(|e| format!("open: {e}"))?;
    let mut rg = file
        .decode_slice(0, &[0], &bytes, &DecodeOptions::default())
        .map_err(|e| format!("decode: {e}"))?;
    let col = rg.take_required(0).map_err(|e| format!("take: {e}"))?;
    match col.values() {
        TypedValues::ByteArray(buf) => {
            assert_eq!(buf.len(), 1);
            Ok(buf.data().to_vec())
        }
        other => panic!("unexpected typed values: {other:?}"),
    }
}

#[derive(Arbitrary, Debug)]
struct StructuredInput {
    frames: Vec<Vec<Vec<u8>>>,
    corrupt_at: Option<(u16, u8)>,
    truncate_by: u8,
    trailing: Vec<u8>,
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };

    if mode & 1 == 0 {
        // Mode 0: raw LZO1X block differential vs lzokay-native.
        if rest.len() < 2 {
            return;
        }
        let expected_len = (u16::from_le_bytes([rest[0], rest[1]]) as usize % MAX_EXPECTED) + 1;
        let block = &rest[2..];

        let mut framed = Vec::with_capacity(8 + block.len());
        framed.extend_from_slice(&(expected_len as u32).to_be_bytes());
        framed.extend_from_slice(&(block.len() as u32).to_be_bytes());
        framed.extend_from_slice(block);

        let ours = decode_lzo_page(&framed, expected_len);
        let mut cursor = std::io::Cursor::new(block);
        let theirs = lzokay_native::decompress_bounded(&mut cursor, expected_len);
        let consumed_all = cursor.position() as usize == block.len();

        match (ours, theirs) {
            (Ok(got), Ok(want)) => {
                assert!(
                    consumed_all,
                    "mini-parquet LZO accepted block with trailing bytes after EOF: pos={} len={} block={block:?}",
                    cursor.position(),
                    block.len()
                );
                assert_eq!(
                    got.len(),
                    want.len(),
                    "LZO decoded length mismatch: ours={} lzokay={} (block={block:?})",
                    got.len(),
                    want.len()
                );
                assert_eq!(got, want, "LZO decoded bytes mismatch (block={block:?})");
            }
            (Ok(got), Err(e)) => {
                panic!(
                    "mini-parquet LZO accepted ({} bytes) input that lzokay-native rejected ({e:?}): expected={expected_len}, block={block:?}",
                    got.len()
                );
            }
            (Err(e), Ok(want))
                if want.len() == expected_len
                    && consumed_all
                    && block.ends_with(&[17, 0, 0]) =>
            {
                panic!(
                    "mini-parquet LZO rejected ({e}) strict-EOF input that lzokay-native decoded to exact expected_len={expected_len}: block={block:?}"
                );
            }
            (Err(_), Ok(_)) | (Err(_), Err(_)) => {}
        }
    } else {
        // Mode 1: multi-frame / multi-subblock Hadoop LZO stream.
        let mut u = Unstructured::new(rest);
        let Ok(input) = StructuredInput::arbitrary(&mut u) else {
            return;
        };
        let mut expected = Vec::new();
        let mut framed = Vec::new();

        for frame_blocks in input.frames.iter().take(4) {
            let mut frame_raw_len = 0usize;
            let mut subblocks = Vec::new();
            for raw in frame_blocks.iter().take(4) {
                if raw.is_empty() || expected.len() + frame_raw_len + raw.len() > MAX_EXPECTED {
                    continue;
                }
                let Ok(comp) = lzokay_native::compress(raw) else {
                    continue;
                };
                if comp.is_empty() {
                    continue;
                }
                frame_raw_len += raw.len();
                expected.extend_from_slice(raw);
                subblocks.push(comp);
            }
            if frame_raw_len == 0 {
                continue;
            }
            framed.extend_from_slice(&(frame_raw_len as u32).to_be_bytes());
            for comp in subblocks {
                framed.extend_from_slice(&(comp.len() as u32).to_be_bytes());
                framed.extend_from_slice(&comp);
            }
        }
        if expected.is_empty() {
            return;
        }

        // First verify clean roundtrip.
        let got = decode_lzo_page(&framed, expected.len())
            .expect("clean multi-frame Hadoop LZO must decode");
        assert_eq!(got, expected, "clean multi-frame Hadoop LZO bytes mismatch");

        // Now apply adversarial mutation and check panic-freedom.
        let mut mutated = framed;
        if let Some((at, xor)) = input.corrupt_at {
            if !mutated.is_empty() && xor != 0 {
                let idx = usize::from(at) % mutated.len();
                mutated[idx] ^= xor;
            }
        }
        if input.truncate_by > 0 {
            let new_len = mutated.len().saturating_sub(usize::from(input.truncate_by));
            mutated.truncate(new_len);
        }
        if !input.trailing.is_empty() {
            mutated.extend_from_slice(&input.trailing[..input.trailing.len().min(16)]);
        }
        if let Ok(out) = decode_lzo_page(&mutated, expected.len()) {
            assert_eq!(out.len(), expected.len());
        }
    }
});
