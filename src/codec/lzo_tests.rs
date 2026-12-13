use super::{lzo_hadoop_decompress, lzo1x_block};
use lzokay_native::compress;

fn frame(blocks: &[&[u8]]) -> Vec<u8> {
    let len: usize = blocks.iter().map(|block| block.len()).sum();
    let mut out = (len as u32).to_be_bytes().to_vec();
    for block in blocks {
        let encoded = compress(block).unwrap();
        if !encoded.is_empty() {
            out.extend_from_slice(&(encoded.len() as u32).to_be_bytes());
            out.extend(encoded);
        }
    }
    out
}

#[test]
fn reference_compressor_roundtrip() {
    let mut state = 0xabad_1deau32;
    let random: Vec<u8> = (0..128 * 1024)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect();
    let structured: Vec<u8> = (0..32_768i32)
        .flat_map(|i| (i / 19).to_le_bytes())
        .collect();
    let repeated = vec![0x55; 128 * 1024];
    for data in (0..=32)
        .map(|i| &random[..i])
        .chain([&random[..], &structured, &repeated])
    {
        let compressed = frame(&[data]);
        let n = data.len();
        assert_eq!(lzo_hadoop_decompress(&compressed, n, n).unwrap(), data);
        if n > 0 {
            assert!(lzo_hadoop_decompress(&compressed, n - 1, n).is_err());
            assert!(lzo_hadoop_decompress(&compressed, n, n - 1).is_err());
        }
        assert!(lzo_hadoop_decompress(&compressed, n + 1, n + 1).is_err());
    }
    let mut compressed = frame(&[&structured, &random]);
    compressed.extend(frame(&[&repeated, &random[..1]]));
    let expected = [structured.as_slice(), &random, &repeated, &random[..1]].concat();
    assert_eq!(
        lzo_hadoop_decompress(&compressed, expected.len(), expected.len()).unwrap(),
        expected
    );
}

#[test]
fn short_matches_depend_on_preceding_literals() {
    // An initial literal, M1 with one trailing literal, M2 (distance 2).
    let block = [18, b'a', 1, 0, b'b', 100, 0, 17, 0, 0];
    let mut dst = [0; 8];
    assert_eq!(lzo1x_block(&block, &mut dst).unwrap(), 8);
    assert_eq!(&dst, b"aaababab");

    // Long literal run, 3-byte match at distance 2049, M4 at distance 16385.
    let mut block = vec![0];
    block.extend([0; 64]);
    block.push(47); // 18 + 64 * 255 + 47 = 16385
    let mut expected: Vec<u8> = (0..16385).map(|i| (i % 251) as u8).collect();
    block.extend_from_slice(&expected);
    block.extend([0, 0, 17, 4, 0, 17, 0, 0]);
    expected.extend_from_within(14336..14339);
    expected.extend_from_within(3..6);
    let mut dst = vec![0; expected.len()];
    assert_eq!(lzo1x_block(&block, &mut dst).unwrap(), expected.len());
    assert_eq!(dst, expected);
}

#[test]
fn rejects_invalid_blocks_and_frames() {
    assert_eq!(lzo1x_block(&[17, 0, 0], &mut []).unwrap(), 0);
    for block in [
        &[18, 7][..],
        &[18, 7, 17, 0],
        &[18, 7, 17, 0, 0, 0],
        &[18, 7, 64, 1],
        &[18, 7, 18, 0, 0],
    ] {
        assert!(lzo1x_block(block, &mut [0; 8]).is_err());
    }
    let mut huge_run = vec![0; (u32::MAX / 255) as usize + 1];
    huge_run.push(1);
    assert!(
        lzo1x_block(&huge_run, &mut [])
            .unwrap_err()
            .to_string()
            .contains("overflow")
    );

    let good = frame(&[b"one", b"two"]);
    for cut in 0..good.len() {
        assert!(lzo_hadoop_decompress(&good[..cut], 6, 6).is_err());
    }
    for i in [0, 4] {
        let mut oversized = good.clone();
        oversized[i..i + 4].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(lzo_hadoop_decompress(&oversized, 6, 6).is_err());
    }
    let mut terminated = good.clone();
    terminated.extend_from_slice(&[0; 4]);
    assert_eq!(lzo_hadoop_decompress(&terminated, 6, 6).unwrap(), b"onetwo");
    assert_eq!(
        lzo_hadoop_decompress(&[0; 4], 0, 0).unwrap(),
        Vec::<u8>::new()
    );
    for trailer in [
        &[0u8][..],
        &[0, 0, 0],
        &[0, 0, 0, 1],
        &[0, 0, 0, 0, 0],
        &[0, 0, 0, 0, 0, 0, 0, 0],
    ] {
        let mut trailing = good.clone();
        trailing.extend_from_slice(trailer);
        assert!(lzo_hadoop_decompress(&trailing, 6, 6).is_err());
    }
}

#[test]
fn each_sub_block_starts_with_an_empty_dictionary_and_uses_only_frame_space() {
    let mut compressed = frame(&[b"abcd"]);
    compressed[..4].copy_from_slice(&8u32.to_be_bytes());
    // One literal then M3, length 3, distance 2. The match would cross the boundary.
    compressed.extend([0, 0, 0, 8, 18, b'x', 33, 4, 0, 17, 0, 0]);
    assert!(lzo_hadoop_decompress(&compressed, 8, 8).is_err());

    let mut compressed = frame(&[b"abc", b"def"]);
    compressed[..4].copy_from_slice(&5u32.to_be_bytes());
    compressed.extend(frame(&[b"xx"]));
    assert!(lzo_hadoop_decompress(&compressed, 7, 7).is_err());
}
