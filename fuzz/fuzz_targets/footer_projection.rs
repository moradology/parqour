//! Footer open and row-group projection over arbitrary bytes.
//!
//! - Slice-open and exact-range-open must agree on the same input.
//! - Every range requested from the fetch callback or produced by projection lies within the
//!   file length.
//! - A short or oversized fetch response must be rejected.
#![no_main]

use std::future::ready;

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use mini_parquet::{
    ByteRange, FileMetaData, PARQUET_MAGIC, ParquetError, ParquetFile, parse_footer_with_fetch,
    plan_row_group_leaves,
};
use mini_parquet_fuzz::{assert_decoded_invariants, block_on};

#[derive(Arbitrary, Debug, Clone, Copy)]
enum ResponseMode {
    Exact,
    Short(u8),
    Oversized(u8),
    WholeFile,
    Empty,
}

#[derive(Debug)]
struct Input {
    suffix_len: u32,
    mode: ResponseMode,
    bytes: Vec<u8>,
}

// Seed layout: `suffix_len` (u32 LE) | `mode` (u32 discriminant + payload) | raw file bytes.
// `Vec<u8>`'s derived take-rest reads per-element continuation flags, so take the raw rest.
impl<'a> Arbitrary<'a> for Input {
    fn arbitrary(u: &mut arbitrary::Unstructured<'a>) -> arbitrary::Result<Self> {
        Ok(Self {
            suffix_len: u.arbitrary()?,
            mode: u.arbitrary()?,
            bytes: u.bytes(u.len())?.to_vec(),
        })
    }

    fn arbitrary_take_rest(mut u: arbitrary::Unstructured<'a>) -> arbitrary::Result<Self> {
        Self::arbitrary(&mut u)
    }
}

fn respond(bytes: &[u8], range: ByteRange, mode: ResponseMode) -> Vec<u8> {
    let file_len = bytes.len() as u64;
    assert!(range.start <= range.end, "inverted fetch range {range:?}");
    assert!(
        range.end <= file_len,
        "fetch range {range:?} past EOF {file_len}"
    );
    let exact = range.slice(bytes).expect("checked range").to_vec();
    match mode {
        ResponseMode::Exact => exact,
        ResponseMode::Short(n) => {
            let keep = exact.len().saturating_sub(1 + n as usize);
            exact[..keep].to_vec()
        }
        ResponseMode::Oversized(n) => {
            let mut v = exact;
            v.extend(std::iter::repeat_n(0xAB, 1 + n as usize));
            v
        }
        ResponseMode::WholeFile => bytes.to_vec(),
        ResponseMode::Empty => Vec::new(),
    }
}

fn same_metadata(a: &FileMetaData, b: &FileMetaData) -> bool {
    a.version == b.version
        && a.num_rows == b.num_rows
        && a.key_value_metadata == b.key_value_metadata
        && format!("{:?}", a.schema) == format!("{:?}", b.schema)
        && format!("{:?}", a.leaves) == format!("{:?}", b.leaves)
        && format!("{:?}", a.row_groups) == format!("{:?}", b.row_groups)
        && format!("{:?}", a.column_orders) == format!("{:?}", b.column_orders)
}

fn check_projection(file: &ParquetFile, bytes: &[u8]) {
    let meta = file.metadata();
    let file_len = file.file_len();
    let paths: Vec<Vec<&str>> = meta
        .leaves
        .iter()
        .take(16)
        .map(|l| l.path.iter().map(String::as_str).collect())
        .collect();
    let path_refs: Vec<&[&str]> = paths.iter().map(Vec::as_slice).collect();
    let all_leaves: Vec<usize> = (0..meta.leaves.len().min(16)).collect();
    for rg in 0..file.num_row_groups().min(4) {
        if let Ok(planned) = plan_row_group_leaves(meta, rg, file_len, &all_leaves) {
            for p in &planned {
                assert!(p.end() <= file_len && p.offset <= p.end(), "planned {p:?}");
            }
        }
        let Ok(proj) = file.project_row_group(rg, &path_refs) else {
            continue;
        };
        for col in proj.columns() {
            let r = col.range();
            assert!(r.start <= r.end && r.end <= file_len, "projected {r:?}");
            let chunk = r.slice(bytes).expect("projected range within file");
            if let Ok(dc) = col.decode(chunk) {
                assert_decoded_invariants(col.leaf(), &dc, proj.num_rows());
            }
        }
    }
}

fuzz_target!(|input: Input| {
    let bytes = input.bytes.as_slice();
    let file_len = bytes.len() as u64;
    let suffix = (input.suffix_len as usize).min(bytes.len());
    let tail = &bytes[bytes.len() - suffix..];

    let slice_open = ParquetFile::from_slice(bytes);

    let mut requested: Vec<ByteRange> = Vec::new();
    let mut response_exact = true;
    let mut response_len_ok = true;
    let range_open = block_on(ParquetFile::open_with_fetch(
        tail,
        file_len,
        |range| {
            requested.push(range);
            let resp = respond(bytes, range, input.mode);
            response_exact = resp.as_slice() == range.slice(bytes).expect("checked range");
            response_len_ok = resp.len() as u64 == range.len();
            ready(Ok::<_, ParquetError>(resp))
        },
        |e| e,
    ));
    assert!(requested.len() <= 1, "at most one footer fetch");
    if !response_len_ok {
        assert!(
            range_open.is_err(),
            "accepted a short or oversized footer response"
        );
    }

    // A tail too short to hold the length + magic trailer is a caller error.
    if tail.len() < 8 {
        assert!(range_open.is_err() && requested.is_empty());
    }
    // Exact-range-open must agree with slice-open whenever the tail holds the trailer,
    // slice-open's extra leading-magic precondition holds, and the mock served exact bytes.
    let comparable =
        response_exact && tail.len() >= 8 && bytes.len() >= 12 && bytes[..4] == PARQUET_MAGIC[..];
    if comparable {
        match (&slice_open, &range_open) {
            (Ok(a), Ok(b)) => {
                assert_eq!(a.file_len(), b.file_len());
                assert!(
                    same_metadata(a.metadata(), b.metadata()),
                    "slice/range metadata differ"
                );
            }
            (Err(_), Err(_)) => {}
            (a, b) => panic!(
                "slice-open and range-open disagree: slice ok={} range ok={}",
                a.is_ok(),
                b.is_ok()
            ),
        }
    }

    // Library-level fetch path enforces the same response-length rule.
    let lib_meta = block_on(parse_footer_with_fetch(
        tail,
        file_len,
        |offset, length| {
            let range = ByteRange::from_offset_len(offset, length).expect("valid footer range");
            ready(Ok::<_, ParquetError>(respond(bytes, range, input.mode)))
        },
        |e| e,
    ));
    if let (Ok(a), Ok(b)) = (&lib_meta, &range_open) {
        assert!(same_metadata(a, b.metadata()));
    }
    if lib_meta.is_ok() != range_open.is_ok() {
        // Only `from_metadata`'s 12-byte floor can separate the two paths.
        assert!(file_len < 12);
    }

    if let Ok(file) = &slice_open {
        check_projection(file, bytes);
    }
});
