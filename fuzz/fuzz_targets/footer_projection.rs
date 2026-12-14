//! Footer open and row-group projection over arbitrary bytes.
//!
//! - Slice-open and exact-range-open must agree on the same input.
//! - Every range requested from the fetch callback or produced by projection lies within the
//!   file length.
//! - A short or oversized fetch response must be rejected.
//! - The sans-IO `open` / `finish` path agrees with the callback path.
//! - Planned, admitted and decoded row groups satisfy the structural invariants.
#![no_main]

use std::future::ready;

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use parqour::{
    BoundedPool, ByteRange, DecodeOptions, ErrorKind, FileMetaData, Open, ParquetFile, ReadError,
};
use parqour_fuzz::{assert_decoded_invariants, block_on};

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
    assert!(
        range.start() <= range.end(),
        "inverted fetch range {range:?}"
    );
    assert!(
        range.end() <= file_len,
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
    a.version() == b.version()
        && a.num_rows() == b.num_rows()
        && a.key_value_metadata() == b.key_value_metadata()
        && format!("{:?}", a.schema()) == format!("{:?}", b.schema())
        && format!("{:?}", a.leaves()) == format!("{:?}", b.leaves())
        && format!("{:?}", a.row_groups()) == format!("{:?}", b.row_groups())
        && format!("{:?}", a.column_orders()) == format!("{:?}", b.column_orders())
}

fn check_row_groups(file: &ParquetFile, bytes: &[u8], pool_limit: u64) {
    let meta = file.metadata();
    let file_len = file.file_len();
    let leaves: Vec<usize> = (0..meta.leaves().len().min(16)).collect();
    let pool = BoundedPool::new(pool_limit);
    for rg in 0..file.num_row_groups().min(4) {
        let Ok(plan) = file.plan(rg, &leaves) else {
            continue;
        };
        for r in plan.ranges() {
            assert!(r.start() <= r.end() && r.end() <= file_len, "planned {r:?}");
        }
        let estimate = plan.memory_estimate();
        let num_rows = plan.num_rows();
        let admitted = match plan.admit(&pool) {
            Ok(admitted) => admitted,
            Err(e) => {
                assert_eq!(e.kind(), ErrorKind::LimitExceeded, "{e}");
                assert!(estimate > pool_limit);
                continue;
            }
        };
        assert_eq!(admitted.reserved_bytes(), estimate);
        let chunks: Vec<&[u8]> = admitted
            .ranges()
            .map(|r| r.slice(bytes).expect("planned range within file"))
            .collect();
        let leaf_ids: Vec<usize> = admitted.leaves().collect();
        if let Ok(decoded) = admitted.decode(&chunks, &DecodeOptions::default()) {
            assert!(pool.live_bytes() <= pool_limit);
            assert_eq!(decoded.num_rows(), num_rows);
            for leaf in leaf_ids {
                let dc = decoded.column(leaf).expect("decoded planned leaf");
                assert_decoded_invariants(&meta.leaves()[leaf], dc, num_rows);
            }
        }
        assert_eq!(pool.live_bytes(), 0, "reservation leaked");
        assert!(pool.peak_bytes() <= pool_limit);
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
    let range_open = block_on(ParquetFile::open_with(tail, file_len, |ranges| {
        assert_eq!(ranges.len(), 1);
        let range = ByteRange::try_from(ranges[0].clone()).expect("ordered range");
        requested.push(range);
        let resp = respond(bytes, range, input.mode);
        response_exact = resp.as_slice() == range.slice(bytes).expect("checked range");
        response_len_ok = resp.len() as u64 == range.len();
        ready(Ok::<_, ()>(vec![resp]))
    }));
    assert!(requested.len() <= 1, "at most one footer fetch");
    assert!(
        !matches!(range_open, Err(ReadError::Fetch(()))),
        "the mock fetch never fails"
    );
    if !response_len_ok {
        assert!(
            range_open.is_err(),
            "accepted a short or oversized footer response"
        );
    }

    // A tail too short to hold the length + magic trailer is rejected without fetching.
    if tail.len() < 8 {
        assert!(range_open.is_err() && requested.is_empty());
    }
    // Exact-range-open must agree with slice-open whenever the tail holds the trailer,
    // slice-open's extra leading-magic precondition holds, and the mock served exact bytes.
    let comparable =
        response_exact && tail.len() >= 8 && bytes.len() >= 12 && bytes[..4] == *b"PAR1";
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

    // The sans-IO state machine is the same path without the callback.
    let manual = ParquetFile::open(tail, file_len).and_then(|open| match open {
        Open::Ready(file) => {
            assert!(requested.is_empty());
            Ok(file)
        }
        Open::NeedFooter(req) => {
            assert_eq!(requested.first(), Some(&req.range()));
            req.finish(&respond(bytes, req.range(), input.mode))
        }
    });
    assert_eq!(manual.is_ok(), range_open.is_ok());
    if let (Ok(a), Ok(b)) = (&manual, &range_open) {
        assert!(same_metadata(a.metadata(), b.metadata()));
    }

    if let Ok(file) = &slice_open {
        check_row_groups(file, bytes, u64::from(input.suffix_len >> 8));
    }
});
