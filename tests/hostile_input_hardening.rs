//! Regression tests for hostile-input hardening (issue #2, findings 2 and 3).

use mini_parquet::{
    ByteRange, DecodedColumn, FooterParse, MAX_ROW_GROUPS, ParquetError, ParquetFile, TypedValues,
    decode_row_group_leaves_from_slice, parse_footer_from_tail, parse_footer_with_fetch,
};

const REPEATED: &[u8] = include_bytes!("fixtures/repeated_projection.parquet");
const LIST: &[&str] = &["values", "list", "element"];

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};
    let mut cx = Context::from_waker(Waker::noop());
    match pin!(fut).as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("in-memory future unexpectedly yielded Pending"),
    }
}

fn map_column(rep_levels: Vec<u16>, def_levels: Vec<u16>, values: &[&str]) -> DecodedColumn {
    DecodedColumn {
        max_def_level: 2,
        max_rep_level: 1,
        def_levels,
        rep_levels,
        values: TypedValues::ByteArray(values.iter().map(|v| v.as_bytes().to_vec()).collect()),
    }
}

// --- Finding 2: repeated-row cardinality -------------------------------------------------

#[test]
fn row_grouping_accepts_exact_row_count() {
    let col = map_column(vec![0, 1, 0, 0], vec![2, 2, 0, 2], &["a", "b", "c"]);
    let rows = col.into_row_grouped_strings_at(3, 2).unwrap();
    assert_eq!(
        rows,
        vec![
            vec![Some("a".to_string()), Some("b".to_string())],
            vec![],
            vec![Some("c".to_string())],
        ]
    );
}

#[test]
fn row_grouping_rejects_excessive_num_rows_without_allocating() {
    let col = map_column(vec![0, 1], vec![2, 2], &["a", "b"]);
    // Previously `Vec::with_capacity(usize::MAX)` -> capacity-overflow panic.
    let err = col.clone().into_row_grouped_strings_at(usize::MAX, 2);
    assert!(matches!(err, Err(ParquetError::Format(_))));
    // Previously padded silently with empty rows.
    let err = col.into_row_grouped_strings(2);
    assert!(matches!(err, Err(ParquetError::Format(_))));
}

#[test]
fn row_grouping_rejects_undersized_num_rows() {
    let col = map_column(vec![0, 0, 0], vec![2, 2, 2], &["a", "b", "c"]);
    assert!(matches!(
        col.into_row_grouped_strings_at(2, 2),
        Err(ParquetError::Format(_))
    ));
}

#[test]
fn row_grouping_rejects_inconsistent_levels() {
    // First entry continues a row that never started.
    let col = map_column(vec![1, 0], vec![2, 2], &["a", "b"]);
    assert!(col.into_row_grouped_strings_at(1, 2).is_err());
    // Rep/def level vectors disagree in length.
    let col = map_column(vec![0], vec![2, 2], &["a", "b"]);
    assert!(col.into_row_grouped_strings_at(1, 2).is_err());
}

fn repeated_meta_with_rows(num_rows: i64) -> mini_parquet::FileMetaData {
    let FooterParse::Complete(mut meta) =
        parse_footer_from_tail(REPEATED, REPEATED.len() as u64).unwrap()
    else {
        panic!("fixture contains a complete footer");
    };
    meta.row_groups[0].num_rows = num_rows;
    meta
}

#[test]
fn projected_repeated_leaf_must_match_row_group_rows() {
    // Fixture: 4 rows, list leaf has 5 level entries (rep_levels [0, 1, 0, 0, 0]).
    let ok = ParquetFile::from_slice(REPEATED).unwrap();
    let col = ok.project_row_group(0, &[LIST]).unwrap().columns()[0].clone();
    col.decode(col.range().slice(REPEATED).unwrap()).unwrap();

    for rows in [3, 5] {
        let file = ParquetFile::from_metadata(repeated_meta_with_rows(rows), REPEATED.len() as u64)
            .unwrap();
        let plan = file.project_row_group(0, &[LIST]).unwrap();
        let col = &plan.columns()[0];
        let err = col
            .decode(col.range().slice(REPEATED).unwrap())
            .unwrap_err();
        assert!(err.to_string().contains("repeated column"), "{rows}: {err}");
    }
}

#[test]
fn projected_repeated_leaf_rejects_num_values_below_num_rows() {
    // 5 level entries cannot encode 6 rows; reject at projection time.
    let file =
        ParquetFile::from_metadata(repeated_meta_with_rows(6), REPEATED.len() as u64).unwrap();
    let err = file.project_row_group(0, &[LIST]).unwrap_err();
    assert!(
        err.to_string().contains("less than row group num_rows"),
        "{err}"
    );
}

#[test]
fn batch_decode_rejects_repeated_row_mismatch() {
    for rows in [3, 5, 6] {
        let meta = repeated_meta_with_rows(rows);
        let leaf = meta.leaf_by_path(LIST).unwrap().leaf_index;
        assert!(
            decode_row_group_leaves_from_slice(&meta, 0, REPEATED, &[leaf]).is_err(),
            "num_rows {rows} must be rejected"
        );
    }
    let meta = repeated_meta_with_rows(4);
    let leaf = meta.leaf_by_path(LIST).unwrap().leaf_index;
    decode_row_group_leaves_from_slice(&meta, 0, REPEATED, &[leaf]).unwrap();
}

// --- Finding 3: fetch-callback response length -------------------------------------------

fn open_with_response(
    adjust: impl FnOnce(Vec<u8>) -> Vec<u8>,
) -> Result<ParquetFile, ParquetError> {
    let tail = &REPEATED[REPEATED.len() - 8..];
    block_on(ParquetFile::open_with_fetch(
        tail,
        REPEATED.len() as u64,
        |range: ByteRange| {
            let exact = range.slice(REPEATED).unwrap().to_vec();
            std::future::ready(Ok::<_, ParquetError>(adjust(exact)))
        },
        |e| e,
    ))
}

#[test]
fn open_with_fetch_requires_exact_response_length() {
    open_with_response(|v| v).unwrap();
    // Short response.
    let err = open_with_response(|mut v| {
        v.pop();
        v
    })
    .unwrap_err();
    assert!(err.to_string().contains("expected exactly"), "{err}");
    // Oversized response: a backend that ignored the range and returned the whole file.
    let err = open_with_response(|_| REPEATED.to_vec()).unwrap_err();
    assert!(err.to_string().contains("expected exactly"), "{err}");
    // Exact bytes followed by trailing junk.
    let err = open_with_response(|mut v| {
        v.extend_from_slice(&[0; 16]);
        v
    })
    .unwrap_err();
    assert!(err.to_string().contains("expected exactly"), "{err}");
}

#[test]
fn parse_footer_with_fetch_requires_exact_response_length() {
    let tail = &REPEATED[REPEATED.len() - 8..];
    let file_len = REPEATED.len() as u64;
    let run = |extra: usize, short: bool| {
        block_on(parse_footer_with_fetch(
            tail,
            file_len,
            |off, len| {
                let (s, e) = (off as usize, (off + len) as usize);
                let mut v = REPEATED[s..e].to_vec();
                v.extend(std::iter::repeat_n(0, extra));
                if short {
                    v.pop();
                }
                std::future::ready(Ok::<_, ParquetError>(v))
            },
            |e| e,
        ))
    };
    assert_eq!(run(0, false).unwrap().num_rows, 4);
    assert!(run(0, true).is_err());
    assert!(run(32, false).is_err());
}

// --- Row-group count amplification ---------------------------------------------------------

fn footer_with_empty_row_groups(count: usize) -> Vec<u8> {
    let mut b = vec![0x49, 0xFC]; // field 4 (row_groups): list; long-form header, struct elems
    let mut n = count;
    while n >= 0x80 {
        b.push((n as u8 & 0x7F) | 0x80);
        n >>= 7;
    }
    b.push(n as u8);
    b.resize(b.len() + count, 0); // each empty row group is a lone STOP byte
    b.push(0); // end of FileMetaData
    b
}

#[test]
fn footer_rejects_row_group_count_above_limit() {
    let err = mini_parquet::parse_file_metadata(&footer_with_empty_row_groups(MAX_ROW_GROUPS + 1))
        .unwrap_err();
    assert!(err.to_string().contains("row group count"), "{err}");
}

#[test]
fn footer_accepts_row_group_count_at_limit() {
    let meta =
        mini_parquet::parse_file_metadata(&footer_with_empty_row_groups(MAX_ROW_GROUPS)).unwrap();
    assert_eq!(meta.row_groups.len(), MAX_ROW_GROUPS);
}
