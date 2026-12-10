use super::*;
use crate::writer::{ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet};
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

fn block_on_ready<F: Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut fut = Box::pin(fut);
    match Pin::as_mut(&mut fut).poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("expected synchronous ready future"),
    }
}

fn sample_parquet_bytes() -> Vec<u8> {
    let cols = [
        WriteColumn::required("id", WriteColumnData::Int64(vec![Some(10), Some(20)])),
        WriteColumn::optional(
            "label",
            WriteColumnData::Utf8(vec![Some("alpha".into()), None]),
        ),
        WriteColumn::required(
            "bbox",
            WriteColumnData::BboxStruct(vec![[-10.0, 20.0, -9.0, 21.0], [1.0, 2.0, 3.0, 4.0]]),
        ),
    ];
    write_parquet(&cols, &ParquetWriterOptions::default()).unwrap()
}

#[test]
fn from_slice_validates_size_and_magic_and_exposes_accessors() {
    assert!(matches!(
        ParquetFile::from_slice(&[0u8; 11]),
        Err(ParquetError::Format(_))
    ));

    let mut bad_leading = sample_parquet_bytes();
    bad_leading[0..4].copy_from_slice(b"NOPE");
    assert!(matches!(
        ParquetFile::from_slice(&bad_leading),
        Err(ParquetError::Format(_))
    ));

    let mut bad_trailing = sample_parquet_bytes();
    let len = bad_trailing.len();
    bad_trailing[len - 4..].copy_from_slice(b"NOPE");
    assert!(matches!(
        ParquetFile::from_slice(&bad_trailing),
        Err(ParquetError::Format(_))
    ));

    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    assert_eq!(file.file_len(), bytes.len() as u64);
    assert_eq!(file.num_rows(), 2);
    assert_eq!(file.num_row_groups(), 1);
    assert_eq!(file.metadata().num_rows, 2);
    let meta = file.into_metadata();
    assert_eq!(meta.num_rows, 2);
}

#[test]
fn from_metadata_rejects_file_len_under_12() {
    let bytes = sample_parquet_bytes();
    let meta = ParquetFile::from_slice(&bytes).unwrap().into_metadata();

    assert!(matches!(
        ParquetFile::from_metadata(meta.clone(), 11),
        Err(ParquetError::Format(_))
    ));
    let ok = ParquetFile::from_metadata(meta, 12).unwrap();
    assert_eq!(ok.file_len(), 12);
}

#[test]
fn open_with_fetch_handles_complete_tail_need_bytes_and_errors() {
    let bytes = sample_parquet_bytes();
    let file_len = bytes.len() as u64;

    // Complete tail: fetch_range is not invoked.
    let mut called = false;
    let opened = block_on_ready(ParquetFile::open_with_fetch(
        &bytes,
        file_len,
        |_range| {
            called = true;
            core::future::ready(Ok::<Vec<u8>, String>(Vec::new()))
        },
        |e| e.to_string(),
    ))
    .unwrap();
    assert!(!called);
    assert_eq!(opened.num_rows(), 2);
    assert_eq!(opened.file_len(), file_len);

    // Short 8-byte tail: triggers NeedBytes and fetches exact footer metadata range.
    let short_tail = &bytes[bytes.len() - 8..];
    let mut fetched_range = None;
    let fetched = block_on_ready(ParquetFile::open_with_fetch(
        short_tail,
        file_len,
        |range| {
            fetched_range = Some(range);
            let slice = bytes[range.start as usize..range.end as usize].to_vec();
            core::future::ready(Ok::<Vec<u8>, String>(slice))
        },
        |e| e.to_string(),
    ))
    .unwrap();
    let range = fetched_range.expect("expected NeedBytes fetch");
    assert_eq!(range.end, file_len - 8);
    assert_eq!(fetched.num_rows(), 2);
    assert_eq!(fetched.file_len(), file_len);

    // Fetcher error propagates unchanged.
    let fetch_err = block_on_ready(ParquetFile::open_with_fetch(
        short_tail,
        file_len,
        |_range| core::future::ready(Err::<Vec<u8>, _>("network reset".to_string())),
        |e| format!("parquet: {e}"),
    ));
    assert_eq!(fetch_err.unwrap_err(), "network reset");

    // Invalid tail maps ParquetError without calling fetch_range.
    let mut called_on_err = false;
    let bad_tail = b"0000BAD!";
    let parse_err = block_on_ready(ParquetFile::open_with_fetch(
        bad_tail,
        file_len,
        |_range| {
            called_on_err = true;
            core::future::ready(Ok::<Vec<u8>, String>(Vec::new()))
        },
        |e| format!("mapped: {e}"),
    ));
    assert!(!called_on_err);
    assert!(parse_err.unwrap_err().starts_with("mapped: "));
}

#[test]
fn project_row_group_preserves_order_and_decodes_scalar_and_nested_columns() {
    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();

    let proj = file
        .project_row_group(0, &[&["bbox", "xmax"], &["label"], &["id"]])
        .unwrap();
    assert_eq!(proj.row_group(), 0);
    assert_eq!(proj.num_rows(), 2);
    assert_eq!(proj.columns().len(), 3);
    assert_eq!(proj.columns()[0].path(), &["bbox", "xmax"]);
    assert_eq!(proj.columns()[1].path(), &["label"]);
    assert_eq!(proj.columns()[2].path(), &["id"]);
    assert!(proj.column(&["missing"]).is_none());

    let xmax_col = proj.column(&["bbox", "xmax"]).unwrap();
    assert_eq!(xmax_col.max_def_level(), 0);
    assert_eq!(xmax_col.max_rep_level(), 0);
    assert!(!xmax_col.is_repeated());
    assert_eq!(xmax_col.leaf().leaf_index, xmax_col.leaf_index());
    assert_eq!(xmax_col.column_meta().num_values, 2);
    let r = xmax_col.range();
    let dec_xmax = xmax_col
        .decode(&bytes[r.start as usize..r.end as usize])
        .unwrap();
    assert_eq!(
        dec_xmax.into_flat_f64().unwrap(),
        vec![Some(-9.0), Some(3.0)]
    );

    let label_col = proj.column(&["label"]).unwrap();
    assert_eq!(label_col.max_def_level(), 1);
    let r = label_col.range();
    let dec_label = label_col
        .decode(&bytes[r.start as usize..r.end as usize])
        .unwrap();
    assert_eq!(
        dec_label.into_flat_strings().unwrap(),
        vec![Some("alpha".to_string()), None]
    );

    let id_col = proj.column(&["id"]).unwrap();
    let r = id_col.range();
    let dec_id = id_col
        .decode(&bytes[r.start as usize..r.end as usize])
        .unwrap();
    assert_eq!(dec_id.into_flat_i64().unwrap(), vec![Some(10), Some(20)]);
}

#[test]
fn project_row_group_rejects_invalid_indices_unknown_columns_and_corrupt_ranges() {
    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let file_len = file.file_len();

    assert!(matches!(
        file.project_row_group(1, &[&["id"]]),
        Err(ParquetError::Format(_))
    ));
    assert!(matches!(
        file.project_row_group(0, &[&["does_not_exist"]]),
        Err(ParquetError::UnknownColumn { path }) if path == vec!["does_not_exist"]
    ));

    // Negative row group num_rows
    let mut meta = file.metadata().clone();
    meta.row_groups[0].num_rows = -1;
    let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
    assert!(matches!(
        bad.project_row_group(0, &[&["id"]]),
        Err(ParquetError::Format(_))
    ));

    // Missing ColumnMetaData
    let mut meta = file.metadata().clone();
    meta.row_groups[0].columns[0].meta_data = None;
    let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
    assert!(matches!(
        bad.project_row_group(0, &[&["id"]]),
        Err(ParquetError::Format(_))
    ));

    // Scalar column num_values > row_group num_rows
    let mut meta = file.metadata().clone();
    meta.row_groups[0].columns[0]
        .meta_data
        .as_mut()
        .unwrap()
        .num_values = 5;
    let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
    assert!(matches!(
        bad.project_row_group(0, &[&["id"]]),
        Err(ParquetError::Format(_))
    ));

    // Negative data_page_offset
    let mut meta = file.metadata().clone();
    meta.row_groups[0].columns[0]
        .meta_data
        .as_mut()
        .unwrap()
        .data_page_offset = -1;
    let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
    assert!(matches!(
        bad.project_row_group(0, &[&["id"]]),
        Err(ParquetError::Format(_))
    ));

    // Negative dictionary_page_offset
    let mut meta = file.metadata().clone();
    meta.row_groups[0].columns[0]
        .meta_data
        .as_mut()
        .unwrap()
        .dictionary_page_offset = Some(-4);
    let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
    assert!(matches!(
        bad.project_row_group(0, &[&["id"]]),
        Err(ParquetError::Format(_))
    ));

    // Column byte range exceeding file_len
    let mut meta = file.metadata().clone();
    meta.row_groups[0].columns[0]
        .meta_data
        .as_mut()
        .unwrap()
        .total_compressed_size = file_len as i64 + 100;
    let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
    assert!(matches!(
        bad.project_row_group(0, &[&["id"]]),
        Err(ParquetError::Format(_))
    ));

    // Dictionary page offset before data_page_offset shifts projected start earlier
    let mut meta = file.metadata().clone();
    let cm = meta.row_groups[0].columns[0].meta_data.as_mut().unwrap();
    cm.data_page_offset = 20;
    cm.dictionary_page_offset = Some(4);
    cm.total_compressed_size = 24;
    let dict_file = ParquetFile::from_metadata(meta, file_len).unwrap();
    let proj = dict_file.project_row_group(0, &[&["id"]]).unwrap();
    assert_eq!(proj.columns()[0].range().start, 4);
    assert_eq!(proj.columns()[0].range().end, 28);
    // ColumnMetaData::byte_range and checked_byte_range share identical validation
    let dict_cm = proj.columns()[0].column_meta();
    assert_eq!(dict_cm.byte_range(file_len).unwrap(), (4, 28));
    assert_eq!(
        dict_cm.byte_range(27).unwrap_err().kind(),
        crate::ErrorKind::Corrupt
    );
    let mut neg_dict = dict_cm.clone();
    neg_dict.dictionary_page_offset = Some(-4);
    assert!(neg_dict.byte_range(file_len).is_err());
    assert!(neg_dict.checked_byte_range(file_len).is_err());

    // Nonempty chunk with data_page_offset outside [start, end) must be rejected
    let mut oob_data = dict_cm.clone();
    oob_data.dictionary_page_offset = Some(4);
    oob_data.data_page_offset = 1000;
    oob_data.total_compressed_size = 20;
    assert!(matches!(
        oob_data.checked_byte_range(100),
        Err(ParquetError::Format(_))
    ));
    assert!(matches!(
        oob_data.byte_range(100),
        Err(ParquetError::Format(_))
    ));

    // data_page_offset == end (leaves zero bytes for data page) must be rejected
    let mut zero_data_room = dict_cm.clone();
    zero_data_room.dictionary_page_offset = Some(4);
    zero_data_room.data_page_offset = 20;
    zero_data_room.total_compressed_size = 16;
    assert!(matches!(
        zero_data_room.checked_byte_range(100),
        Err(ParquetError::Format(_))
    ));

    // dictionary_page_offset >= data_page_offset must be rejected
    for bad_dict in [20, 24] {
        let mut inverted = dict_cm.clone();
        inverted.dictionary_page_offset = Some(bad_dict);
        inverted.data_page_offset = 20;
        inverted.total_compressed_size = 16;
        assert!(matches!(
            inverted.checked_byte_range(100),
            Err(ParquetError::Format(_))
        ));
    }
}

#[test]
fn large_projected_row_group_reserves_overlap_before_reading() {
    use crate::work::{WorkError, WorkingMemoryBudget};
    use crate::writer::{GeoParquetV11Spec, write_geoparquet};
    use std::sync::Arc;

    let rows = 65_536;
    let mut point = vec![1, 1, 0, 0, 0];
    point.extend_from_slice(&1_f64.to_le_bytes());
    point.extend_from_slice(&2_f64.to_le_bytes());
    let columns = [
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(point.clone()); rows]),
        ),
        WriteColumn::required(
            "bbox",
            WriteColumnData::BboxStruct(vec![[1., 2., 1., 2.]; rows]),
        ),
    ];
    let bytes = write_geoparquet(
        &columns,
        &GeoParquetV11Spec::default(),
        ParquetWriterOptions::default(),
    )
    .unwrap();
    let meta = ParquetFile::from_slice(&bytes).unwrap().into_metadata();
    assert_eq!(meta.row_groups.len(), 1);
    let leaves: Vec<_> = (0..meta.leaves.len()).collect();
    let planned = crate::plan_row_group_leaves(&meta, 0, bytes.len() as u64, &leaves).unwrap();
    let raw: Vec<_> = planned
        .iter()
        .map(|p| &bytes[p.offset as usize..p.end() as usize])
        .collect();
    let budget = Arc::new(WorkingMemoryBudget::new(64 << 20));
    let mut lease = crate::reserve_row_group(Some(&budget), &meta.row_groups[0], &planned).unwrap();
    assert!(lease.bytes() > 16 << 20);
    let blocked = Arc::new(WorkingMemoryBudget::new(lease.bytes() - 1));
    assert!(matches!(
        crate::reserve_row_group(Some(&blocked), &meta.row_groups[0], &planned),
        Err(ParquetError::Work(WorkError::TooLarge { .. }))
    ));
    assert_eq!(blocked.live_bytes(), 0);
    let mut decoded =
        crate::decode_admitted_row_group(&meta, 0, &planned, &raw, &mut lease).unwrap();
    let geom = meta.leaf_by_path(&["geometry"]).unwrap().leaf_index;
    let geometry = decoded.remove(&geom).unwrap().take_flat_bytes().unwrap();
    assert_eq!(geometry.len(), rows);
    assert_eq!(geometry.last().unwrap().as_deref(), Some(point.as_slice()));
    drop((geometry, decoded, lease));
    assert_eq!(budget.live_bytes(), 0);
}

#[test]
fn cancelled_page_decode_releases_row_group_projection() {
    use crate::work::{CancelTrigger, WorkError, WorkingMemoryBudget};
    use std::{cell::Cell, sync::Arc};

    // Hand the decoder a truncated page just as the request ends. Cancellation
    // must win before the decoder attempts to parse the page header.
    struct CancelOnAccess(Cell<Option<CancelTrigger>>);
    impl AsRef<[u8]> for CancelOnAccess {
        fn as_ref(&self) -> &[u8] {
            if let Some(trigger) = self.0.take() {
                drop(trigger);
            }
            &[0xff]
        }
    }

    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let meta = file.metadata();
    let planned = crate::plan_row_group_leaves(meta, 0, file.file_len(), &[0]).unwrap();
    let budget = Arc::new(WorkingMemoryBudget::unlimited());
    let trigger = CancelTrigger::default();
    let probe = trigger.probe();
    let result = {
        let mut lease =
            crate::reserve_row_group(Some(&budget), &meta.row_groups[0], &planned).unwrap();
        assert!(lease.bytes() > 0);
        crate::decode_admitted_row_group_with_probe(
            meta,
            0,
            &planned,
            &[CancelOnAccess(Cell::new(Some(trigger)))],
            &mut lease,
            &probe,
        )
    };
    assert!(matches!(
        result,
        Err(ParquetError::Work(WorkError::Cancelled))
    ));
    assert_eq!(budget.live_bytes(), 0);
}

#[test]
fn parse_footer_with_fetch_rejects_footer_range_past_file_len() {
    let bytes = sample_parquet_bytes();
    let short_tail = &bytes[bytes.len() - 8..];
    let mut called = false;
    // A file length smaller than the real file makes the footer range inconsistent.
    let err = block_on_ready(crate::parse_footer_with_fetch(
        short_tail,
        bytes.len() as u64 / 2,
        |_, _| {
            called = true;
            core::future::ready(Ok::<Vec<u8>, String>(Vec::new()))
        },
        |e| e.to_string(),
    ))
    .unwrap_err();
    assert!(!called, "must not fetch an out-of-bounds range: {err}");
}
