use super::*;
use crate::memory::{BoundedPool, MemoryError, Unbounded};
use crate::test_support::block_on;
use crate::test_support::writer::{Column, ColumnData, Values, WriterOptions, write_parquet};
use crate::{CompressionCodec, ErrorKind};

fn sample_parquet_bytes() -> Vec<u8> {
    let cols = [
        Column::new("id", ColumnData::Int64(Values::Required(vec![10, 20]))),
        Column::new(
            "label",
            ColumnData::Utf8(Values::Optional(vec![Some("alpha".into()), None])),
        ),
        Column::new(
            "bbox",
            ColumnData::Bbox(vec![[-10.0, 20.0, -9.0, 21.0], [1.0, 2.0, 3.0, 4.0]]),
        ),
    ];
    let opts = WriterOptions::default().with_compression(CompressionCodec::Uncompressed);
    write_parquet(&cols, &opts).unwrap()
}

/// A file handle over tampered metadata, bypassing footer parsing.
fn tampered(file: &ParquetFile, edit: impl FnOnce(&mut FileMetaData)) -> ParquetFile {
    let mut meta = file.meta.clone();
    edit(&mut meta);
    ParquetFile {
        meta,
        file_len: file.file_len,
    }
}

fn id_meta(meta: &mut FileMetaData) -> &mut ColumnMetaData {
    meta.row_groups[0].columns[0].meta_data.as_mut().unwrap()
}

#[test]
fn from_slice_validates_size_and_magic_and_exposes_accessors() {
    assert!(matches!(
        ParquetFile::from_slice(&[0u8; 11]),
        Err(ParquetError::Corrupt { .. })
    ));

    let mut bad_leading = sample_parquet_bytes();
    bad_leading[0..4].copy_from_slice(b"NOPE");
    assert!(matches!(
        ParquetFile::from_slice(&bad_leading),
        Err(ParquetError::Corrupt { .. })
    ));

    let mut bad_trailing = sample_parquet_bytes();
    let len = bad_trailing.len();
    bad_trailing[len - 4..].copy_from_slice(b"NOPE");
    assert!(matches!(
        ParquetFile::from_slice(&bad_trailing),
        Err(ParquetError::Corrupt { .. })
    ));

    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    assert_eq!(file.file_len(), bytes.len() as u64);
    assert_eq!(file.num_rows(), 2);
    assert_eq!(file.num_row_groups(), 1);
    assert_eq!(file.metadata().num_rows(), 2);
    let meta = file.into_metadata();
    assert_eq!(meta.num_rows(), 2);
}

#[test]
fn tail_range_is_a_clamped_suffix() {
    let r = ParquetFile::tail_range(100_000, ParquetFile::TAIL_HINT);
    assert_eq!((r.start(), r.end()), (100_000 - 65_536, 100_000));
    let r = ParquetFile::tail_range(100, ParquetFile::TAIL_HINT);
    assert_eq!((r.start(), r.end()), (0, 100));
}

#[test]
fn open_returns_ready_or_an_exact_footer_request() {
    let bytes = sample_parquet_bytes();
    let file_len = bytes.len() as u64;

    let Open::Ready(file) = ParquetFile::open(&bytes, file_len).unwrap() else {
        panic!("the whole file holds the footer");
    };
    assert_eq!(file.num_rows(), 2);

    let tail = &bytes[bytes.len() - 8..];
    let Open::NeedFooter(req) = ParquetFile::open(tail, file_len).unwrap() else {
        panic!("an 8-byte tail cannot hold the footer");
    };
    let range = req.range();
    assert_eq!(range.end(), file_len - 8);
    let footer = range.slice(&bytes).unwrap();
    assert!(req.finish(&footer[1..]).is_err(), "short footer");
    let mut long = footer.to_vec();
    long.push(0);
    assert!(req.finish(&long).is_err(), "long footer");
    let file = req.finish(footer).unwrap();
    assert_eq!(file.file_len(), file_len);

    // A tail longer than the declared file is a caller error.
    assert_eq!(
        ParquetFile::open(&bytes, 20).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn open_with_handles_complete_tail_need_bytes_and_errors() {
    let bytes = sample_parquet_bytes();
    let file_len = bytes.len() as u64;

    // Complete tail: fetch is not invoked.
    let mut called = false;
    let opened = block_on(ParquetFile::open_with(&bytes, file_len, |_range| {
        called = true;
        core::future::ready(Ok::<Vec<Vec<u8>>, String>(vec![Vec::new()]))
    }))
    .unwrap();
    assert!(!called);
    assert_eq!(opened.num_rows(), 2);

    // Short tail: fetches exactly the footer range.
    let short_tail = &bytes[bytes.len() - 8..];
    let mut fetched_range = None;
    let fetched = block_on(ParquetFile::open_with(short_tail, file_len, |ranges| {
        assert_eq!(ranges.len(), 1);
        fetched_range = Some(ranges[0].clone());
        let r = ByteRange::try_from(ranges[0].clone()).unwrap();
        core::future::ready(Ok::<Vec<Vec<u8>>, String>(vec![
            r.slice(&bytes).unwrap().to_vec(),
        ]))
    }))
    .unwrap();
    assert_eq!(fetched_range.unwrap().end, file_len - 8);
    assert_eq!(fetched.num_rows(), 2);

    // Fetch errors come back unchanged.
    let err = block_on(ParquetFile::open_with(short_tail, file_len, |_range| {
        core::future::ready(Err::<Vec<Vec<u8>>, _>("network reset".to_string()))
    }))
    .unwrap_err();
    assert!(matches!(err, ReadError::Fetch(ref e) if e == "network reset"));

    // An invalid tail fails without fetching.
    let mut called_on_err = false;
    let err = block_on(ParquetFile::open_with(b"0000BAD!", file_len, |_range| {
        called_on_err = true;
        core::future::ready(Ok::<Vec<Vec<u8>>, String>(vec![Vec::new()]))
    }))
    .unwrap_err();
    assert!(!called_on_err);
    assert!(matches!(
        err,
        ReadError::Parquet(ParquetError::Corrupt { .. })
    ));

    // A file length inconsistent with the footer never yields an out-of-bounds fetch.
    let mut called = false;
    let err = block_on(ParquetFile::open_with(short_tail, file_len / 2, |_range| {
        called = true;
        core::future::ready(Ok::<Vec<Vec<u8>>, String>(vec![Vec::new()]))
    }))
    .unwrap_err();
    assert!(!called, "must not fetch an out-of-bounds range: {err}");
}

#[test]
fn plan_admit_decode_scalar_and_nested_columns() {
    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let xmax = file.leaf_index(&["bbox", "xmax"]).unwrap();
    let label = file.leaf_index(&["label"]).unwrap();
    let id = file.leaf_index(&["id"]).unwrap();

    let plan = file.plan(0, &[xmax, label, id]).unwrap();
    assert_eq!(plan.row_group(), 0);
    assert_eq!(plan.num_rows(), 2);
    assert_eq!(plan.leaves().collect::<Vec<_>>(), [id, label, xmax]);
    let admitted = plan.admit(&Unbounded).unwrap();
    let chunks: Vec<_> = admitted
        .ranges()
        .map(|r| r.slice(&bytes).unwrap())
        .collect();
    let mut rg = admitted.decode(&chunks, &DecodeOptions::default()).unwrap();
    assert_eq!(rg.num_rows(), 2);

    assert_eq!(rg.column(xmax).unwrap().levels(), &crate::Levels::Required);
    assert_eq!(
        rg.read::<Vec<Option<f64>>>(xmax).unwrap(),
        vec![Some(-9.0), Some(3.0)]
    );
    assert!(rg.take(xmax).is_none(), "taken columns are gone");
    assert_eq!(rg.column(label).unwrap().levels().max_def_level(), 1);
    assert_eq!(
        rg.read::<Vec<Option<String>>>(label).unwrap(),
        vec![Some("alpha".to_string()), None]
    );
    let (rest, reservation) = rg.into_parts();
    assert_eq!(rest.len(), 1);
    assert_eq!(rest[0].0, id);
    assert_eq!(
        rest[0].1.clone().read::<Vec<Option<i64>>>().unwrap(),
        vec![Some(10), Some(20)]
    );
    assert!(
        reservation.bytes() > 0,
        "the reservation carries the admitted estimate plus decode growth"
    );
}

#[test]
fn decode_rejects_mismatched_chunk_count_and_lengths() {
    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let opts = DecodeOptions::default();

    let admitted = file.plan(0, &[0, 1]).unwrap().admit(&Unbounded).unwrap();
    let chunks: Vec<_> = admitted
        .ranges()
        .map(|r| r.slice(&bytes).unwrap())
        .collect();
    assert_eq!(
        admitted.decode(&chunks[..1], &opts).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let admitted = file.plan(0, &[0]).unwrap().admit(&Unbounded).unwrap();
    let r = admitted.ranges().next().unwrap();
    let mut long = r.slice(&bytes).unwrap().to_vec();
    long.push(0);
    assert_eq!(
        admitted.decode(&[long], &opts).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let admitted = file.plan(0, &[0]).unwrap().admit(&Unbounded).unwrap();
    let err = admitted.decode_slice(&bytes[1..], &opts).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert!(err.to_string().contains("truncated"), "{err}");
}

#[test]
fn plan_rejects_invalid_indices_and_corrupt_chunks() {
    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let file_len = file.file_len();
    let plan_err = |f: &ParquetFile| f.plan(0, &[0]).unwrap_err();

    assert_eq!(
        file.plan(1, &[0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert!(matches!(
        file.leaf_index(&["does_not_exist"]),
        Err(ParquetError::UnknownColumn { path }) if path == vec!["does_not_exist"]
    ));

    // Missing ColumnMetaData
    let bad = tampered(&file, |m| m.row_groups[0].columns[0].meta_data = None);
    assert_eq!(plan_err(&bad).stage(), Some(crate::Stage::Plan));

    // External column chunk file
    let bad = tampered(&file, |m| {
        m.row_groups[0].columns[0].file_path = Some("other.parquet".into())
    });
    assert_eq!(plan_err(&bad).kind(), ErrorKind::Unsupported);

    // Scalar column num_values != row group num_rows
    let bad = tampered(&file, |m| id_meta(m).num_values = 5);
    assert_eq!(plan_err(&bad).stage(), Some(crate::Stage::Plan));

    // Column byte range exceeding file_len
    let bad = tampered(&file, |m| id_meta(m).total_compressed_size = file_len + 100);
    assert_eq!(plan_err(&bad).stage(), Some(crate::Stage::Plan));

    // Dictionary page offset before data_page_offset shifts the planned start earlier
    let dict_file = tampered(&file, |m| {
        let cm = id_meta(m);
        cm.data_page_offset = 20;
        cm.dictionary_page_offset = Some(4);
        cm.total_compressed_size = 24;
    });
    let range = dict_file.plan(0, &[0]).unwrap().ranges().next().unwrap();
    assert_eq!((range.start(), range.end()), (4, 28));
    let dict_cm = dict_file.meta.row_groups[0].column(0).unwrap().clone();
    assert_eq!(
        dict_cm.byte_range(27).unwrap_err().stage(),
        Some(crate::Stage::Plan)
    );

    // Nonempty chunk with data_page_offset outside [start, end) must be rejected
    let mut oob_data = dict_cm.clone();
    oob_data.data_page_offset = 1000;
    oob_data.total_compressed_size = 20;
    assert!(oob_data.byte_range(100).is_err());

    // data_page_offset == end (leaves zero bytes for the data page) must be rejected
    let mut zero_data_room = dict_cm.clone();
    zero_data_room.data_page_offset = 20;
    zero_data_room.total_compressed_size = 16;
    assert!(zero_data_room.byte_range(100).is_err());

    // dictionary_page_offset == data_page_offset (fastparquet 0.8 categoricals) starts the
    // chunk at the shared offset, i.e. at the dictionary page.
    let mut shared = dict_cm.clone();
    shared.dictionary_page_offset = Some(20);
    shared.data_page_offset = 20;
    shared.total_compressed_size = 16;
    let range = shared.byte_range(100).unwrap();
    assert_eq!((range.start(), range.end()), (20, 36));
    assert!(shared.byte_range(35).is_err());

    // dictionary_page_offset > data_page_offset must be rejected
    for bad_dict in [21, 24] {
        let mut inverted = dict_cm.clone();
        inverted.dictionary_page_offset = Some(bad_dict);
        inverted.data_page_offset = 20;
        inverted.total_compressed_size = 16;
        let err = inverted.byte_range(100).unwrap_err();
        assert_eq!(err.stage(), Some(crate::Stage::Plan));
    }
}

#[test]
fn large_row_group_reserves_before_reading_and_releases_on_drop() {
    let rows = 65_536;
    let mut point = vec![1, 1, 0, 0, 0];
    point.extend_from_slice(&1_f64.to_le_bytes());
    point.extend_from_slice(&2_f64.to_le_bytes());
    let columns = [
        Column::new(
            "geometry",
            ColumnData::Binary(Values::Required(vec![point.clone(); rows])),
        ),
        Column::new("bbox", ColumnData::Bbox(vec![[1., 2., 1., 2.]; rows])),
    ];
    let bytes = write_parquet(&columns, &WriterOptions::default()).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    assert_eq!(file.num_row_groups(), 1);
    let leaves: Vec<_> = (0..file.metadata().leaves().len()).collect();

    let plan = file.plan(0, &leaves).unwrap();
    let estimate = plan.memory_estimate();
    assert!(estimate > 16 << 20);

    let blocked = BoundedPool::new(estimate - 1);
    let err = plan.clone().admit(&blocked).unwrap_err();
    assert_eq!(
        err,
        ParquetError::Memory(MemoryError::too_large(estimate, estimate - 1))
    );
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);
    assert_eq!(blocked.live_bytes(), 0);

    let pool = BoundedPool::new(estimate + estimate / 2);
    let mut decoded = plan
        .admit(&pool)
        .unwrap()
        .decode_slice(&bytes, &DecodeOptions::default())
        .unwrap();
    assert!(pool.live_bytes() >= estimate);

    // A second concurrent request that fits the limit alone is transient, not too large.
    let busy = file.plan(0, &leaves).unwrap().admit(&pool).unwrap_err();
    assert_eq!(busy.kind(), ErrorKind::Busy);

    let geom = file.leaf_index(&["geometry"]).unwrap();
    let geometry = decoded.read::<Vec<Option<Vec<u8>>>>(geom).unwrap();
    assert_eq!(geometry.len(), rows);
    assert_eq!(geometry.last().unwrap().as_deref(), Some(point.as_slice()));
    drop((geometry, decoded));
    assert_eq!(pool.live_bytes(), 0);
}

#[test]
fn cancellation_during_decode_releases_the_reservation() {
    use std::sync::atomic::{AtomicBool, Ordering};

    // The request ends just as the chunk is handed to the decoder. Cancellation must win
    // before the decoder parses the first page header.
    static CANCELLED: AtomicBool = AtomicBool::new(false);
    struct CancelOnAccess(Vec<u8>);
    impl AsRef<[u8]> for CancelOnAccess {
        fn as_ref(&self) -> &[u8] {
            CANCELLED.store(true, Ordering::Release);
            &self.0
        }
    }

    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let pool = BoundedPool::new(u64::MAX);
    let admitted = file.plan(0, &[0]).unwrap().admit(&pool).unwrap();
    assert!(pool.live_bytes() > 0);
    let chunk = CancelOnAccess(
        admitted
            .ranges()
            .next()
            .unwrap()
            .slice(&bytes)
            .unwrap()
            .to_vec(),
    );
    let cancel = || CANCELLED.load(Ordering::Acquire);
    let result = admitted.decode(&[chunk], &DecodeOptions::new().with_cancel(&cancel));
    assert_eq!(result.unwrap_err(), ParquetError::Cancelled);
    assert_eq!(pool.live_bytes(), 0);
}

#[test]
fn one_call_decode_slice_decode_with_and_decoded_row_group_ergonomics() {
    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let id = file.leaf_index(&["id"]).unwrap();
    let label = file.leaf_index(&["label"]).unwrap();

    // Sync 1-call decode_slice + take_required + len/is_empty/iter
    let mut rg = file
        .decode_slice(0, &[label, id], &bytes, &DecodeOptions::default())
        .unwrap();
    assert_eq!(rg.len(), 2);
    assert!(!rg.is_empty());
    let seen: Vec<usize> = (&rg).into_iter().map(|(l, _)| l).collect();
    assert_eq!(seen, vec![id, label]);
    assert_eq!(
        rg.read::<Vec<Option<i64>>>(id).unwrap(),
        vec![Some(10), Some(20)]
    );
    assert_eq!(rg.len(), 1);
    assert_eq!(
        rg.take_required(id).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let rest: Vec<(usize, DecodedColumn)> = rg.into_iter().collect();
    assert_eq!(rest.len(), 1);
    assert_eq!(rest[0].0, label);

    // Async decode_with + reservation lifecycle via IntoIterator
    let pool = crate::BoundedPool::new(1 << 20);
    let admitted = file.plan(0, &[id, label]).unwrap().admit(&pool).unwrap();
    let rg = block_on(admitted.decode_with(
        |rs| std::future::ready(Ok::<_, ()>(slice_wave(&bytes, &rs))),
        &DecodeOptions::default(),
    ))
    .unwrap();
    assert!(pool.live_bytes() > 0);
    let iter = rg.into_iter();
    assert!(pool.live_bytes() > 0, "iterator must hold reservation");
    let cols: Vec<_> = iter.collect();
    assert_eq!(cols.len(), 2);
    assert_eq!(
        pool.live_bytes(),
        0,
        "dropping iterator releases reservation"
    );
}

#[test]
fn open_with_does_not_borrow_tail_across_await() {
    let bytes = sample_parquet_bytes();
    let file_len = bytes.len() as u64;
    let fut = {
        // Short tail owned in an inner scope and dropped BEFORE polling the future!
        let tail = bytes[bytes.len() - 8..].to_vec();
        ParquetFile::open_with(&tail, file_len, |ranges| {
            std::future::ready(Ok::<_, ()>(slice_wave(&bytes, &ranges)))
        })
    };
    let file = block_on(fut).unwrap();
    assert_eq!(file.num_rows(), 2);
}

fn slice_wave(file: &[u8], ranges: &[std::ops::Range<u64>]) -> Vec<Vec<u8>> {
    ranges
        .iter()
        .map(|r| file[r.start as usize..r.end as usize].to_vec())
        .collect()
}

#[test]
fn decode_with_issues_one_wave_with_all_ranges() {
    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let leaves: Vec<usize> = ["id", "label"]
        .iter()
        .map(|n| file.leaf_index(&[n]).unwrap())
        .collect();
    let admitted = file.plan(0, &leaves).unwrap().admit(&Unbounded).unwrap();
    let mut waves = Vec::new();
    let rg = block_on(admitted.decode_with(
        |rs| {
            waves.push(rs.len());
            std::future::ready(Ok::<_, ()>(slice_wave(&bytes, &rs)))
        },
        &DecodeOptions::default(),
    ))
    .unwrap();
    assert_eq!(waves, vec![2], "exactly one wave carrying both ranges");
    assert_eq!(rg.len(), 2);
}

#[test]
fn decode_with_rejects_oversized_fetch_and_wrong_count() {
    let bytes = sample_parquet_bytes();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let id = file.leaf_index(&["id"]).unwrap();
    let label = file.leaf_index(&["label"]).unwrap();
    let pool = crate::BoundedPool::new(1 << 20);
    let admitted = file.plan(0, &[id, label]).unwrap().admit(&pool).unwrap();
    assert_eq!(admitted.ranges().len(), 2);

    let err = block_on(admitted.decode_with(
        // Misbehaving backend returns the entire file for every requested range.
        |rs| std::future::ready(Ok::<_, ()>(rs.iter().map(|_| bytes.clone()).collect())),
        &DecodeOptions::default(),
    ))
    .unwrap_err();
    match err {
        ReadError::Parquet(pe) => assert_eq!(pe.kind(), ErrorKind::InvalidInput),
        other => panic!("expected Parquet InvalidInput error, got {other:?}"),
    }
    assert_eq!(
        pool.live_bytes(),
        0,
        "reservation released on length mismatch"
    );

    let admitted = file.plan(0, &[id, label]).unwrap().admit(&pool).unwrap();
    let err = block_on(admitted.decode_with(
        |rs| std::future::ready(Ok::<Vec<Vec<u8>>, ()>(slice_wave(&bytes, &rs[..1]))),
        &DecodeOptions::default(),
    ))
    .unwrap_err();
    assert!(matches!(err, ReadError::Parquet(_)));
    assert_eq!(pool.live_bytes(), 0);
}

// ---- Wave-closure experiments: Send proof + simulated remote latency ----

fn assert_send<F: std::future::Future + Send>(_: F) {}

fn eight_column_parquet() -> Vec<u8> {
    let n = 2_000usize;
    let cols: Vec<Column> = (0..8)
        .map(|c| {
            Column::new(
                format!("c{c}"),
                ColumnData::Int64(Values::Required(
                    (0..n as i64).map(|i| i * (c + 1)).collect(),
                )),
            )
        })
        .collect();
    let opts = WriterOptions::default().with_compression(CompressionCodec::Uncompressed);
    write_parquet(&cols, &opts).unwrap()
}

#[test]
fn wave_futures_are_send_with_async_closures() {
    let bytes = eight_column_parquet();
    let file_len = bytes.len() as u64;
    let tail = &bytes[bytes.len() - 8..];
    // open_with: borrowing async closure (non-`move`), FnOnce wave.
    assert_send(ParquetFile::open_with(tail, file_len, async |rs| {
        Ok::<_, std::io::Error>(slice_wave(&bytes, &rs))
    }));
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let leaves: Vec<usize> = (0..8).collect();
    let admitted = file.plan(0, &leaves).unwrap().admit(&Unbounded).unwrap();
    let opts = DecodeOptions::default();
    // decode_with: borrows `file` (via plan lifetime), `opts`, and `bytes`.
    assert_send(admitted.decode_with(
        async |rs| Ok::<_, std::io::Error>(slice_wave(&bytes, &rs)),
        &opts,
    ));
    // ...and the same under a `Send + 'static` spawn-like bound once everything is owned.
    fn spawnable<F: std::future::Future + Send + 'static>(_: F) {}
    let owned = std::sync::Arc::new(bytes.clone());
    spawnable(async move {
        let file = ParquetFile::from_slice(&owned).unwrap();
        let admitted = file.plan(0, &[0, 1]).unwrap().admit(&Unbounded).unwrap();
        let opts = DecodeOptions::default();
        let o = owned.clone();
        admitted
            .decode_with(
                async |rs| Ok::<_, std::io::Error>(slice_wave(&o, &rs)),
                &opts,
            )
            .await
            .map(|rg| rg.len())
    });
}

#[test]
fn simulated_latency_serial_vs_wave() {
    use std::time::{Duration, Instant};
    const LATENCY: Duration = Duration::from_millis(5);
    let bytes = eight_column_parquet();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let leaves: Vec<usize> = (0..8).collect();
    let opts = DecodeOptions::default();

    // OLD behaviour: one round trip per column range (serial), via the public sans-IO API.
    let mut serial_waves = 0usize;
    let t = Instant::now();
    let admitted = file.plan(0, &leaves).unwrap().admit(&Unbounded).unwrap();
    let mut chunks = Vec::new();
    for r in admitted.ranges().collect::<Vec<_>>() {
        serial_waves += 1;
        std::thread::sleep(LATENCY);
        chunks.push(r.slice(&bytes).unwrap().to_vec());
    }
    let serial_rg = admitted.decode(&chunks, &opts).unwrap();
    let serial_time = t.elapsed();

    // NEW behaviour: ONE wave carrying all ranges.
    let mut wave_sizes = Vec::new();
    let t = Instant::now();
    let admitted = file.plan(0, &leaves).unwrap().admit(&Unbounded).unwrap();
    let wave_rg = block_on(admitted.decode_with(
        |rs| {
            wave_sizes.push(rs.len());
            std::thread::sleep(LATENCY);
            std::future::ready(Ok::<_, ()>(slice_wave(&bytes, &rs)))
        },
        &opts,
    ))
    .unwrap();
    let wave_time = t.elapsed();

    eprintln!(
        "LATENCY-SIM 8 cols @5ms/wave: serial waves={serial_waves} time={serial_time:?} | \
         wave-closure waves={} (ranges/wave={wave_sizes:?}) time={wave_time:?}",
        wave_sizes.len()
    );
    assert_eq!(serial_waves, 8);
    assert_eq!(wave_sizes, vec![8]);
    assert_eq!(serial_rg.len(), wave_rg.len());
    assert!(serial_time >= LATENCY * 8);
    assert!(wave_time < serial_time);
}

fn typed_file(row_group_size: usize) -> (Vec<u8>, ParquetFile) {
    let cols = [
        Column::int64("id", vec![5i64, -3, 9, 1]),
        Column::opt_int64("maybe", [Some(1i64), None, Some(3), Some(4)]),
        Column::opt_utf8("tag", [Some("b"), None, Some("a"), Some("c")]),
        Column::int32("small", vec![1i32, 2, 3, 4]),
        Column::double("d", vec![0.5f64, 1.5, -2.5, 3.0]),
        Column::opt_float("f", [Some(1.0f32), None, Some(2.0), Some(3.0)]),
        Column::bool("b", vec![true, false, true, true]),
        Column::opt_bool("ob", [Some(true), None, Some(false), Some(true)]),
        Column::binary("bin", vec![vec![1u8], vec![2, 3], vec![], vec![4]]),
        Column::opt_binary("obin", [Some(vec![1u8]), None, Some(vec![2]), None]),
        Column::opt_int32("osmall", [None, Some(7i32), Some(8), None]),
    ];
    let opts = WriterOptions::default()
        .with_compression(CompressionCodec::Uncompressed)
        .with_row_group_size(row_group_size);
    let bytes = write_parquet(&cols, &opts).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    (bytes, file)
}

fn decode_all(file: &ParquetFile, bytes: &[u8], rg: usize) -> DecodedRowGroup {
    let leaves: Vec<usize> = (0..file.metadata().leaves().len()).collect();
    file.decode_slice(rg, &leaves, bytes, &DecodeOptions::default())
        .unwrap()
}

#[test]
fn typed_read_all_supported_targets() {
    let (bytes, file) = typed_file(1024);
    let leaf = |n: &str| file.leaf_index(&[n]).unwrap();
    let mut rg = decode_all(&file, &bytes, 0);
    assert_eq!(rg.read::<Vec<i64>>(leaf("id")).unwrap(), [5, -3, 9, 1]);
    assert_eq!(
        rg.read::<Vec<Option<i64>>>(leaf("maybe")).unwrap(),
        [Some(1), None, Some(3), Some(4)]
    );
    assert_eq!(
        rg.read::<Vec<Option<String>>>(leaf("tag")).unwrap(),
        [Some("b".into()), None, Some("a".into()), Some("c".into())]
    );
    assert_eq!(rg.read::<Vec<i32>>(leaf("small")).unwrap(), [1, 2, 3, 4]);
    assert_eq!(
        rg.read::<Vec<Option<i32>>>(leaf("osmall")).unwrap(),
        [None, Some(7), Some(8), None]
    );
    assert_eq!(
        rg.read::<Vec<f64>>(leaf("d")).unwrap(),
        [0.5, 1.5, -2.5, 3.0]
    );
    assert_eq!(
        rg.read::<Vec<Option<f32>>>(leaf("f")).unwrap(),
        [Some(1.0), None, Some(2.0), Some(3.0)]
    );
    assert_eq!(
        rg.read::<Vec<bool>>(leaf("b")).unwrap(),
        [true, false, true, true]
    );
    assert_eq!(
        rg.read::<Vec<Option<bool>>>(leaf("ob")).unwrap(),
        [Some(true), None, Some(false), Some(true)]
    );
    assert_eq!(
        rg.read::<Vec<Vec<u8>>>(leaf("bin")).unwrap(),
        [vec![1], vec![2, 3], vec![], vec![4]]
    );
    assert_eq!(
        rg.read::<Vec<Option<Vec<u8>>>>(leaf("obin")).unwrap(),
        [Some(vec![1]), None, Some(vec![2]), None]
    );
}

#[test]
fn typed_read_widening_and_non_null_errors() {
    let (bytes, file) = typed_file(1024);
    let leaf = |n: &str| file.leaf_index(&[n]).unwrap();
    let mut rg = decode_all(&file, &bytes, 0);
    // INT32 widens to i64; FLOAT is not accepted as f32 from a DOUBLE column.
    assert_eq!(rg.read::<Vec<i64>>(leaf("small")).unwrap(), [1, 2, 3, 4]);
    assert!(rg.read::<Vec<f32>>(leaf("d")).is_err());

    // Nulls under a non-Option target error and name the first null row.
    let err = rg.read::<Vec<i64>>(leaf("maybe")).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert!(err.to_string().contains("null at row 1"), "{err}");
    assert!(rg.read::<Vec<String>>(leaf("tag")).is_err());
    assert!(rg.read::<Vec<bool>>(leaf("ob")).is_err());
    assert!(rg.read::<Vec<Vec<u8>>>(leaf("obin")).is_err());

    // Already taken / wrong type / unplanned leaf.
    assert!(rg.read::<Vec<i64>>(leaf("id")).is_ok());
    assert!(rg.read::<Vec<i64>>(leaf("id")).is_err());
    assert!(rg.read::<Vec<String>>(leaf("small")).is_err());
    assert!(rg.read::<Vec<i64>>(999).is_err());
}

#[test]
fn file_min_max_is_bound_to_schema_and_row_group() {
    let (_, file) = typed_file(2);
    assert_eq!(file.num_row_groups(), 2);
    let id = file.leaf_index(&["id"]).unwrap();
    assert_eq!(file.min_max::<i64>(0, id), Some((-3, 5)));
    assert_eq!(file.min_max_i64(1, id), Some((1, 9)));
    let small = file.leaf_index(&["small"]).unwrap();
    assert_eq!(file.min_max::<i64>(1, small), Some((3, 4)));
    let d = file.leaf_index(&["d"]).unwrap();
    assert_eq!(file.min_max::<f64>(0, d), Some((0.5, 1.5)));
    let tag = file.leaf_index(&["tag"]).unwrap();
    assert_eq!(
        file.min_max::<String>(1, tag),
        Some(("a".to_owned(), "c".to_owned()))
    );
    let b = file.leaf_index(&["b"]).unwrap();
    assert_eq!(file.min_max::<bool>(0, b), Some((false, true)));

    let f = file.leaf_index(&["f"]).unwrap();
    let bin = file.leaf_index(&["bin"]).unwrap();
    assert_eq!(file.min_max::<i32>(1, small), Some((3, 4)));
    assert_eq!(file.min_max::<f32>(1, f), Some((2., 3.)));
    assert_eq!(file.min_max::<Vec<u8>>(0, bin), Some((vec![1], vec![2, 3])));
    assert_eq!(file.min_max::<i32>(0, id), None);
    assert_eq!(file.min_max::<f32>(0, d), None);
    assert_eq!(file.min_max::<Vec<u8>>(0, tag), None);
    assert_eq!(file.min_max::<String>(0, bin), None);
    // Type mismatch, out-of-range row group, and out-of-range leaf yield None.
    assert_eq!(file.min_max::<String>(0, id), None);
    assert_eq!(file.min_max::<f64>(0, id), None);
    assert_eq!(file.min_max::<i64>(0, d), None);
    assert_eq!(file.min_max::<i64>(9, id), None);
    assert_eq!(file.min_max::<i64>(0, 999), None);
}
