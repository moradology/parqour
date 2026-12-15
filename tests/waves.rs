//! Differential coverage and simulated transport for multi-group fetches.
#[path = "../src/test_support/mod.rs"]
mod common;

use common::{block_on, writer::*};
use parqour::{
    BoundedPool, ByteRange, CompressionCodec, DecodeOptions, ParquetError, ParquetFile, ReadError,
    WaveBudget,
};
use std::future::ready;

fn options(rows: usize) -> WriterOptions {
    WriterOptions::default()
        .with_compression(CompressionCodec::Uncompressed)
        .with_row_group_size(rows)
}

fn fixture(rows: usize) -> Vec<u8> {
    let ids: Vec<i64> = (0..(64 * rows) as i64).collect();
    write_parquet(
        &[
            Column::int64("id", ids.clone()),
            Column::int64("skip", ids.clone()),
            Column::int64("value", ids.into_iter().map(|id| -id).collect::<Vec<_>>()),
        ],
        &options(rows),
    )
    .unwrap()
}

fn span(a: ByteRange, b: ByteRange) -> ByteRange {
    ByteRange::from_start_end(a.start(), b.end()).unwrap()
}

#[test]
fn differential_against_individual_plans() {
    let file = ParquetFile::from_slice(&fixture(1)).unwrap();
    let leaves = [2, 0, 2];
    let baseline: Vec<_> = (0..64)
        .map(|rg| {
            let plan = file.plan(rg, &leaves).unwrap();
            (rg, plan.ranges().collect::<Vec<_>>())
        })
        .collect();
    let first = &baseline[0].1;
    let gap = first[1].start() - first[0].end();
    let full = span(first[0], first[1]).len();
    assert!(gap > 0);
    for count in 1..=64 {
        for (bytes, requests, max_gap) in [
            (0, 0, 0),
            (1, 8, 0),
            (u64::MAX, 1, 0),
            (u64::MAX, 5, gap - 1),
            (full * 3 - 1, 16, gap),
            (full * 4, 4, gap),
            (u64::MAX, usize::MAX, 0),
        ] {
            let budget = WaveBudget::new(bytes, requests).with_max_gap_bytes(max_gap);
            let mut seen = Vec::new();
            let mut fetched = Vec::new();
            for wave in file.plan_waves(0..count, &leaves, budget) {
                let wave = wave.unwrap();
                assert!(!wave.plans().is_empty());
                assert_eq!(
                    wave.fetch_bytes(),
                    wave.ranges().iter().map(|r| r.len()).sum::<u64>()
                );
                let exceeds = wave.fetch_bytes() > bytes || wave.ranges().len() > requests;
                assert_eq!(wave.is_oversized(), exceeds);
                if exceeds {
                    assert_eq!(wave.plans().len(), 1);
                }
                for plan in wave.plans() {
                    assert_eq!(plan.leaves().collect::<Vec<_>>(), [0, 2]);
                    seen.push((plan.row_group(), plan.ranges().collect::<Vec<_>>()));
                }
                fetched.extend_from_slice(wave.ranges());
            }
            assert_eq!(seen, baseline[..count]);
            let expected: Vec<_> = baseline[..count]
                .iter()
                .flat_map(|(_, ranges)| {
                    if ranges[1].start() - ranges[0].end() <= max_gap {
                        vec![span(ranges[0], ranges[1])]
                    } else {
                        ranges.clone()
                    }
                })
                .collect();
            assert_eq!(fetched, expected);
        }
    }
}

#[test]
fn lazy_order_duplicates_and_terminal_errors() {
    let file = ParquetFile::from_slice(&fixture(1)).unwrap();
    let budget = WaveBudget::new(u64::MAX, 2);
    assert!(file.plan_waves([], &[0], budget).next().is_none());
    let calls = std::cell::Cell::new(0);
    let input = [5, 1, 5, 64, 3]
        .into_iter()
        .inspect(|_| calls.set(calls.get() + 1));
    let mut waves = file.plan_waves(input, &[0], budget);
    assert_eq!(calls.get(), 0);
    let first = waves.next().unwrap().unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(
        first
            .plans()
            .iter()
            .map(|p| p.row_group())
            .collect::<Vec<_>>(),
        [5, 1]
    );
    assert_eq!(waves.next().unwrap().unwrap().plans()[0].row_group(), 5);
    assert_eq!(
        waves.next().unwrap().unwrap_err(),
        file.plan(64, &[0]).unwrap_err()
    );
    assert!(waves.next().is_none());
    assert_eq!(calls.get(), 4);
    assert_eq!(
        file.plan_waves([0], &[3], budget)
            .next()
            .unwrap()
            .unwrap_err(),
        file.plan(0, &[3]).unwrap_err()
    );
}

#[test]
fn zero_byte_groups_decode_without_transport() {
    let file = ParquetFile::from_slice(include_bytes!("fixtures/empty_plain.parquet")).unwrap();
    for leaves in [&[][..], &[0]] {
        let wave = file
            .plan_waves([0], leaves, WaveBudget::new(0, 0))
            .next()
            .unwrap()
            .unwrap();
        assert!(!wave.is_oversized());
        assert!(wave.ranges().is_empty());
        let groups = block_on(wave.decode_with(
            &parqour::Unbounded,
            |_| ready(Err::<Vec<Vec<u8>>, _>("unexpected fetch")),
            &DecodeOptions::default(),
        ))
        .unwrap();
        assert_eq!(groups[0].len(), leaves.len());
    }
}

#[test]
fn gap_admission_decode_and_failure_cleanup() {
    let bytes = fixture(1);
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let wave = || {
        file.plan_waves(
            [3, 1],
            &[2, 0],
            WaveBudget::new(u64::MAX, 2).with_max_gap_bytes(u64::MAX),
        )
        .next()
        .unwrap()
        .unwrap()
    };
    let estimate = wave()
        .plans()
        .iter()
        .map(|p| p.memory_estimate())
        .sum::<u64>();
    let gaps = wave().fetch_bytes()
        - wave()
            .plans()
            .iter()
            .flat_map(|p| p.ranges())
            .map(|r| r.len())
            .sum::<u64>();
    assert!(gaps > 0);
    let opts = DecodeOptions::default();
    for limit in [estimate - 1, estimate + gaps - 1] {
        let pool = BoundedPool::new(limit);
        let result = block_on(wave().decode_with(
            &pool,
            |_| ready(Err::<Vec<Vec<u8>>, _>("unexpected fetch")),
            &opts,
        ));
        assert!(matches!(
            result,
            Err(ReadError::Parquet(ParquetError::Memory(_)))
        ));
        assert_eq!(pool.live_bytes(), 0);
    }
    let pool = BoundedPool::new(estimate + gaps);
    let mut groups = block_on(wave().decode_with(
        &pool,
        |ranges| {
            assert_eq!(pool.live_bytes(), estimate + gaps);
            assert_eq!(ranges.len(), 2);
            ready(Ok::<Vec<_>, ()>(
                ranges
                    .into_iter()
                    .map(|r| ByteRange::try_from(r).unwrap().slice(&bytes).unwrap())
                    .collect(),
            ))
        },
        &opts,
    ))
    .unwrap();
    assert_eq!(pool.live_bytes(), estimate);
    for (group, id) in groups.iter_mut().zip([3, 1]) {
        assert_eq!(group.read::<Vec<i64>>(0).unwrap(), [id]);
        assert_eq!(group.read::<Vec<i64>>(2).unwrap(), [-id]);
    }
    drop(groups);
    for response in [Err("offline"), Ok(vec![]), Ok(vec![vec![0], vec![0]])] {
        let result = block_on(wave().decode_with(&pool, |_| ready(response.clone()), &opts));
        match response {
            Err(e) => assert!(matches!(result, Err(ReadError::Fetch(s)) if s==e)),
            Ok(_) => assert!(matches!(
                result,
                Err(ReadError::Parquet(ParquetError::InvalidInput(_)))
            )),
        }
        assert_eq!(pool.live_bytes(), 0);
    }
}

#[cfg(feature = "geoparquet")]
#[test]
fn spatial_selection_batches_four_or_eight_groups_per_fetch() {
    let bytes = write_geoparquet(
        &[
            Column::int64("id", (0..64).collect::<Vec<i64>>()),
            Column::binary(
                "geometry",
                (0..64)
                    .map(|x| encode_wkb_point(x as f64, 0.))
                    .collect::<Vec<_>>(),
            ),
        ],
        &GeoParquetSpec::default(),
        &options(1),
    )
    .unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let index = parqour::geoparquet::GeoParquetSpatialIndex::from_meta(file.metadata()).unwrap();
    let selected = index.intersecting_row_groups([8., -1., 55., 1.]);
    assert_eq!(selected, (8..56).collect::<Vec<_>>());
    let size = file.plan(8, &[0]).unwrap().ranges().next().unwrap().len();
    for batch in [1, 4, 8] {
        let pool = BoundedPool::new(1 << 20);
        let mut calls = 0;
        let mut ids = Vec::new();
        let cap = size * batch;
        for wave in file.plan_waves(selected.iter().copied(), &[0], WaveBudget::new(cap, 64)) {
            let groups = block_on(wave.unwrap().decode_with(
                &pool,
                |ranges| {
                    calls += 1;
                    assert_eq!(ranges.iter().map(|r| r.end - r.start).sum::<u64>(), cap);
                    ready(Ok::<Vec<_>, ()>(
                        ranges
                            .into_iter()
                            .map(|r| {
                                ByteRange::try_from(r)
                                    .unwrap()
                                    .slice(&bytes)
                                    .unwrap()
                                    .to_vec()
                            })
                            .collect(),
                    ))
                },
                &DecodeOptions::default(),
            ))
            .unwrap();
            for mut group in groups {
                ids.extend(group.read::<Vec<i64>>(0).unwrap());
            }
            assert_eq!(pool.live_bytes(), 0);
        }
        assert_eq!(ids, (8..56).collect::<Vec<_>>());
        assert_eq!(calls, 48 / batch);
    }
}

/// cargo test --release --test waves measure_planning -- --ignored --nocapture
#[test]
#[ignore = "paired planning measurement"]
fn measure_planning() {
    use std::{hint::black_box, time::Instant};
    let file = ParquetFile::from_slice(&fixture(1024)).unwrap();
    let leaves = [0, 2];
    let budget = WaveBudget::new(128 * 1024, 16);
    let unbatched = || {
        let plans: Vec<_> = (0..64).map(|rg| file.plan(rg, &leaves).unwrap()).collect();
        let ranges: Vec<_> = plans.iter().flat_map(|p| p.ranges()).collect();
        let bytes = ranges.iter().map(|r| r.len()).sum::<u64>();
        black_box((plans, ranges));
        (1, bytes, bytes)
    };
    let bounded = || {
        let mut stats = (0, 0, 0);
        for wave in file.plan_waves(0..64, &leaves, budget) {
            let wave = wave.unwrap();
            stats.0 += 1;
            stats.1 = stats.1.max(wave.fetch_bytes());
            stats.2 += wave.fetch_bytes();
            black_box(wave);
        }
        stats
    };
    let all = unbatched();
    let waves = bounded();
    assert_eq!(all.2, waves.2);
    assert!(waves.1 <= 128 * 1024);
    let measure = |run: &dyn Fn() -> (usize, u64, u64)| {
        let start = Instant::now();
        for _ in 0..1000 {
            black_box(run());
        }
        start.elapsed() / 1000
    };
    let mut times = [Vec::new(), Vec::new()];
    for i in 0..11 {
        for j in [i % 2, 1 - i % 2] {
            times[j].push(measure(if j == 0 { &unbatched } else { &bounded }));
        }
    }
    for ((name, (count, peak, total)), mut samples) in [("unbatched", all), ("bounded", waves)]
        .into_iter()
        .zip(times)
    {
        samples.sort();
        eprintln!(
            "{name}: waves={count} peak_in_flight_bytes={peak} total_bytes={total} median_plan_time={:?}",
            samples[5]
        );
    }
}

#[test]
fn oversized_group_between_small_batches_makes_progress() {
    let values = [1, 1, 1024, 1, 1].map(|n| vec![7u8; n]);
    let bytes = write_parquet(&[Column::binary("data", values.to_vec())], &options(1)).unwrap();
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let small = file.plan(0, &[0]).unwrap().ranges().next().unwrap().len();
    let mut batches = Vec::new();
    for wave in file.plan_waves(0..5, &[0], WaveBudget::new(3 * small, 8)) {
        let wave = wave.unwrap();
        batches.push((wave.plans().len(), wave.is_oversized()));
        let decoded = block_on(wave.decode_with(
            &parqour::Unbounded,
            |ranges| {
                ready(Ok::<Vec<_>, ()>(
                    ranges
                        .into_iter()
                        .map(|r| ByteRange::try_from(r).unwrap().slice(&bytes).unwrap())
                        .collect(),
                ))
            },
            &DecodeOptions::default(),
        ))
        .unwrap();
        for mut group in decoded {
            let expected = &values[group.row_group()];
            assert_eq!(
                group.read::<Vec<Vec<u8>>>(0).unwrap(),
                std::slice::from_ref(expected)
            );
        }
    }
    assert_eq!(batches, [(2, false), (1, true), (2, false)]);
}
