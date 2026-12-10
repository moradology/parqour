//! Shared helpers for the `mini-parquet` fuzz targets.

use std::alloc::{GlobalAlloc, Layout, System};
use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use mini_parquet::{DecodedColumn, LeafColumn};

// Hand-built Parquet fixtures shared with the crate's own tests.
#[path = "../../src/test_support/codecs.rs"]
pub mod codecs;
#[path = "../../src/test_support/fixture.rs"]
pub mod fixture;
#[path = "../../src/test_support/pages.rs"]
pub mod pages;
#[path = "../../src/test_support/thrift.rs"]
pub mod thrift;
#[path = "../../src/test_support/writer.rs"]
pub mod writer;

/// Poll a future that must complete without yielding (all mock fetches are `ready`).
pub fn block_on<F: Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    match pin!(fut).as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("mock future yielded Pending"),
    }
}

/// Global allocator wrapper tracking live and peak heap bytes.
pub struct CountingAlloc;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                let grow = new_size - layout.size();
                let now = LIVE.fetch_add(grow, Ordering::Relaxed) + grow;
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

/// Run `f` and return its output with the peak heap growth (bytes) observed while it ran.
/// Fuzz targets are single-threaded, so the global counters are attributable to `f`.
pub fn measure_peak_growth<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let out = f();
    (out, PEAK.load(Ordering::Relaxed).saturating_sub(base))
}

/// Check structural invariants every successfully decoded column must satisfy against the
/// row group's declared `num_rows`.
pub fn assert_decoded_invariants(leaf: &LeafColumn, dc: &DecodedColumn, num_rows: u64) {
    let levels = dc.levels();
    let max_def = levels.max_def_level();
    let max_rep = levels.max_rep_level();
    assert_eq!(max_def, leaf.max_def_level());
    assert_eq!(max_rep, leaf.max_rep_level());
    let non_null = match levels.def_levels() {
        Some(def) => {
            assert_eq!(def.len(), dc.num_slots());
            assert!(def.iter().all(|&d| d <= max_def));
            def.iter().filter(|&&d| d == max_def).count()
        }
        None => {
            assert_eq!(max_def, 0, "only required columns omit definition levels");
            dc.num_slots()
        }
    };
    assert_eq!(
        non_null,
        dc.values().len(),
        "non-null slots != decoded values"
    );
    if let mini_parquet::TypedValues::ByteArray(values) = dc.values() {
        assert_eq!(values.offsets().first(), Some(&0));
        assert_eq!(values.offsets().len(), non_null + 1);
        assert!(values.offsets().windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(
            values.offsets().last().copied().unwrap() as usize,
            values.data().len()
        );
        if !leaf.is_repeated() {
            let rows = dc.iter_flat_bytes().unwrap();
            assert_eq!(rows.len(), dc.num_slots());
            assert!(rows.flatten().eq(values.iter()));
        }
    }
    if !leaf.is_repeated() {
        assert!(levels.rep_levels().is_none());
        assert_eq!(dc.num_slots() as u64, num_rows, "scalar cardinality");
    } else {
        let rep = levels
            .rep_levels()
            .expect("repeated column has repetition levels");
        assert_eq!(rep.len(), dc.num_slots(), "rep/def length");
        assert!(rep.iter().all(|&r| r <= max_rep));
        if let Some(&first) = rep.first() {
            assert_eq!(first, 0, "first entry must start a row");
        }
        let rows = rep.iter().filter(|&&r| r == 0).count();
        assert_eq!(rows as u64, num_rows, "repeated row cardinality");
    }
}
