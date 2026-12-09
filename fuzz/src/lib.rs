//! Shared helpers for the `mini-parquet` fuzz targets.

use std::alloc::{GlobalAlloc, Layout, System};
use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use mini_parquet::{DecodedColumn, LeafColumn};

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
pub fn assert_decoded_invariants(leaf: &LeafColumn, dc: &DecodedColumn, num_rows: i64) {
    assert_eq!(dc.max_def_level, leaf.max_def_level);
    assert_eq!(dc.max_rep_level, leaf.max_rep_level);
    assert!(dc.def_levels.iter().all(|&d| d <= dc.max_def_level));
    let non_null = dc
        .def_levels
        .iter()
        .filter(|&&d| d == dc.max_def_level)
        .count();
    assert_eq!(non_null, values_len(dc), "non-null slots != decoded values");
    if leaf.max_rep_level == 0 {
        assert_eq!(dc.def_levels.len() as i64, num_rows, "scalar cardinality");
    } else {
        assert_eq!(dc.rep_levels.len(), dc.def_levels.len(), "rep/def length");
        assert!(dc.rep_levels.iter().all(|&r| r <= dc.max_rep_level));
        if let Some(&first) = dc.rep_levels.first() {
            assert_eq!(first, 0, "first entry must start a row");
        }
        let rows = dc.rep_levels.iter().filter(|&&r| r == 0).count();
        assert_eq!(rows as i64, num_rows, "repeated row cardinality");
    }
}

/// Number of decoded non-null values.
pub fn values_len(dc: &DecodedColumn) -> usize {
    use mini_parquet::TypedValues as T;
    match &dc.values {
        T::Boolean(v) => v.len(),
        T::Int32(v) => v.len(),
        T::Int64(v) => v.len(),
        T::Float(v) => v.len(),
        T::Double(v) => v.len(),
        T::ByteArray(v) => v.len(),
    }
}
