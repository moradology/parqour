//! Working-memory admission: a two-method pool trait hosts implement to share one budget.
//!
//! ```
//! use std::sync::Arc;
//! use parqour::{BoundedPool, MemoryPool};
//!
//! let pool = Arc::new(BoundedPool::new(1024));
//! let guard = pool.try_reserve(256)?;
//! assert_eq!(pool.live_bytes(), 256);
//! drop(guard);
//! assert_eq!(pool.live_bytes(), 0);
//! # Ok::<(), parqour::MemoryError>(())
//! ```

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// A memory pool or decode size cap rejected a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryError {
    /// Total bytes the request needed.
    pub needed: u64,
    /// Configured limit in bytes.
    pub limit: u64,
    /// Headroom currently available in the pool, when known.
    pub available: Option<u64>,
    /// `true` when the request fits `limit` in isolation and only failed because other
    /// reservations hold memory right now (retry later); `false` when it can never fit.
    pub transient: bool,
}

impl MemoryError {
    /// A request that can never fit `limit`.
    #[inline]
    pub const fn too_large(needed: u64, limit: u64) -> Self {
        Self {
            needed,
            limit,
            available: None,
            transient: false,
        }
    }

    /// A request that fits `limit` but not the headroom available right now.
    #[inline]
    pub const fn busy(needed: u64, limit: u64) -> Self {
        Self {
            needed,
            limit,
            available: None,
            transient: true,
        }
    }

    /// Attach the pool's currently available headroom in bytes.
    #[inline]
    pub const fn with_available(mut self, available: u64) -> Self {
        self.available = Some(available);
        self
    }
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            needed,
            limit,
            available,
            transient,
        } = *self;
        if transient {
            write!(
                f,
                "working memory busy: {needed} bytes requested, limit {limit} bytes"
            )?;
        } else {
            write!(
                f,
                "working memory exceeded: {needed} bytes requested, limit {limit} bytes"
            )?;
        }
        if let Some(avail) = available {
            write!(f, " ({avail} bytes available)")?;
        }
        Ok(())
    }
}

impl std::error::Error for MemoryError {}

/// Host-provided admission control.
///
/// [`crate::RowGroupPlan::admit`] reserves its estimate up front and grows the reservation while
/// decoding when dictionary or delta-prefix expansion exceeds the estimate.
pub trait MemoryPool: Send + Sync {
    /// Fail-fast reservation of `bytes`. Dropping the returned reservation releases them.
    fn try_reserve(&self, bytes: u64) -> Result<Box<dyn MemoryReservation>, MemoryError>;
}

impl<T: MemoryPool + ?Sized> MemoryPool for &T {
    #[inline]
    fn try_reserve(&self, bytes: u64) -> Result<Box<dyn MemoryReservation>, MemoryError> {
        (**self).try_reserve(bytes)
    }
}

impl<T: MemoryPool + ?Sized> MemoryPool for Box<T> {
    #[inline]
    fn try_reserve(&self, bytes: u64) -> Result<Box<dyn MemoryReservation>, MemoryError> {
        (**self).try_reserve(bytes)
    }
}

impl<T: MemoryPool + ?Sized> MemoryPool for Arc<T> {
    #[inline]
    fn try_reserve(&self, bytes: u64) -> Result<Box<dyn MemoryReservation>, MemoryError> {
        (**self).try_reserve(bytes)
    }
}

/// An RAII reservation handed out by a [`MemoryPool`]. Dropping it releases the bytes.
pub trait MemoryReservation: Send {
    /// Grow the reservation by `additional` bytes. On `Err` the reservation is unchanged.
    fn try_grow(&mut self, additional: u64) -> Result<(), MemoryError>;
}

/// A [`MemoryPool`] that admits every request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Unbounded;

struct NoopReservation;

impl MemoryReservation for NoopReservation {
    fn try_grow(&mut self, _additional: u64) -> Result<(), MemoryError> {
        Ok(())
    }
}

impl MemoryPool for Unbounded {
    fn try_reserve(&self, _bytes: u64) -> Result<Box<dyn MemoryReservation>, MemoryError> {
        Ok(Box::new(NoopReservation))
    }
}

/// A lock-free counting [`MemoryPool`] with a hard ceiling, for hosts without their own pool.
///
/// Clones share the same counter.
#[derive(Debug, Clone)]
pub struct BoundedPool(Arc<Counter>);

#[derive(Debug)]
struct Counter {
    limit: u64,
    live: AtomicU64,
    peak: AtomicU64,
}

impl Counter {
    fn reserve(&self, delta: u64, total: u64) -> Result<(), MemoryError> {
        if total > self.limit {
            return Err(MemoryError::too_large(total, self.limit));
        }
        let mut cur = self.live.load(Ordering::Acquire);
        loop {
            let next = cur
                .checked_add(delta)
                .filter(|&n| n <= self.limit)
                .ok_or_else(|| {
                    MemoryError::busy(total, self.limit)
                        .with_available(self.limit.saturating_sub(cur))
                })?;
            match self
                .live
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => {
                    self.peak.fetch_max(next, Ordering::Relaxed);
                    return Ok(());
                }
                Err(observed) => cur = observed,
            }
        }
    }
}

impl BoundedPool {
    /// A pool admitting at most `limit_bytes` live bytes across all reservations.
    pub fn new(limit_bytes: u64) -> Self {
        Self(Arc::new(Counter {
            limit: limit_bytes,
            live: AtomicU64::new(0),
            peak: AtomicU64::new(0),
        }))
    }

    /// Configured ceiling in bytes.
    #[inline]
    pub fn limit(&self) -> u64 {
        self.0.limit
    }

    /// Bytes currently reserved.
    #[inline]
    pub fn live_bytes(&self) -> u64 {
        self.0.live.load(Ordering::Acquire)
    }

    /// High-water mark of reserved bytes.
    #[inline]
    pub fn peak_bytes(&self) -> u64 {
        self.0.peak.load(Ordering::Relaxed)
    }
}

struct CounterReservation {
    counter: Arc<Counter>,
    bytes: u64,
}

impl MemoryReservation for CounterReservation {
    fn try_grow(&mut self, additional: u64) -> Result<(), MemoryError> {
        let Some(total) = self.bytes.checked_add(additional) else {
            return Err(MemoryError::too_large(u64::MAX, self.counter.limit));
        };
        self.counter.reserve(additional, total)?;
        self.bytes = total;
        Ok(())
    }
}

impl Drop for CounterReservation {
    fn drop(&mut self) {
        self.counter.live.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

impl MemoryPool for BoundedPool {
    fn try_reserve(&self, bytes: u64) -> Result<Box<dyn MemoryReservation>, MemoryError> {
        self.0.reserve(bytes, bytes)?;
        Ok(Box::new(CounterReservation {
            counter: Arc::clone(&self.0),
            bytes,
        }))
    }
}

/// Bytes held from a [`MemoryPool`] on behalf of decoded output. Dropping it releases them.
pub struct Reservation {
    inner: Box<dyn MemoryReservation>,
    bytes: u64,
}

impl Reservation {
    pub(crate) fn reserve(pool: &dyn MemoryPool, bytes: u64) -> Result<Self, MemoryError> {
        Ok(Self {
            inner: pool.try_reserve(bytes)?,
            bytes,
        })
    }

    /// Bytes currently held.
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn try_grow(&mut self, additional: u64) -> Result<(), MemoryError> {
        if additional == 0 {
            return Ok(());
        }
        self.inner.try_grow(additional)?;
        self.bytes = self.bytes.saturating_add(additional);
        Ok(())
    }
}

impl fmt::Debug for Reservation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Reservation")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn bounded_pool_admits_grows_and_releases() {
        let pool = BoundedPool::new(100);
        let mut r = Reservation::reserve(&pool, 40).unwrap();
        assert_eq!((r.bytes(), pool.live_bytes()), (40, 40));
        r.try_grow(50).unwrap();
        assert_eq!((r.bytes(), pool.live_bytes()), (90, 90));
        assert_eq!(
            Reservation::reserve(&pool, 11).unwrap_err(),
            MemoryError::busy(11, 100).with_available(10)
        );
        assert_eq!(
            r.try_grow(11).unwrap_err(),
            MemoryError::too_large(101, 100),
            "a reservation that can never fit is not transient"
        );
        assert_eq!(
            r.bytes(),
            90,
            "failed growth must not change the reservation"
        );
        assert_eq!(
            Reservation::reserve(&pool, 101).unwrap_err(),
            MemoryError::too_large(101, 100)
        );
        drop(r);
        assert_eq!(pool.live_bytes(), 0);
        assert_eq!(pool.peak_bytes(), 90);
    }

    #[test]
    fn unbounded_pool_never_rejects() {
        let mut r = Reservation::reserve(&Unbounded, u64::MAX).unwrap();
        r.try_grow(u64::MAX).unwrap();
    }

    struct HostPool {
        limit: u64,
        live: Arc<Mutex<u64>>,
    }

    struct HostReservation {
        limit: u64,
        live: Arc<Mutex<u64>>,
        held: u64,
    }

    impl MemoryReservation for HostReservation {
        fn try_grow(&mut self, additional: u64) -> Result<(), MemoryError> {
            let mut live = self.live.lock().unwrap();
            if *live + additional > self.limit {
                return Err(MemoryError::busy(self.held + additional, self.limit));
            }
            *live += additional;
            self.held += additional;
            Ok(())
        }
    }

    impl Drop for HostReservation {
        fn drop(&mut self) {
            *self.live.lock().unwrap() -= self.held;
        }
    }

    impl MemoryPool for HostPool {
        fn try_reserve(&self, bytes: u64) -> Result<Box<dyn MemoryReservation>, MemoryError> {
            let mut r = HostReservation {
                limit: self.limit,
                live: Arc::clone(&self.live),
                held: 0,
            };
            r.try_grow(bytes)?;
            Ok(Box::new(r))
        }
    }

    #[test]
    fn host_pool_admits_grows_and_releases_through_host() {
        let live = Arc::new(Mutex::new(0));
        let pool = HostPool {
            limit: 100,
            live: Arc::clone(&live),
        };
        let mut r = Reservation::reserve(&pool, 40).unwrap();
        r.try_grow(50).unwrap();
        assert_eq!((r.bytes(), *live.lock().unwrap()), (90, 90));
        assert!(r.try_grow(11).is_err());
        assert_eq!(r.bytes(), 90);
        drop(r);
        assert_eq!(*live.lock().unwrap(), 0);
    }

    #[test]
    fn blanket_memory_pool_impls_forward_to_inner() {
        let pool = BoundedPool::new(128);
        let pool_ref: &BoundedPool = &pool;
        let boxed: Box<dyn MemoryPool> = Box::new(pool.clone());
        let shared: Arc<dyn MemoryPool> = Arc::new(pool.clone());

        let r1 = Reservation::reserve(&pool_ref, 32).unwrap();
        let r2 = Reservation::reserve(&boxed, 32).unwrap();
        let r3 = Reservation::reserve(&shared, 32).unwrap();
        assert_eq!(pool.live_bytes(), 96);
        let err = Reservation::reserve(&shared, 64).unwrap_err();
        assert_eq!(err.available, Some(32));
        assert!(err.to_string().contains("32 bytes available"));
        drop((r1, r2, r3));
        assert_eq!(pool.live_bytes(), 0);
    }

    #[test]
    fn counter_reservation_try_grow_u64_overflow_is_too_large_not_busy() {
        let pool = BoundedPool::new(u64::MAX);
        let mut r = Reservation::reserve(&pool, 10).unwrap();
        let err = r.try_grow(u64::MAX).unwrap_err();
        assert_eq!(err, MemoryError::too_large(u64::MAX, u64::MAX));
        assert!(!err.transient, "u64 overflow is permanent, not transient");
        assert_eq!((r.bytes(), pool.live_bytes()), (10, 10));

        // Exact growth up to u64::MAX still succeeds.
        r.try_grow(u64::MAX - 10).unwrap();
        assert_eq!((r.bytes(), pool.live_bytes()), (u64::MAX, u64::MAX));
        assert_eq!(
            r.try_grow(1).unwrap_err(),
            MemoryError::too_large(u64::MAX, u64::MAX)
        );
        drop(r);
        assert_eq!(pool.live_bytes(), 0);

        // Overflow on a smaller pool limit also reports too_large.
        let small = BoundedPool::new(100);
        let mut sr = Reservation::reserve(&small, 10).unwrap();
        let serr = sr.try_grow(u64::MAX).unwrap_err();
        assert_eq!(serr, MemoryError::too_large(u64::MAX, 100));
        assert!(!serr.transient);
    }
}
