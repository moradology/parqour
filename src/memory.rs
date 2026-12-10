//! Working-memory admission: a two-method pool trait hosts implement to share one budget.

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
    /// `true` when the request fits `limit` in isolation and only failed because other
    /// reservations hold memory right now (retry later); `false` when it can never fit.
    pub transient: bool,
}

impl MemoryError {
    /// A request that can never fit `limit`.
    pub const fn too_large(needed: u64, limit: u64) -> Self {
        Self {
            needed,
            limit,
            transient: false,
        }
    }

    /// A request that fits `limit` but not the headroom available right now.
    pub const fn busy(needed: u64, limit: u64) -> Self {
        Self {
            needed,
            limit,
            transient: true,
        }
    }
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { needed, limit, .. } = self;
        if self.transient {
            write!(
                f,
                "working memory busy: {needed} bytes requested, limit {limit} bytes"
            )
        } else {
            write!(
                f,
                "working memory exceeded: {needed} bytes requested, limit {limit} bytes"
            )
        }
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
                .ok_or(MemoryError::busy(total, self.limit))?;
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
    pub fn limit(&self) -> u64 {
        self.0.limit
    }

    /// Bytes currently reserved.
    pub fn live_bytes(&self) -> u64 {
        self.0.live.load(Ordering::Acquire)
    }

    /// High-water mark of reserved bytes.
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
        let total = self.bytes.saturating_add(additional);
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
            MemoryError::busy(11, 100)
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
}
