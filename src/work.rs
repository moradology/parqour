//! Cooperative working-memory admission and cancellation primitives.
//!
//! These are optional hooks for hosts that want to bound transient decode memory or abort long
//! decodes. Passing `None` (or a default [`CancelProbe`]) disables both.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Owner side of a cancellation flag. Dropping an armed trigger cancels its probes.
#[derive(Debug, Default)]
pub struct CancelTrigger(std::sync::OnceLock<Arc<AtomicBool>>);

impl CancelTrigger {
    /// Obtain a read-only handle for a worker.
    pub fn probe(&self) -> CancelProbe {
        CancelProbe(Source::Flag(self.0.get_or_init(Default::default).clone()))
    }

    /// End a completed request without signalling its workers.
    pub fn disarm(mut self) {
        self.0.take();
    }
}

impl Drop for CancelTrigger {
    fn drop(&mut self) {
        if let Some(flag) = self.0.get() {
            flag.store(true, Ordering::Release);
        }
    }
}

/// Read-only cancellation checkpoint. The default probe is inert.
#[derive(Clone, Debug, Default)]
pub struct CancelProbe(Source);

#[derive(Clone, Default)]
enum Source {
    #[default]
    Inert,
    Flag(Arc<AtomicBool>),
    Callback(Arc<dyn Fn() -> bool + Send + Sync>),
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Inert => f.write_str("Inert"),
            Self::Flag(flag) => f.debug_tuple("Flag").field(flag).finish(),
            Self::Callback(_) => f.write_str("Callback(..)"),
        }
    }
}

impl CancelProbe {
    /// Build a probe from a host-provided predicate that returns `true` once the work should
    /// stop. This lets a host reuse its own cancellation primitive instead of [`CancelTrigger`].
    pub fn from_fn(is_cancelled: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self(Source::Callback(Arc::new(is_cancelled)))
    }

    /// Returns [`WorkError::Cancelled`] if the owning trigger was dropped while armed (or the
    /// [`CancelProbe::from_fn`] predicate reports cancellation).
    pub fn check(&self) -> Result<(), WorkError> {
        let cancelled = match &self.0 {
            Source::Inert => false,
            Source::Flag(flag) => flag.load(Ordering::Acquire),
            Source::Callback(f) => f(),
        };
        if cancelled {
            Err(WorkError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Failure during working-memory admission or cooperative execution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum WorkError {
    /// The request owning this work ended early.
    Cancelled,
    /// A single operation's demand exceeds the entire configured budget.
    TooLarge {
        /// Bytes requested.
        needed: u64,
        /// Total configured budget in bytes.
        limit: u64,
    },
    /// The operation fits the budget in isolation but not enough headroom is free right now.
    Busy {
        /// Bytes requested.
        needed: u64,
        /// Bytes free at the moment of rejection.
        available: u64,
        /// Total configured budget in bytes.
        limit: u64,
    },
}

impl fmt::Display for WorkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("work cancelled"),
            Self::TooLarge { needed, limit } => write!(
                f,
                "working-memory demand ({needed} bytes) exceeds configured limit ({limit} bytes)"
            ),
            Self::Busy {
                needed,
                available,
                limit,
            } => write!(
                f,
                "working-memory budget busy: need {needed} bytes, {available} of {limit} bytes available"
            ),
        }
    }
}

impl std::error::Error for WorkError {}

/// Host-provided admission control, for sharing one process-wide budget with this crate.
///
/// Implement this and wrap it with [`WorkingMemoryBudget::from_backend`] to make decoding draw
/// from the host's own accounting instead of the built-in counter.
pub trait MemoryBackend: Send + Sync + fmt::Debug {
    /// Fail-fast reservation of `bytes`. Dropping the returned grant releases them.
    fn try_acquire(&self, bytes: u64) -> Result<Box<dyn MemoryGrant>, WorkError>;
}

/// An RAII reservation handed out by a [`MemoryBackend`]. Dropping it releases the bytes.
pub trait MemoryGrant: Send + Sync + fmt::Debug {
    /// Grow the reservation to `target_bytes` in total. Only called with a larger target.
    fn try_grow_to(&mut self, target_bytes: u64) -> Result<(), WorkError>;
}

/// Shared, lock-free transient working-memory budget.
#[derive(Debug)]
pub struct WorkingMemoryBudget {
    limit_bytes: u64,
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    backend: Option<Arc<dyn MemoryBackend>>,
}

impl WorkingMemoryBudget {
    /// Create a budget enforcing a hard ceiling of `limit_bytes`.
    pub fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            live_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            backend: None,
        }
    }

    /// A budget whose admission is delegated to a host [`MemoryBackend`].
    ///
    /// The built-in counters are unused: [`Self::limit_bytes`] reports `u64::MAX` and
    /// [`Self::live_bytes`] / [`Self::peak_bytes`] stay `0`; the backend owns the accounting.
    pub fn from_backend(backend: Arc<dyn MemoryBackend>) -> Self {
        Self {
            backend: Some(backend),
            ..Self::unlimited()
        }
    }

    /// A budget that never rejects.
    pub fn unlimited() -> Self {
        Self::new(u64::MAX)
    }

    /// Configured ceiling in bytes.
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Bytes currently reserved.
    pub fn live_bytes(&self) -> u64 {
        self.live_bytes.load(Ordering::Acquire)
    }

    /// High-water mark of reserved bytes.
    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(Ordering::Relaxed)
    }

    /// Fail-fast reservation of `bytes`, returning an RAII lease.
    pub fn try_acquire(self: &Arc<Self>, bytes: u64) -> Result<WorkingMemoryLease, WorkError> {
        if let Some(backend) = &self.backend {
            return Ok(WorkingMemoryLease {
                budget: None,
                grant: Some(backend.try_acquire(bytes)?),
                bytes,
            });
        }
        if bytes != 0 {
            self.reserve(bytes, bytes)?;
        }
        Ok(WorkingMemoryLease {
            budget: Some(Arc::clone(self)),
            grant: None,
            bytes,
        })
    }

    fn reserve(&self, delta: u64, total_needed: u64) -> Result<(), WorkError> {
        if total_needed > self.limit_bytes {
            return Err(WorkError::TooLarge {
                needed: total_needed,
                limit: self.limit_bytes,
            });
        }
        let mut cur = self.live_bytes.load(Ordering::Acquire);
        loop {
            let next = match cur.checked_add(delta) {
                Some(n) if n <= self.limit_bytes => n,
                _ => {
                    return Err(WorkError::Busy {
                        needed: total_needed,
                        available: self.limit_bytes.saturating_sub(cur),
                        limit: self.limit_bytes,
                    });
                }
            };
            match self.live_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.peak_bytes.fetch_max(next, Ordering::Relaxed);
                    return Ok(());
                }
                Err(observed) => cur = observed,
            }
        }
    }

    fn release(&self, bytes: u64) {
        if bytes != 0 {
            self.live_bytes.fetch_sub(bytes, Ordering::AcqRel);
        }
    }
}

/// Movable RAII lease over bytes reserved from a [`WorkingMemoryBudget`].
#[derive(Debug)]
pub struct WorkingMemoryLease {
    budget: Option<Arc<WorkingMemoryBudget>>,
    grant: Option<Box<dyn MemoryGrant>>,
    bytes: u64,
}

impl WorkingMemoryLease {
    /// Inert zero-byte lease with no backing budget.
    pub const fn inert() -> Self {
        Self {
            budget: None,
            grant: None,
            bytes: 0,
        }
    }

    /// Bytes currently held.
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Grow to `target_bytes`, reserving only the delta. No-op if already at least that large.
    pub fn try_grow_to(&mut self, target_bytes: u64) -> Result<(), WorkError> {
        if target_bytes <= self.bytes {
            return Ok(());
        }
        if let Some(grant) = &mut self.grant {
            grant.try_grow_to(target_bytes)?;
        } else if let Some(budget) = &self.budget {
            budget.reserve(target_bytes - self.bytes, target_bytes)?;
        }
        self.bytes = target_bytes;
        Ok(())
    }
}

impl Drop for WorkingMemoryLease {
    fn drop(&mut self) {
        if let Some(budget) = &self.budget {
            budget.release(self.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn probe_from_fn_reports_cancellation() {
        let flag = Arc::new(AtomicBool::new(false));
        let probe = {
            let flag = Arc::clone(&flag);
            CancelProbe::from_fn(move || flag.load(Ordering::Acquire))
        };
        assert_eq!(probe.check(), Ok(()));
        flag.store(true, Ordering::Release);
        assert_eq!(probe.clone().check(), Err(WorkError::Cancelled));
    }

    #[derive(Debug)]
    struct CountingBackend {
        limit: u64,
        live: Arc<Mutex<u64>>,
    }

    #[derive(Debug)]
    struct CountingGrant {
        limit: u64,
        live: Arc<Mutex<u64>>,
        held: u64,
    }

    impl CountingGrant {
        fn grow(&mut self, target: u64) -> Result<(), WorkError> {
            let mut live = self.live.lock().unwrap();
            let delta = target - self.held;
            if *live + delta > self.limit {
                return Err(WorkError::Busy {
                    needed: target,
                    available: self.limit - *live,
                    limit: self.limit,
                });
            }
            *live += delta;
            self.held = target;
            Ok(())
        }
    }

    impl MemoryBackend for CountingBackend {
        fn try_acquire(&self, bytes: u64) -> Result<Box<dyn MemoryGrant>, WorkError> {
            let mut grant = CountingGrant {
                limit: self.limit,
                live: Arc::clone(&self.live),
                held: 0,
            };
            grant.grow(bytes)?;
            Ok(Box::new(grant))
        }
    }

    impl MemoryGrant for CountingGrant {
        fn try_grow_to(&mut self, target_bytes: u64) -> Result<(), WorkError> {
            self.grow(target_bytes)
        }
    }

    impl Drop for CountingGrant {
        fn drop(&mut self) {
            *self.live.lock().unwrap() -= self.held;
        }
    }

    #[test]
    fn backend_budget_admits_grows_and_releases_through_host() {
        let live = Arc::new(Mutex::new(0));
        let budget = Arc::new(WorkingMemoryBudget::from_backend(Arc::new(
            CountingBackend {
                limit: 100,
                live: Arc::clone(&live),
            },
        )));
        let mut lease = budget.try_acquire(40).unwrap();
        assert_eq!((lease.bytes(), *live.lock().unwrap()), (40, 40));
        lease.try_grow_to(90).unwrap();
        assert_eq!((lease.bytes(), *live.lock().unwrap()), (90, 90));
        assert!(matches!(
            budget.try_acquire(11),
            Err(WorkError::Busy { .. })
        ));
        assert!(lease.try_grow_to(101).is_err());
        assert_eq!(lease.bytes(), 90, "failed growth must not change the lease");
        drop(lease);
        assert_eq!(*live.lock().unwrap(), 0);
    }
}
