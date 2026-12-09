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
        CancelProbe(Some(self.0.get_or_init(Default::default).clone()))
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
pub struct CancelProbe(Option<Arc<AtomicBool>>);

impl CancelProbe {
    /// Returns [`WorkError::Cancelled`] if the owning trigger was dropped while armed.
    pub fn check(&self) -> Result<(), WorkError> {
        if self
            .0
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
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

/// Shared, lock-free transient working-memory budget.
#[derive(Debug)]
pub struct WorkingMemoryBudget {
    limit_bytes: u64,
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
}

impl WorkingMemoryBudget {
    /// Create a budget enforcing a hard ceiling of `limit_bytes`.
    pub fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            live_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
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
        if bytes != 0 {
            self.reserve(bytes, bytes)?;
        }
        Ok(WorkingMemoryLease {
            budget: Some(Arc::clone(self)),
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
    bytes: u64,
}

impl WorkingMemoryLease {
    /// Inert zero-byte lease with no backing budget.
    pub const fn inert() -> Self {
        Self {
            budget: None,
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
        if let Some(budget) = &self.budget {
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
