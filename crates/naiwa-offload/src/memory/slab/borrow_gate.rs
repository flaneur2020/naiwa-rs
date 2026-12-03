//! Synchronization gate coordinating cache slot fills against prefill-stream slab borrows.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

/// Per-provider gate coordinating cache slot fills against prefill-stream slab borrows.
///
/// Replaces process-global `BORROWED`/`ACCESS` statics so each provider owns an isolated gate.
/// Lock order: `access` -> `Layers::lent` -> `CachedLayer::state` -> `Slot::storage`.
#[derive(Default)]
pub(crate) struct BorrowGate {
    borrowed: AtomicBool,
    access: Mutex<()>,
}

impl BorrowGate {
    /// Held by a fill from the gate check through copy queueing and slot publication.
    #[inline]
    pub(crate) fn lock_access(&self) -> MutexGuard<'_, ()> {
        self.access.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Non-blocking [`Self::lock_access`] for token-thread callers (e.g. promotion) that must
    /// never block behind a lookahead fill spinning in `wait_for_readers`.
    #[inline]
    pub(crate) fn try_lock_access(&self) -> Option<MutexGuard<'_, ()>> {
        self.access.try_lock().ok()
    }

    /// Mark the slab as borrowed (or released) for a chunk.
    #[inline]
    pub(crate) fn set_borrowed(&self, on: bool) {
        self.borrowed.store(on, Ordering::Release);
    }

    /// Whether a prefill chunk currently owns the borrowed slab range.
    #[inline]
    pub(crate) fn borrowed(&self) -> bool {
        self.borrowed.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::BorrowGate;

    #[test]
    fn borrow_gate_tracks_flag_and_try_lock_contention() {
        let gate = BorrowGate::default();
        assert!(!gate.borrowed());
        {
            let _guard = gate.lock_access();
            assert!(gate.try_lock_access().is_none());
            gate.set_borrowed(true);
            assert!(gate.borrowed());
        }
        assert!(gate.try_lock_access().is_some());
        gate.set_borrowed(false);
        assert!(!gate.borrowed());
    }
}
