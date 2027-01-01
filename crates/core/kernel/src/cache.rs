//! Content-addressed compiled pipeline cache keyed by semantic [`IrHash`].
//!
//! Alpha-equivalent Kernels (differing only in `KernelId`, comments, local
//! binding names, port/parameter names, struct/field names, or helper names)
//! compute the exact same [`IrHash`] and reuse the already-prepared backend
//! pipeline in O(1) without recompiling WGSL, native machine code, or bytecode.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use entelechy_ir::{IrHash, Validated};
use entelechy_rules::Prepared;

/// Upper bound on cached prepared pipelines per backend to keep memory bounded.
const MAX_ENTRIES: usize = 2048;

/// Snapshot of content-addressed pipeline cache telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PreparedCacheStats {
    /// Preparations satisfied by an existing semantically identical pipeline.
    pub hits: u64,
    /// Preparations that invoked backend compilation on a cache miss.
    pub misses: u64,
    /// Distinct semantic hashes currently cached for the main backend.
    pub main_entries: usize,
    /// Distinct semantic hashes currently cached for the ordered backend.
    pub ordered_entries: usize,
}

/// Cached main-backend preparation paired with the work-accounted module that
/// built it so `Backend::execute(prepared, run, ...)` always sees matching IR.
#[derive(Clone)]
pub(crate) struct CachedMain {
    pub(crate) run: Validated,
    pub(crate) prepared: Arc<dyn Prepared>,
}

#[derive(Default)]
struct State {
    main: HashMap<IrHash, CachedMain>,
    main_order: VecDeque<IrHash>,
    routed: HashMap<IrHash, CachedMain>,
    routed_order: VecDeque<IrHash>,
    ordered: HashMap<IrHash, Arc<dyn Prepared>>,
    ordered_order: VecDeque<IrHash>,
}

/// Thread-safe per-`Runtime` cache of backend-prepared pipelines keyed by
/// semantic [`IrHash`]. Clones share the same underlying maps and counters.
#[derive(Clone, Default)]
pub(crate) struct PreparedCache {
    state: Arc<Mutex<State>>,
    hits: Arc<AtomicU64>,
    misses: Arc<AtomicU64>,
}

impl PreparedCache {
    pub(crate) fn get_main(&self, hash: IrHash) -> Option<CachedMain> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let found = state.main.get(&hash).cloned();
        if found.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    pub(crate) fn record_miss(&self) {
        self.misses.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn insert_main(&self, hash: IrHash, entry: CachedMain) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.main.insert(hash, entry).is_none() {
            state.main_order.push_back(hash);
            while state.main.len() > MAX_ENTRIES {
                if let Some(oldest) = state.main_order.pop_front() {
                    state.main.remove(&oldest);
                } else {
                    break;
                }
            }
        }
    }

    pub(crate) fn get_routed(&self, hash: IrHash) -> Option<CachedMain> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let found = state.routed.get(&hash).cloned();
        if found.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    pub(crate) fn insert_routed(&self, hash: IrHash, entry: CachedMain) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.routed.insert(hash, entry).is_none() {
            state.routed_order.push_back(hash);
            while state.routed.len() > MAX_ENTRIES {
                if let Some(oldest) = state.routed_order.pop_front() {
                    state.routed.remove(&oldest);
                } else {
                    break;
                }
            }
        }
    }

    pub(crate) fn invalidate_main(&self, hash: IrHash) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.main.remove(&hash);
    }

    pub(crate) fn get_ordered(&self, hash: IrHash) -> Option<Arc<dyn Prepared>> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.ordered.get(&hash).cloned()
    }

    pub(crate) fn insert_ordered(&self, hash: IrHash, prepared: Arc<dyn Prepared>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.ordered.insert(hash, prepared).is_none() {
            state.ordered_order.push_back(hash);
            while state.ordered.len() > MAX_ENTRIES {
                if let Some(oldest) = state.ordered_order.pop_front() {
                    state.ordered.remove(&oldest);
                } else {
                    break;
                }
            }
        }
    }

    pub(crate) fn stats(&self) -> PreparedCacheStats {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PreparedCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            main_entries: state.main.len(),
            ordered_entries: state.routed.len() + state.ordered.len(),
        }
    }
}
