//! Phase 3 & Phase 4: Adaptive Dual-Tier JIT (`Tier-1` instant cold start ->
//! background `Tier-2` live hot-parameter constant specialization + aggressive
//! CPU inlining + L3 bit-exact E-Graph equality saturation + Octagon proof
//! elision + 4-wide SPMD native SIMD, published atomically with zero stutter).
//!
//! Controlled via `ENTELECHY_JIT_TIER2`:
//! - `async` (default): background daemon thread upgrades hot `Map` kernels
//!   asynchronously and publishes them atomically for the next frame.
//! - `sync`: runs the exact same Tier-2 pipeline synchronously on trigger
//!   (ideal for deterministic conformance testing and benchmarks).
//! - `off`: disables Tier-2 completely (runs Tier-1 only).

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread;

use cranelift_codegen::isa::TargetIsa;
use entelechy_abi::Value;
use entelechy_ir::egraph::{RewriteMode, SaturateLimits, optimize_with_egraph};
use entelechy_ir::{Mode, Validated};

use crate::{CodeMemo, Compiled, NoteLog, compile_memoized, frame, record_compile_note};

/// Maximum distinct specialized parameter snapshots retained per kernel.
const MAX_SPEC_VARIANTS: usize = 4;

/// Consecutive invocations with identical parameters before triggering
/// Tier-2 live specialization (in `async` mode).
const HOT_STREAK_ASYNC: u32 = 3;

/// Minimum element count per invocation to justify Tier-2 compilation.
const HOT_MIN_ELEMENTS: usize = 4_096;

/// Bounded background compile queue depth so bursts never pile up memory.
const MAX_PENDING_JOBS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tier2Mode {
    Async,
    Sync,
    Off,
}

pub(crate) fn tier2_mode() -> Tier2Mode {
    static MODE: OnceLock<Tier2Mode> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("ENTELECHY_JIT_TIER2").ok().as_deref() {
            Some("off") | Some("0") => Tier2Mode::Off,
            Some("sync") => Tier2Mode::Sync,
            _ => Tier2Mode::Async,
        },
    )
}

/// Stack-resident parameter word snapshot (avoids per-dispatch heap allocation
/// for 99.9% of kernels whose flattened parameters fit in 32 words = 128 B).
enum ParamWords {
    Inline { buf: [u32; 32], len: usize },
    Heap(Vec<u32>),
}

impl ParamWords {
    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn to_boxed(&self) -> Box<[u32]> {
        self.as_slice().to_vec().into_boxed_slice()
    }
}

/// Computes a deterministic bit-exact signature and zero-alloc word snapshot of
/// `params` (preserving `-0.0` vs `+0.0` and NaN payloads).
fn param_fingerprint(params: &[Value]) -> (u64, ParamWords) {
    if params.is_empty() {
        return (
            0,
            ParamWords::Inline {
                buf: [0; 32],
                len: 0,
            },
        );
    }
    let mut inline = [0u32; 32];
    let mut len = 0usize;
    let mut spill: Option<Vec<u32>> = None;
    for v in params {
        if let Some(vec) = &mut spill {
            v.push_words(vec);
            continue;
        }
        let mut tmp = [0u32; 16];
        let mut tmp_vec;
        let slice: &[u32] = match v {
            Value::Float(f) => {
                tmp[0] = f.to_bits();
                &tmp[..1]
            }
            Value::Int(i) => {
                tmp[0] = *i as u32;
                &tmp[..1]
            }
            Value::Bool(b) => {
                tmp[0] = u32::from(*b);
                &tmp[..1]
            }
            Value::Vec2(a) => {
                tmp[0] = a[0].to_bits();
                tmp[1] = a[1].to_bits();
                &tmp[..2]
            }
            Value::Vec3(a) => {
                tmp[0] = a[0].to_bits();
                tmp[1] = a[1].to_bits();
                tmp[2] = a[2].to_bits();
                &tmp[..3]
            }
            Value::Vec4(a) => {
                tmp[0] = a[0].to_bits();
                tmp[1] = a[1].to_bits();
                tmp[2] = a[2].to_bits();
                tmp[3] = a[3].to_bits();
                &tmp[..4]
            }
            Value::IVec2(a) => {
                tmp[0] = a[0] as u32;
                tmp[1] = a[1] as u32;
                &tmp[..2]
            }
            Value::IVec3(a) => {
                tmp[0] = a[0] as u32;
                tmp[1] = a[1] as u32;
                tmp[2] = a[2] as u32;
                &tmp[..3]
            }
            Value::IVec4(a) => {
                tmp[0] = a[0] as u32;
                tmp[1] = a[1] as u32;
                tmp[2] = a[2] as u32;
                tmp[3] = a[3] as u32;
                &tmp[..4]
            }
            _ => {
                tmp_vec = Vec::with_capacity(8);
                v.push_words(&mut tmp_vec);
                tmp_vec.as_slice()
            }
        };
        if len + slice.len() <= inline.len() {
            inline[len..len + slice.len()].copy_from_slice(slice);
            len += slice.len();
        } else {
            let mut vec = Vec::with_capacity(len + slice.len() + 16);
            vec.extend_from_slice(&inline[..len]);
            vec.extend_from_slice(slice);
            spill = Some(vec);
        }
    }
    let words = match spill {
        Some(v) => ParamWords::Heap(v),
        None => ParamWords::Inline { buf: inline, len },
    };
    let slice = words.as_slice();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    slice.len().hash(&mut h);
    slice.hash(&mut h);
    (h.finish(), words)
}

struct Variant {
    /// `None` for a parameter-independent generic Tier-2 build, or
    /// `Some((sig, words))` for a live parameter-specialized Tier-2 build.
    key: Option<(u64, Box<[u32]>)>,
    compiled: Arc<Compiled>,
}

struct Tracker {
    last_sig: u64,
    last_words: Box<[u32]>,
    streak: u32,
    /// Parameter signatures already compiled or currently in flight.
    submitted: Vec<u64>,
}

/// Per-`Lazy` Tier-2 adaptive state.
pub(crate) struct Tier2State {
    has_any: AtomicBool,
    variants: RwLock<Vec<Variant>>,
    tracker: Mutex<Tracker>,
}

impl Tier2State {
    pub(crate) fn new() -> Self {
        Self {
            has_any: AtomicBool::new(false),
            variants: RwLock::new(Vec::new()),
            tracker: Mutex::new(Tracker {
                last_sig: 0,
                last_words: Box::new([]),
                streak: 0,
                submitted: Vec::new(),
            }),
        }
    }

    pub(crate) fn has_published(&self) -> bool {
        self.has_any.load(Ordering::Acquire)
    }

    /// Fast lookup of a ready Tier-2 build matching `params`, plus
    /// lightweight hotness tracking that triggers background Tier-2
    /// upgrade once a `Map` kernel proves hot and parameter-stable.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lookup_or_schedule(
        self: &Arc<Self>,
        source: &Arc<Validated>,
        isa: &Arc<dyn TargetIsa>,
        memo: &Arc<CodeMemo>,
        notes: &Arc<NoteLog>,
        kernel_id: &str,
        params: &[Value],
        elements: usize,
    ) -> Option<Arc<Compiled>> {
        let mode = tier2_mode();
        if mode == Tier2Mode::Off || source.manifest.mode != Mode::Map {
            return None;
        }
        let has_params = !source.manifest.params.is_empty();
        let (sig, words) = if has_params {
            param_fingerprint(params)
        } else {
            (
                0,
                ParamWords::Inline {
                    buf: [0; 32],
                    len: 0,
                },
            )
        };
        let word_slice = words.as_slice();

        // 1. Hot-path hit check (zero-alloc; uncontended read lock only when ready).
        if self.has_any.load(Ordering::Acquire) {
            let guard = self
                .variants
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for v in guard.iter() {
                match &v.key {
                    None if !has_params => return Some(Arc::clone(&v.compiled)),
                    Some((s, w)) if has_params && *s == sig && w.as_ref() == word_slice => {
                        return Some(Arc::clone(&v.compiled));
                    }
                    _ => {}
                }
            }
        }

        // 2. Hotness / parameter stability tracking.
        if mode == Tier2Mode::Async && elements < HOT_MIN_ELEMENTS {
            return None;
        }
        let needed_streak = match mode {
            Tier2Mode::Sync => 1,
            Tier2Mode::Async => HOT_STREAK_ASYNC,
            Tier2Mode::Off => return None,
        };

        let should_compile = {
            let mut tr = self
                .tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if tr.submitted.contains(&sig) {
                false
            } else {
                if tr.last_sig == sig && tr.last_words.as_ref() == word_slice {
                    tr.streak = tr.streak.saturating_add(1);
                } else {
                    tr.last_sig = sig;
                    tr.last_words = words.to_boxed();
                    tr.streak = 1;
                }
                if tr.streak >= needed_streak {
                    if tr.submitted.len() >= MAX_SPEC_VARIANTS * 2 {
                        tr.submitted.remove(0);
                    }
                    tr.submitted.push(sig);
                    true
                } else {
                    false
                }
            }
        };

        if !should_compile {
            return None;
        }

        let fixed: Vec<(u32, Value)> = if has_params {
            params
                .iter()
                .enumerate()
                .map(|(i, v)| (i as u32, v.clone()))
                .collect()
        } else {
            Vec::new()
        };
        let key = has_params.then(|| (sig, words.to_boxed()));

        if mode == Tier2Mode::Sync {
            if let Some(compiled) = build_tier2(source, isa, memo, &fixed) {
                record_compile_note(notes, kernel_id, "tier2", &compiled.report);
                self.publish(key, Arc::clone(&compiled));
                return Some(compiled);
            }
            return None;
        }

        enqueue_tier2(Tier2Job {
            state: Arc::clone(self),
            source: Arc::clone(source),
            isa: Arc::clone(isa),
            memo: Arc::clone(memo),
            notes: Arc::clone(notes),
            kernel_id: kernel_id.to_owned(),
            fixed,
            key,
        });
        None
    }

    fn publish(&self, key: Option<(u64, Box<[u32]>)>, compiled: Arc<Compiled>) {
        let mut guard = self
            .variants
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= MAX_SPEC_VARIANTS {
            guard.remove(0);
        }
        guard.push(Variant { key, compiled });
        self.has_any.store(true, Ordering::Release);
    }
}

struct Tier2Job {
    state: Arc<Tier2State>,
    source: Arc<Validated>,
    isa: Arc<dyn TargetIsa>,
    memo: Arc<CodeMemo>,
    notes: Arc<NoteLog>,
    kernel_id: String,
    fixed: Vec<(u32, Value)>,
    key: Option<(u64, Box<[u32]>)>,
}

struct CompilerQueue {
    queue: Mutex<VecDeque<Tier2Job>>,
    cv: Condvar,
}

fn background_queue() -> &'static Arc<CompilerQueue> {
    static QUEUE: OnceLock<Arc<CompilerQueue>> = OnceLock::new();
    QUEUE.get_or_init(|| {
        let q = Arc::new(CompilerQueue {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        });
        let worker_q = Arc::clone(&q);
        let _ = thread::Builder::new()
            .name("entelechy-jit-tier2".into())
            .spawn(move || {
                loop {
                    let job = {
                        let mut guard = worker_q
                            .queue
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        while guard.is_empty() {
                            guard = worker_q
                                .cv
                                .wait(guard)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                        guard.pop_front()
                    };
                    if let Some(job) = job
                        && let Some(compiled) =
                            build_tier2(&job.source, &job.isa, &job.memo, &job.fixed)
                    {
                        record_compile_note(&job.notes, &job.kernel_id, "tier2", &compiled.report);
                        job.state.publish(job.key, compiled);
                    }
                }
            });
        q
    })
}

fn enqueue_tier2(job: Tier2Job) {
    let q = background_queue();
    let mut guard = q
        .queue
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() >= MAX_PENDING_JOBS {
        guard.pop_front();
    }
    guard.push_back(job);
    q.cv.notify_one();
}

/// Runs the full bit-exact Tier-2 optimization pipeline:
/// 1. Live hot-parameter constant specialization (`specialize_live_params`)
/// 2. Aggressive CPU function inlining (`optimize_for_cpu`)
/// 3. L3 bit-exact E-Graph equality saturation (`RewriteMode::Exact`)
/// 4. Octagon proof elision + 4-wide SPMD native SIMD via shared `CodeMemo`
///
/// Returns `None` when neither live parameter specialization nor Exact E-Graph
/// rewriting improved the IR beyond Tier-1, preserving Tier-1's shared L1i
/// instruction-cache footprint and zero dispatch overhead.
fn build_tier2(
    source: &Validated,
    isa: &Arc<dyn TargetIsa>,
    memo: &Arc<CodeMemo>,
    fixed: &[(u32, Value)],
) -> Option<Arc<Compiled>> {
    let mut transformed = false;
    // Step 1 & 2: specialize live params + aggressive CPU inline.
    let mut current: Validated = if !fixed.is_empty()
        && let Some(spec) = entelechy_ir::specialize_live_params(source, fixed)
        && let Ok(v) = entelechy_ir::validate(spec)
        && frame::bound(&v) <= frame::MAX_FRAME_BYTES
    {
        transformed = true;
        v
    } else if !source.functions.is_empty() {
        let opt = entelechy_ir::optimize_for_cpu((**source).clone());
        match entelechy_ir::validate(opt) {
            Ok(v) if frame::bound(&v) <= frame::MAX_FRAME_BYTES => v,
            _ => source.clone(),
        }
    } else {
        source.clone()
    };

    // Step 3: bit-exact monotonic-cost E-Graph rewriting (bounded so
    // background compile stays within a few milliseconds).
    let limits = SaturateLimits {
        max_iters: 6,
        max_nodes: 2_000,
        max_eclasses: 1_000,
    };
    if let Ok(res) = optimize_with_egraph(&current, RewriteMode::Exact, limits)
        && res.cost_after < res.cost_before
        && frame::bound(&res.module) <= frame::MAX_FRAME_BYTES
    {
        current = res.module;
        transformed = true;
    }

    if !transformed {
        return None;
    }

    // Step 4: Octagon proof elision + Cranelift + 4-wide SPMD SIMD codegen,
    // deduplicated in `CodeMemo` so identical sibling graph nodes share L1i.
    // Pass `source` as conservative un-inlined fallback when `current` dropped
    // helper boundaries via aggressive inlining.
    let conservative = (current.functions.len() < source.functions.len()).then_some(source);
    compile_memoized(memo, &current, conservative, isa).ok()
}
