//! Zero-dependency resident work-stealing thread pool for native JIT execution.
//!
//! Replaces per-invocation `std::thread::scope` OS thread creation with
//! cache-line-aligned resident worker slots using adaptive short spin-waiting
//! before sleeping on a `Condvar`. Hot frame loops (such as 40-pass Jacobi
//! fluid solves) wake workers in sub-microsecond latency without syscalls,
//! while idle sessions sleep at 0% CPU.
//!
//! Re-entrant calls from inside a pool worker, or concurrent calls while
//! another thread owns the pool dispatch lock, execute inline on the caller
//! thread so deadlocks are structurally impossible.

#[cfg(any(not(target_arch = "wasm32"), target_feature = "atomics"))]
mod native {
    use std::any::Any;
    use std::cell::{Cell, UnsafeCell};
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread;

    /// Brief spin iterations before a worker parks on its condvar.
    /// Tuned to span inter-node gaps in tight multi-pass graphs (~60-120 us)
    /// without burning CPU when idle.
    const WORKER_SPIN_ITERS: u32 = 4_000;

    /// Brief spin iterations while the caller awaits straggler workers.
    const CALLER_SPIN_ITERS: u32 = 2_000;

    thread_local! {
        static IN_POOL: Cell<bool> = const { Cell::new(false) };
    }

    struct Job {
        next: AtomicUsize,
        count: usize,
        run: unsafe fn(*const (), usize),
        env: *const (),
    }

    // `Job` is shared across workers only for the exact lifetime bounded by
    // the caller waiting until every dispatched slot reaches `done_gen == gen`.
    unsafe impl Sync for Job {}

    #[repr(align(64))]
    struct WorkerSlot {
        job: AtomicPtr<Job>,
        epoch: AtomicU64,
        done_epoch: AtomicU64,
        sleeping: AtomicBool,
        wake_lock: Mutex<()>,
        wake_cv: Condvar,
        panic: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    }

    impl WorkerSlot {
        fn new() -> Self {
            Self {
                job: AtomicPtr::new(ptr::null_mut()),
                epoch: AtomicU64::new(0),
                done_epoch: AtomicU64::new(0),
                sleeping: AtomicBool::new(false),
                wake_lock: Mutex::new(()),
                wake_cv: Condvar::new(),
                panic: Mutex::new(None),
            }
        }
    }

    struct Pool {
        dispatch_lock: Mutex<()>,
        workers: Vec<Arc<WorkerSlot>>,
    }

    fn worker_loop(slot: Arc<WorkerSlot>) {
        IN_POOL.with(|flag| flag.set(true));
        let mut seen = 0u64;
        loop {
            // Fast path: brief spin-wait for back-to-back graph nodes.
            let mut target = slot.epoch.load(Ordering::Acquire);
            if target == seen {
                for _ in 0..WORKER_SPIN_ITERS {
                    std::hint::spin_loop();
                    target = slot.epoch.load(Ordering::Acquire);
                    if target != seen {
                        break;
                    }
                }
            }
            if target == seen {
                let mut guard = slot
                    .wake_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                slot.sleeping.store(true, Ordering::SeqCst);
                loop {
                    target = slot.epoch.load(Ordering::SeqCst);
                    if target != seen {
                        break;
                    }
                    guard = slot
                        .wake_cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                slot.sleeping.store(false, Ordering::Relaxed);
            }

            let job_ptr = slot.job.load(Ordering::Acquire);
            if !job_ptr.is_null() {
                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    let job = unsafe { &*job_ptr };
                    loop {
                        let idx = job.next.fetch_add(1, Ordering::Relaxed);
                        if idx >= job.count {
                            break;
                        }
                        unsafe { (job.run)(job.env, idx) };
                    }
                }));
                if let Err(payload) = outcome {
                    let mut p = slot
                        .panic
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if p.is_none() {
                        *p = Some(payload);
                    }
                }
            }

            seen = target;
            slot.done_epoch.store(seen, Ordering::Release);
        }
    }

    fn global_pool() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        POOL.get_or_init(|| {
            let worker_count = entelechy_rules::cores().saturating_sub(1);
            let mut workers = Vec::with_capacity(worker_count);
            for i in 0..worker_count {
                let slot = Arc::new(WorkerSlot::new());
                let worker_slot = Arc::clone(&slot);
                if thread::Builder::new()
                    .name(format!("entelechy-jit-{i}"))
                    .spawn(move || worker_loop(worker_slot))
                    .is_ok()
                {
                    workers.push(slot);
                }
            }
            Pool {
                dispatch_lock: Mutex::new(()),
                workers,
            }
        })
    }

    struct ResultSlot<R>(UnsafeCell<Option<R>>);
    unsafe impl<R: Send> Sync for ResultSlot<R> {}

    /// Runs `f(0..count)` across up to `max_workers` resident threads (including
    /// the caller) using dynamic atomic work-stealing, returning results in
    /// exact index order `0..count`.
    pub(crate) fn parallel_for<R, F>(count: usize, max_workers: usize, f: F) -> Vec<R>
    where
        R: Send,
        F: Fn(usize) -> R + Sync,
    {
        if count == 0 {
            return Vec::new();
        }
        if count == 1 || max_workers <= 1 || IN_POOL.with(Cell::get) {
            return (0..count).map(f).collect();
        }
        let pool = global_pool();
        let active_workers = max_workers
            .saturating_sub(1)
            .min(pool.workers.len())
            .min(count.saturating_sub(1));
        if active_workers == 0 {
            return (0..count).map(f).collect();
        }
        let Ok(_guard) = pool.dispatch_lock.try_lock() else {
            return (0..count).map(f).collect();
        };

        let mut slots: Vec<ResultSlot<R>> = (0..count)
            .map(|_| ResultSlot(UnsafeCell::new(None)))
            .collect();

        struct Env<'a, R, F> {
            f: &'a F,
            slots: *const ResultSlot<R>,
        }

        unsafe fn trampoline<R, F>(env: *const (), idx: usize)
        where
            F: Fn(usize) -> R + Sync,
        {
            let env = unsafe { &*(env as *const Env<'_, R, F>) };
            let value = (env.f)(idx);
            // Each index `idx` is claimed by at most one thread via `next.fetch_add(1)`.
            unsafe { *(*env.slots.add(idx)).0.get() = Some(value) };
        }

        let env = Env {
            f: &f,
            slots: slots.as_ptr(),
        };
        let job = Job {
            next: AtomicUsize::new(0),
            count,
            run: trampoline::<R, F>,
            env: (&env as *const Env<'_, R, F>).cast::<()>(),
        };

        let mut targets = [0u64; 128];
        let active_workers = active_workers.min(targets.len());
        let job_ptr = (&job as *const Job).cast_mut();

        for (i, slot) in pool.workers[..active_workers].iter().enumerate() {
            let next_epoch = slot.epoch.load(Ordering::Relaxed).wrapping_add(1);
            targets[i] = next_epoch;
            slot.job.store(job_ptr, Ordering::Release);
            slot.epoch.store(next_epoch, Ordering::SeqCst);
            if slot.sleeping.load(Ordering::SeqCst) {
                let _wake = slot
                    .wake_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                slot.wake_cv.notify_one();
            }
        }

        // Caller participates as worker 0; catch unwind so we always join all
        // workers before `job` and `env` leave the stack.
        let caller_outcome = catch_unwind(AssertUnwindSafe(|| {
            loop {
                let idx = job.next.fetch_add(1, Ordering::Relaxed);
                if idx >= count {
                    break;
                }
                unsafe { trampoline::<R, F>(job.env, idx) };
            }
        }));

        // Wait until every dispatched worker finishes touching `job`.
        let mut first_panic: Option<Box<dyn Any + Send + 'static>> = caller_outcome.err();
        for (i, slot) in pool.workers[..active_workers].iter().enumerate() {
            let target = targets[i];
            let mut spins = 0u32;
            while slot.done_epoch.load(Ordering::Acquire) != target {
                if spins < CALLER_SPIN_ITERS {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                }
            }
            slot.job.store(ptr::null_mut(), Ordering::Relaxed);
            if let Some(payload) = slot
                .panic
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                && first_panic.is_none()
            {
                first_panic = Some(payload);
            }
        }

        if let Some(payload) = first_panic {
            resume_unwind(payload);
        }

        slots
            .drain(..)
            .map(|slot| slot.0.into_inner().expect("every task index ran"))
            .collect()
    }

    /// Runs `f(chunk_index, chunk)` in parallel over disjoint mutable slices.
    pub(crate) fn parallel_chunks_mut<T, R, F>(
        slice: &mut [T],
        chunk_len: usize,
        max_workers: usize,
        f: F,
    ) -> Vec<R>
    where
        T: Send,
        R: Send,
        F: Fn(usize, &mut [T]) -> R + Sync,
    {
        if slice.is_empty() || chunk_len == 0 {
            return Vec::new();
        }
        let count = slice.len().div_ceil(chunk_len);
        if count <= 1 || max_workers <= 1 {
            return slice
                .chunks_mut(chunk_len)
                .enumerate()
                .map(|(i, c)| f(i, c))
                .collect();
        }
        let base = slice.as_mut_ptr() as usize;
        let total_len = slice.len();
        parallel_for(count, max_workers, move |idx| {
            let start = idx * chunk_len;
            let len = (total_len - start).min(chunk_len);
            // Disjoint non-overlapping sub-slices bounded by `total_len`.
            let chunk = unsafe { std::slice::from_raw_parts_mut((base as *mut T).add(start), len) };
            f(idx, chunk)
        })
    }

    /// Runs `f(chunk_index, chunk)` in parallel over disjoint immutable slices.
    pub(crate) fn parallel_chunks<T, R, F>(
        slice: &[T],
        chunk_len: usize,
        max_workers: usize,
        f: F,
    ) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &[T]) -> R + Sync,
    {
        if slice.is_empty() || chunk_len == 0 {
            return Vec::new();
        }
        let count = slice.len().div_ceil(chunk_len);
        if count <= 1 || max_workers <= 1 {
            return slice
                .chunks(chunk_len)
                .enumerate()
                .map(|(i, c)| f(i, c))
                .collect();
        }
        let base = slice.as_ptr() as usize;
        let total_len = slice.len();
        parallel_for(count, max_workers, move |idx| {
            let start = idx * chunk_len;
            let len = (total_len - start).min(chunk_len);
            let chunk = unsafe { std::slice::from_raw_parts((base as *const T).add(start), len) };
            f(idx, chunk)
        })
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
mod native {
    pub(crate) fn parallel_for<R, F>(count: usize, _max_workers: usize, f: F) -> Vec<R>
    where
        R: Send,
        F: Fn(usize) -> R + Sync,
    {
        (0..count).map(f).collect()
    }

    pub(crate) fn parallel_chunks_mut<T, R, F>(
        slice: &mut [T],
        chunk_len: usize,
        _max_workers: usize,
        f: F,
    ) -> Vec<R>
    where
        T: Send,
        R: Send,
        F: Fn(usize, &mut [T]) -> R + Sync,
    {
        if slice.is_empty() || chunk_len == 0 {
            return Vec::new();
        }
        slice
            .chunks_mut(chunk_len)
            .enumerate()
            .map(|(i, c)| f(i, c))
            .collect()
    }

    pub(crate) fn parallel_chunks<T, R, F>(
        slice: &[T],
        chunk_len: usize,
        _max_workers: usize,
        f: F,
    ) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &[T]) -> R + Sync,
    {
        if slice.is_empty() || chunk_len == 0 {
            return Vec::new();
        }
        slice
            .chunks(chunk_len)
            .enumerate()
            .map(|(i, c)| f(i, c))
            .collect()
    }
}

pub(crate) use native::{parallel_chunks, parallel_chunks_mut, parallel_for};

/// Number of resident JIT workers worth engaging for `items` units of work.
/// With sub-microsecond resident pool dispatch, parallelizing pays off at
/// much smaller domains than spawning fresh OS threads.
pub(crate) fn jit_workers(items: usize, min_per_worker: usize) -> usize {
    entelechy_rules::cores()
        .min(items.div_ceil(min_per_worker.max(1)))
        .max(1)
}
