//! Placement and Field residency state machine for dual-backend runtimes.
//!
//! Encapsulates all backend routing rules (work sizing, `<= FEW_ELEMENTS`,
//! budget sparing along chains, static-asset promotion, and in-flight 2-frame
//! device overlap tracking) behind an explicit [`Residency`] model and
//! [`Placer`] state container.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::{Arc, Mutex};

use entelechy_abi::{Domain, Handle, Host, Invocation, Value};
use entelechy_ir::{KernelId, Validated};
use entelechy_rules::{Backend, Downloading, Prepared};

use crate::hash;
use crate::types::{Generation, KernelVersion};

/// The operations a run may take, by its elements times its Kernel's
/// typical work, and go to the ordered backend when the main one is a
/// device: about what a device's dispatch costs in time, spent on the
/// processor instead.
pub const DEFAULT_SMALL: u64 = 400_000;

/// The elements a run may have and go to the ordered backend however much
/// each takes: fewer than one of a device's groups holds, which the device
/// runs a thread each.
pub const FEW_ELEMENTS: u64 = 64;

/// The most a run of [`FEW_ELEMENTS`] may read of what the device made in
/// the same evaluation and still go to the ordered backend, which waits
/// for it and brings it down.
pub const FEW_FRESH_BYTES: u64 = 1 << 20;

/// The operations past which a run of [`FEW_ELEMENTS`] that reads what the
/// device made in the same evaluation still goes to the ordered backend:
/// run a thread at a time on a device they take longer (two thirds of a
/// millisecond, at the 6.6 ns an operation measured) than waiting for the
/// device costs; fewer stay, the device's work kept whole.
pub const FEW_LONG_WORK: u64 = 100_000;

/// Maximum byte size of a settled, uncompressed device-only Field (such as
/// a static heightmap input or a Frame-0 lookup table) that a `<= FEW_ELEMENTS`
/// run may promote once into Host memory rather than staying held on the
/// device and chaining control logic onto the GPU.
pub const STATIC_PROMOTE_BYTES: u64 = 4 << 20;

/// Maximum element count for routing a pure host-input producer directly onto
/// the ordered (CPU/JIT) backend when a downstream native operation requires
/// its output in Host memory (avoiding a mid-frame GPU->CPU flush and download).
pub const HOST_BOUND_ELEMENTS: u64 = 4_096;

/// Maximum typical operation budget for routing a pure host-input producer
/// directly onto the ordered backend when a downstream native op reads it on
/// the Host.
pub const HOST_BOUND_WORK: u64 = 16_000_000;

/// Maximum multiple of `small` that downstream readers may spare onto any
/// single upstream run. Prevents wide fan-out or deep graphs from pulling
/// heavy GPU compute onto the ordered CPU/JIT backend.
pub const MAX_SPARED_MULTIPLE: u64 = 8;

/// Minimum byte size of a Field produced on the ordered (CPU/JIT) backend
/// whose consumption by a main-backend (GPU) run promotes its `> FEW_ELEMENTS`
/// producer onto the GPU on subsequent evaluations, eliminating per-frame
/// Host->GPU upload churn across neural training, AD, and rendering chains.
pub const DEVICE_PROMOTE_BYTES: u64 = 4_096;

/// Minimum element count for a `<= FEW_ELEMENTS` batch run (such as a compact
/// 16–64 probe neural loss evaluation) to stay on the GPU rather than flushing
/// and downloading large (`> GPU_BATCH_FRESH_BYTES`) in-flight GPU inputs.
pub const GPU_BATCH_MIN_ELEMENTS: u64 = 16;

/// Maximum in-flight GPU input bytes a `GPU_BATCH_MIN_ELEMENTS..=FEW_ELEMENTS`
/// long run may pull back to the ordered backend; larger GPU-resident inputs
/// (such as neural weight tables) stay on the GPU with zero download stall.
pub const GPU_BATCH_FRESH_BYTES: u64 = 64 * 1024;

/// The runs placement remembers what their readers spared, past which
/// it forgets them all ([`crate::Runtime::begin_evaluation`]).
const MAX_SPARED: usize = 1 << 14;

/// Active evaluations a small upstream producer stays vetoed from GPU
/// promotion after its last Host-forced reader fired; keeps `<~` 1-frame
/// feedback chains vetoed without oscillation while letting hot-reloaded
/// graphs whose Host reader was removed recover onto GPU automatically.
const HOST_VETO_TTL: u8 = 2;

/// Shared Kernel identity for placement keys: copies share the allocation,
/// and equal copies match by pointer before comparing text.
#[derive(Clone, Eq)]
pub(crate) struct VersionTag(Arc<KernelId>);

impl PartialEq for VersionTag {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || *self.0 == *other.0
    }
}

impl std::hash::Hash for VersionTag {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

/// Flattened parameter words of an invocation: kept inline up to eight words
/// so common runs allocate nothing on the heap.
#[derive(Clone, PartialEq, Eq)]
pub(crate) enum ParamWords {
    Inline { len: u8, words: [u32; 8] },
    Heap(Arc<[u32]>),
}

impl ParamWords {
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { len, words } => &words[..usize::from(*len)],
            Self::Heap(words) => words,
        }
    }
}

impl std::hash::Hash for ParamWords {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

/// A run as placement knows it from one evaluation to the next: its
/// Kernel, version, extent and its parameters' words, so two nodes of
/// one Kernel that differ by a parameter are two runs.
pub(crate) type RunKey = (VersionTag, Generation, Domain, ParamWords);

/// The operations one element of a Kernel's run takes as a rule, for
/// sizing it: [`Validated::typical_work`], or, where a loop counts a
/// parameter, [`Validated::typical_work_given`] the run's own.
#[derive(Debug)]
pub(crate) struct Typical {
    work: u64,
    by_params: bool,
    /// The last parameters a run was sized by, and their work: a run's
    /// parameters seldom change from frame to frame.
    given: Mutex<Option<(Vec<Value>, u64)>>,
}

impl Typical {
    pub(crate) fn from_validated(run: &Validated) -> Self {
        Self {
            work: run.typical_work(),
            by_params: run.typical_reads_params(),
            given: Mutex::new(None),
        }
    }

    /// The work one element of a run given `params` takes.
    pub(crate) fn of(&self, run: &Validated, params: &[Value]) -> u64 {
        if !self.by_params {
            return self.work;
        }
        let mut given = self
            .given
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((last, work)) = given.as_ref()
            && last.as_slice() == params
        {
            return *work;
        }
        let work = run.typical_work_given(params);
        *given = Some((params.to_vec(), work));
        work
    }
}

/// Physical residency state of a Field handle from the ordered backend's view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Residency {
    /// Words live in Host RAM or already have an async readback queued.
    Host,
    /// Device output made in this or the previous frame (potentially in flight
    /// under 2-frame device overlap); reading on CPU would flush and stall.
    InFlight(u64),
    /// Uncompressed device-resident Field settled 2+ frames ago; eligible for
    /// one-time static promotion into Host memory within the promotion cap.
    Settled(u64),
    /// Block-compressed device texture; never promoted into Host RAM.
    PinnedDevice(u64),
}

/// Owned placement state for [`crate::Runtime`].
pub(crate) struct Placer {
    /// The most operations a run may take, by its elements and its
    /// Kernel's typical work, and go to the ordered backend: a device's
    /// dispatch costs more than a small run takes on the processor. Zero
    /// keeps every run on the main backend.
    small: u64,
    /// Fields the main backend made in this evaluation.
    fresh: hash::QuickSet<Handle>,
    /// Fields the main backend made in the previous evaluation, still
    /// potentially in flight under 2-frame device overlap.
    prev_fresh: hash::QuickSet<Handle>,
    /// The run that made each Field of this evaluation, wherever it ran,
    /// whether a run of this evaluation read it, and whether all outputs of
    /// that run were `<= GPU_BATCH_FRESH_BYTES`.
    made: hash::QuickMap<Handle, (RunKey, bool, bool)>,
    /// The run that made each Field of the previous evaluation and whether
    /// its outputs were small, so `<~` feedback readers can attribute Host
    /// demand across frame boundaries without vetoing large GPU buffers.
    prev_made: hash::QuickMap<Handle, (RunKey, bool)>,
    /// Upstream small-Field producers (`<= GPU_BATCH_FRESH_BYTES`) read by
    /// each small-output run in this evaluation, allowing Host-forced readers
    /// to transitively veto GPU promotion of small control chains.
    made_deps: hash::QuickMap<RunKey, Vec<RunKey>>,
    /// Same small-output dependency edges from the previous evaluation (`<~`).
    prev_made_deps: hash::QuickMap<RunKey, Vec<RunKey>>,
    /// Reusable scratch map drained from `made` at evaluation boundaries.
    made_scratch: hash::QuickMap<RunKey, bool>,
    /// Reusable scratch words for building placement keys.
    param_scratch: Vec<u32>,
    /// Reusable scratch list of distinct upstream producers read by one run.
    spare_targets: Vec<RunKey>,
    /// What the readers of each run in this evaluation would spare it, summed.
    sparing: hash::QuickMap<RunKey, u64>,
    /// What its readers spared each run the last evaluation that made it
    /// and ran any of them: beside `small`, the operations it may take and
    /// go to the ordered backend.
    spared: hash::QuickMap<RunKey, u64>,
    /// Fields made on the ordered (CPU/JIT) backend in this evaluation, with
    /// their producing run key and byte size.
    made_on_ordered: hash::QuickMap<Handle, (RunKey, u64)>,
    /// Fields made on the ordered backend in the previous evaluation (so `<~`
    /// feedback edges read on the GPU also promote their ordered producer).
    prev_made_on_ordered: hash::QuickMap<Handle, (RunKey, u64)>,
    /// Upstream `>= DEVICE_PROMOTE_BYTES` ordered producers read by each
    /// ordered run in this evaluation, enabling single-frame transitive
    /// promotion of an entire GPU-consumed chain without hop-by-hop stutter.
    ordered_deps: hash::QuickMap<RunKey, Vec<RunKey>>,
    /// Same ordered dependency edges from the previous evaluation (`<~`).
    prev_ordered_deps: hash::QuickMap<RunKey, Vec<RunKey>>,
    /// Ordered producers whose `>= DEVICE_PROMOTE_BYTES` outputs were read by
    /// a main-backend (GPU) run in this evaluation.
    device_wants: hash::QuickSet<RunKey>,
    /// Small producers whose outputs are required on the Host (`prefer_host`,
    /// declined, building, or `Why::Few { long: true }`), mapped to a grace
    /// TTL (in active read evaluations) so idle/cached frames never oscillate
    /// while hot-reloaded scenes whose Host reader was removed recover cleanly.
    host_vetoed: hash::QuickMap<RunKey, u8>,
    /// Keys whose Host veto was refreshed during the current evaluation.
    host_veto_refreshed: hash::QuickSet<RunKey>,
    /// Settled set of `> FEW_ELEMENTS` runs promoted onto the GPU because a
    /// GPU consumer reads their outputs directly (avoiding per-frame uploads).
    device_wanted: hash::QuickSet<RunKey>,
    /// Where the last execution ran, and why when off the main backend.
    last_placement: Option<Placement>,
    /// The Kernels whose runs go to the ordered backend while the main one
    /// has not finished them ([`crate::Runtime::set_shown_while_building`]).
    shown_while_building: BTreeSet<KernelId>,
}

impl Default for Placer {
    fn default() -> Self {
        Self {
            small: DEFAULT_SMALL,
            fresh: hash::QuickSet::default(),
            prev_fresh: hash::QuickSet::default(),
            made: hash::QuickMap::default(),
            prev_made: hash::QuickMap::default(),
            made_deps: hash::QuickMap::default(),
            prev_made_deps: hash::QuickMap::default(),
            made_scratch: hash::QuickMap::default(),
            param_scratch: Vec::new(),
            spare_targets: Vec::new(),
            sparing: hash::QuickMap::default(),
            spared: hash::QuickMap::default(),
            made_on_ordered: hash::QuickMap::default(),
            prev_made_on_ordered: hash::QuickMap::default(),
            ordered_deps: hash::QuickMap::default(),
            prev_ordered_deps: hash::QuickMap::default(),
            device_wants: hash::QuickSet::default(),
            host_vetoed: hash::QuickMap::default(),
            host_veto_refreshed: hash::QuickSet::default(),
            device_wanted: hash::QuickSet::default(),
            last_placement: None,
            shown_while_building: BTreeSet::new(),
        }
    }
}

impl Placer {
    pub(crate) fn small(&self) -> u64 {
        self.small
    }

    pub(crate) fn set_small(&mut self, operations: u64) {
        self.small = operations;
    }

    pub(crate) fn set_shown_while_building(&mut self, ids: BTreeSet<KernelId>) {
        self.shown_while_building = ids;
    }

    pub(crate) fn last_placement(&self) -> Option<&Placement> {
        self.last_placement.as_ref()
    }

    pub(crate) fn set_last_placement(&mut self, placement: Placement) {
        self.last_placement = Some(placement);
    }

    pub(crate) fn record_fresh(&mut self, handles: &[Handle]) {
        self.fresh.extend(handles.iter().copied());
    }

    pub(crate) fn on_materialized(&mut self, handle: Handle) {
        self.fresh.remove(&handle);
        self.prev_fresh.remove(&handle);
    }

    /// Starts an evaluation: rotates `fresh` into `prev_fresh`, settles
    /// per-run spared budgets, and promotes GPU-consumed ordered producers.
    pub(crate) fn begin_evaluation(&mut self) {
        std::mem::swap(&mut self.prev_fresh, &mut self.fresh);
        self.fresh.clear();
        std::mem::swap(&mut self.prev_made_on_ordered, &mut self.made_on_ordered);
        self.made_on_ordered.clear();
        std::mem::swap(&mut self.prev_ordered_deps, &mut self.ordered_deps);
        self.ordered_deps.clear();
        std::mem::swap(&mut self.prev_made_deps, &mut self.made_deps);
        self.made_deps.clear();
        for key in self.device_wants.drain() {
            if !self.host_vetoed.contains_key(&key) {
                self.device_wanted.insert(key);
            }
        }
        if self.device_wanted.len() > MAX_SPARED {
            self.device_wanted.clear();
        }
        // What the last evaluation's readers spared each run it made. A
        // run none of whose readers ran keeps what they spared it before:
        // readers passed by, their inputs found unchanged, have not
        // stopped sparing it, and taking it for unspared would send it to
        // the main backend for one evaluation and its readers after it,
        // then back, turn and turn about.
        self.made_scratch.clear();
        self.prev_made.clear();
        for (handle, (key, read, small_out)) in self.made.drain() {
            self.prev_made.insert(handle, (key.clone(), small_out));
            *self.made_scratch.entry(key).or_default() |= read;
        }
        let max_spared = self.small.saturating_mul(MAX_SPARED_MULTIPLE);
        for (key, read) in self.made_scratch.drain() {
            if read
                && !self.host_veto_refreshed.contains(&key)
                && let Some(ttl) = self.host_vetoed.get_mut(&key)
            {
                *ttl = ttl.saturating_sub(1);
                if *ttl == 0 {
                    self.host_vetoed.remove(&key);
                }
            }
            match self.sparing.remove(&key) {
                Some(spare) => {
                    self.spared.insert(key, spare.min(max_spared));
                }
                // Read by runs that spared it nothing: spared nothing.
                None if read => {
                    self.spared.remove(&key);
                }
                None => {}
            }
        }
        self.host_veto_refreshed.clear();
        if self.host_vetoed.len() > MAX_SPARED {
            self.host_vetoed.clear();
        }
        self.sparing.clear();
        // Runs of versions since replaced are not kept for ever.
        if self.spared.len() > MAX_SPARED {
            self.spared.clear();
        }
    }

    pub(crate) fn run_key(&mut self, version: &KernelVersion, invocation: &Invocation) -> RunKey {
        self.param_scratch.clear();
        for param in &invocation.params {
            param.push_words(&mut self.param_scratch);
        }
        let params = if self.param_scratch.len() <= 8 {
            let mut words = [0u32; 8];
            words[..self.param_scratch.len()].copy_from_slice(&self.param_scratch);
            ParamWords::Inline {
                len: self.param_scratch.len() as u8,
                words,
            }
        } else {
            ParamWords::Heap(Arc::from(self.param_scratch.as_slice()))
        };
        (
            VersionTag(version.id_arc()),
            version.generation(),
            invocation.domain,
            params,
        )
    }

    /// Why a run of `version` goes to the ordered backend because the main
    /// one is still building it ([`crate::Runtime::set_shown_while_building`]).
    pub(crate) fn building(
        &self,
        main: &dyn Backend,
        has_ordered: bool,
        version: &KernelVersion,
        prepared: &dyn Prepared,
    ) -> Option<Why> {
        (has_ordered
            && self.shown_while_building.contains(version.id())
            && !main.finished(prepared))
        .then(|| Why::Building { main: main.name() })
    }

    /// Classifies `handle`'s residency state from the ordered backend's view.
    pub(crate) fn residency(
        &self,
        host: &Host,
        coming: &hash::QuickMap<Handle, (usize, Box<dyn Downloading>)>,
        handle: Handle,
    ) -> Residency {
        let bytes = || match (host.schema(handle), host.domain(handle)) {
            (Ok(schema), Ok(domain)) => schema.storage_words(domain.count()) as u64 * 4,
            _ => u64::MAX / 4,
        };
        if self.fresh.contains(&handle) {
            return Residency::InFlight(bytes());
        }
        if host.data(handle).is_ok() || coming.contains_key(&handle) {
            return Residency::Host;
        }
        let Ok(Some(_)) = host.resident(handle) else {
            return Residency::Host;
        };
        let needed = bytes();
        if self.prev_fresh.contains(&handle) {
            return Residency::InFlight(needed);
        }
        if host.is_block_compressed(handle) {
            return Residency::PinnedDevice(needed);
        }
        Residency::Settled(needed)
    }

    /// Maximum bytes of settled static device-only Fields a single
    /// `<= FEW_ELEMENTS` run may promote once into Host memory.
    pub(crate) fn static_promote_cap(&self, host: &Host) -> u64 {
        STATIC_PROMOTE_BYTES.min((host.budget_words() as u64).saturating_mul(4) / 4)
    }

    fn device_only_bytes(
        &self,
        host: &Host,
        coming: &hash::QuickMap<Handle, (usize, Box<dyn Downloading>)>,
        handle: Handle,
        max_promote_bytes: u64,
    ) -> Option<u64> {
        match self.residency(host, coming, handle) {
            Residency::Host => None,
            Residency::InFlight(bytes) | Residency::PinnedDevice(bytes) => Some(bytes),
            Residency::Settled(bytes) => {
                let cap = max_promote_bytes.min((host.budget_words() as u64).saturating_mul(4) / 4);
                (cap == 0 || bytes > cap).then_some(bytes)
            }
        }
    }

    /// Total device-only bytes across `handles` that keep a run on the device
    /// under `max_promote_bytes` (enforced both per Field and across distinct
    /// promotable static Fields); `None` when every handle is off the device
    /// or promotable within the cap.
    pub(crate) fn device_inputs_bytes(
        &self,
        host: &Host,
        coming: &hash::QuickMap<Handle, (usize, Box<dyn Downloading>)>,
        handles: impl IntoIterator<Item = Handle>,
        max_promote_bytes: u64,
    ) -> Option<u64> {
        let mut held_any = false;
        let mut held = 0u64;
        let mut promotable = 0u64;
        let mut seen: Vec<Handle> = Vec::new();
        for handle in handles {
            if let Some(bytes) = self.device_only_bytes(host, coming, handle, max_promote_bytes) {
                held_any = true;
                held = held.saturating_add(bytes);
            } else if max_promote_bytes > 0
                && !seen.contains(&handle)
                && let Some(bytes) = self.device_only_bytes(host, coming, handle, 0)
            {
                seen.push(handle);
                promotable = promotable.saturating_add(bytes);
            }
        }
        if promotable > max_promote_bytes {
            held_any = true;
            held = held.saturating_add(promotable);
        }
        held_any.then_some(held)
    }

    /// Why a run of a Kernel the main backend takes goes to the ordered one
    /// by its size, or `None`: its elements times its typical work are at
    /// most `small` and what its readers spared it, and it reads no Field
    /// held on the device.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sized_off(
        &self,
        host: &Host,
        coming: &hash::QuickMap<Handle, (usize, Box<dyn Downloading>)>,
        has_device: bool,
        has_ordered: bool,
        key: &RunKey,
        run: &Validated,
        typical: &Typical,
        invocation: &Invocation,
        prefer_host: bool,
    ) -> SizedOff {
        if self.small == 0 || !has_ordered || !has_device {
            return SizedOff::default();
        }
        let typical = typical.of(run, &invocation.params);
        let elements = match run.manifest.mode {
            entelechy_ir::Mode::Reduce | entelechy_ir::Mode::Prefix { .. } => invocation
                .inputs
                .first()
                .and_then(|input| host.domain(*input).ok())
                .map_or(0, |domain| domain.count()),
            _ => invocation.domain.count(),
        } as u64;
        // A scatter carries its target whole: where it runs, the target
        // is copied and written there, and its readers take it from there.
        let carried = match run.manifest.mode {
            entelechy_ir::Mode::Scatter { base, .. } => invocation
                .inputs
                .get(base as usize)
                .and_then(|input| host.domain(*input).ok())
                .map_or(0, |domain| domain.count() as u64),
            _ => 0,
        };
        let is_few_domain = elements.max(carried) <= FEW_ELEMENTS;
        // For `<= FEW_ELEMENTS` or Host-output-preferred runs, settled
        // uncompressed device-only Fields within `static_promote_cap()` may
        // promote once into Host memory so static assets (like cached scene
        // metadata) do not trap small control logic or Host-consumed outputs
        // (`to protocol`, `to stage`, `to clipboard`) onto the GPU forever.
        let promote_cap = if is_few_domain || prefer_host {
            self.static_promote_cap(host)
        } else {
            0
        };
        let fresh = self
            .device_inputs_bytes(host, coming, invocation.inputs.iter().copied(), promote_cap)
            .unwrap_or(0);
        let work = elements.saturating_mul(typical).saturating_add(carried);
        let spared = self.spared.get(key).copied().unwrap_or(0);
        let budget = self.small.saturating_add(spared);
        let alone = is_few_domain || work <= budget;
        let spare = alone.then(|| budget.saturating_sub(work));
        let max_few_fresh = if elements >= GPU_BATCH_MIN_ELEMENTS {
            GPU_BATCH_FRESH_BYTES
        } else {
            FEW_FRESH_BYTES
        };
        let few = is_few_domain && (fresh == 0 || (work > FEW_LONG_WORK && fresh <= max_few_fresh));
        if few {
            return SizedOff {
                why: Some(Why::Few {
                    elements,
                    long: work > FEW_LONG_WORK,
                }),
                spare,
                held_on_device: 0,
            };
        }
        if fresh > 0 {
            let held_on_device = if is_few_domain { fresh } else { 0 };
            return SizedOff {
                why: None,
                spare,
                held_on_device,
            };
        }
        // When a downstream native operation must read this output on the Host,
        // executing a modest pure host-input producer directly on the ordered
        // (CPU/JIT) backend avoids a GPU batch flush and download altogether.
        if prefer_host && elements.max(carried) <= HOST_BOUND_ELEMENTS && work <= HOST_BOUND_WORK {
            return SizedOff {
                why: Some(Why::Small { elements, work }),
                spare,
                held_on_device: 0,
            };
        }
        // If a GPU consumer repeatedly reads this `> FEW_ELEMENTS` producer's
        // output (`>= DEVICE_PROMOTE_BYTES`), run it directly on the GPU so
        // dynamic neural weights, gradients, and intermediate Fields never
        // bounce across PCIe every frame.
        if !prefer_host && self.device_wanted.contains(key) {
            return SizedOff {
                why: None,
                spare: None,
                held_on_device: 0,
            };
        }
        let small = work <= budget;
        SizedOff {
            why: small.then_some(Why::Small { elements, work }),
            spare,
            held_on_device: 0,
        }
    }

    /// Counts what a run that executes spares each distinct upstream run that
    /// made what it reads. A reader that spares nothing is noted too: the run
    /// it reads was read in this evaluation, and is spared what its readers of
    /// this evaluation spare it, not what others did before.
    ///
    /// Spare budget is deduplicated per distinct upstream producer (reading
    /// multiple output ports of one run never multiplies its spare) and split
    /// evenly across distinct upstream producers (`spare / D`) so diamond DAGs
    /// conserve budget instead of compounding exponentially (`2^depth`), and
    /// capped at `small * MAX_SPARED_MULTIPLE` per upstream run.
    pub(crate) fn spare(&mut self, own: &RunKey, invocation: &Invocation, spare: Option<u64>) {
        self.spare_targets.clear();
        for input in &invocation.inputs {
            if let Some((key, read, _)) = self.made.get_mut(input)
                && key != own
            {
                *read = true;
                if spare.is_some() && !self.spare_targets.contains(key) {
                    self.spare_targets.push(key.clone());
                }
            }
        }
        let Some(spare) = spare else {
            return;
        };
        if self.spare_targets.is_empty() {
            return;
        }
        let share = spare / (self.spare_targets.len() as u64);
        if share == 0 {
            self.spare_targets.clear();
            return;
        }
        let max_spared = self.small.saturating_mul(MAX_SPARED_MULTIPLE);
        for key in self.spare_targets.drain(..) {
            let sum = self.sparing.entry(key).or_default();
            *sum = sum.saturating_add(share).min(max_spared);
        }
    }

    /// Remembers which run made `outputs`, for its readers to spare it, and
    /// records upstream small-output dependencies for transitive Host vetoes.
    pub(crate) fn made_by(
        &mut self,
        key: RunKey,
        invocation: &Invocation,
        outputs: &[Handle],
        host: &Host,
    ) {
        let small_out =
            outputs
                .iter()
                .all(|&output| match (host.schema(output), host.domain(output)) {
                    (Ok(schema), Ok(domain)) => {
                        (schema.storage_words(domain.count()) as u64).saturating_mul(4)
                            <= GPU_BATCH_FRESH_BYTES
                    }
                    _ => false,
                });
        if small_out && !outputs.is_empty() {
            let mut deps: Vec<RunKey> = Vec::new();
            for input in &invocation.inputs {
                let up = self
                    .made
                    .get(input)
                    .and_then(|(k, _, is_small)| is_small.then_some(k))
                    .or_else(|| {
                        self.prev_made
                            .get(input)
                            .and_then(|(k, is_small)| is_small.then_some(k))
                    });
                if let Some(up) = up
                    && up != &key
                    && !deps.contains(up)
                {
                    deps.push(up.clone());
                }
            }
            if !deps.is_empty() {
                let entry = self.made_deps.entry(key.clone()).or_default();
                for up in deps {
                    if !entry.contains(&up) {
                        entry.push(up);
                    }
                }
            }
        }
        let mut iter = outputs.iter().copied();
        let Some(first) = iter.next() else {
            return;
        };
        for output in iter {
            self.made.insert(output, (key.clone(), false, small_out));
        }
        self.made.insert(first, (key, false, small_out));
    }

    /// Records `outputs` made on the ordered (CPU/JIT) backend together with
    /// their byte size and upstream ordered dependencies so a GPU consumer
    /// reading them promotes the whole upstream chain in one evaluation.
    pub(crate) fn record_ordered(
        &mut self,
        key: &RunKey,
        invocation: &Invocation,
        outputs: &[Handle],
        host: &Host,
    ) {
        let mut recorded_large = false;
        for &output in outputs {
            let bytes = match (host.schema(output), host.domain(output)) {
                (Ok(schema), Ok(domain)) => schema.storage_words(domain.count()) as u64 * 4,
                _ => 0,
            };
            if bytes >= DEVICE_PROMOTE_BYTES {
                self.made_on_ordered.insert(output, (key.clone(), bytes));
                recorded_large = true;
            }
        }
        if recorded_large {
            let mut deps: Vec<RunKey> = Vec::new();
            for input in &invocation.inputs {
                let producer = self
                    .made_on_ordered
                    .get(input)
                    .or_else(|| self.prev_made_on_ordered.get(input));
                if let Some((up, bytes)) = producer
                    && *bytes >= DEVICE_PROMOTE_BYTES
                    && up != key
                    && !deps.contains(up)
                {
                    deps.push(up.clone());
                }
            }
            if !deps.is_empty() {
                let entry = self.ordered_deps.entry(key.clone()).or_default();
                for up in deps {
                    if !entry.contains(&up) {
                        entry.push(up);
                    }
                }
            }
        }
    }

    /// Notes that a main-backend (GPU) run read `invocation.inputs`; any
    /// `>= DEVICE_PROMOTE_BYTES` input produced on the ordered backend in this
    /// or the previous evaluation marks its producer and transitively upstream
    /// ordered `>= DEVICE_PROMOTE_BYTES` producers for GPU residency at once.
    pub(crate) fn note_device_reads(&mut self, own: &RunKey, invocation: &Invocation) {
        let mut worklist: Vec<RunKey> = Vec::new();
        for input in &invocation.inputs {
            let producer = self
                .made_on_ordered
                .get(input)
                .or_else(|| self.prev_made_on_ordered.get(input));
            if let Some((key, bytes)) = producer
                && *bytes >= DEVICE_PROMOTE_BYTES
                && key != own
                && !self.host_vetoed.contains_key(key)
            {
                worklist.push(key.clone());
            }
        }
        while let Some(cur) = worklist.pop() {
            if self.host_vetoed.contains_key(&cur) || !self.device_wants.insert(cur.clone()) {
                continue;
            }
            for deps in [
                self.ordered_deps.get(&cur),
                self.prev_ordered_deps.get(&cur),
            ]
            .into_iter()
            .flatten()
            {
                for up in deps {
                    if up != own
                        && !self.host_vetoed.contains_key(up)
                        && !self.device_wants.contains(up)
                    {
                        worklist.push(up.clone());
                    }
                }
            }
        }
    }

    /// Notes that a Host-bound run (`prefer_host`, declined, building, or
    /// `Why::Few { long: true }`) requires `invocation.inputs` in Host memory,
    /// transitively vetoing GPU promotion of their small (`<= GPU_BATCH_FRESH_BYTES`)
    /// upstream producers so control/ECS chains never bounce across PCIe or
    /// trigger mid-frame GPU stalls without trapping large GPU buffers on CPU.
    pub(crate) fn note_host_needs(&mut self, own: &RunKey, invocation: &Invocation) {
        let mut worklist: Vec<RunKey> = Vec::new();
        let mut visited: hash::QuickSet<RunKey> = hash::QuickSet::default();
        for input in &invocation.inputs {
            let key = self
                .made
                .get(input)
                .and_then(|(k, _, small)| small.then_some(k))
                .or_else(|| {
                    self.prev_made
                        .get(input)
                        .and_then(|(k, small)| small.then_some(k))
                });
            if let Some(key) = key
                && key != own
                && visited.insert(key.clone())
            {
                worklist.push(key.clone());
            }
        }
        while let Some(cur) = worklist.pop() {
            self.device_wants.remove(&cur);
            self.device_wanted.remove(&cur);
            self.host_vetoed.insert(cur.clone(), HOST_VETO_TTL);
            self.host_veto_refreshed.insert(cur.clone());
            for deps in [self.made_deps.get(&cur), self.prev_made_deps.get(&cur)]
                .into_iter()
                .flatten()
            {
                for up in deps {
                    if up != own && visited.insert(up.clone()) {
                        worklist.push(up.clone());
                    }
                }
            }
        }
    }
}

/// Where a version executes: the backend's name, and why it is not the
/// main backend when it is not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The backend that runs it.
    pub backend: &'static str,
    /// Why the main backend does not run it, when it does not.
    pub routed: Option<Routed>,
}

/// Why a run left the main backend, read as text. The text is written
/// the first time it is read: a run records its reason, a report reads it.
#[derive(Clone)]
pub struct Routed {
    why: Why,
    text: std::sync::OnceLock<String>,
}

/// Outcome of [`Placer::sized_off`]: optional routing reason, spare budget
/// passed to upstream producers, and device-resident input bytes that held a
/// small (`<= FEW_ELEMENTS`) run on the device.
#[derive(Default)]
pub(crate) struct SizedOff {
    pub(crate) why: Option<Why>,
    pub(crate) spare: Option<u64>,
    pub(crate) held_on_device: u64,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) enum Why {
    /// The main backend declined the Kernel.
    Declined { main: &'static str, why: Arc<str> },
    /// Too few elements for a device's groups (`long`: exceeds [`FEW_LONG_WORK`]).
    Few { elements: u64, long: bool },
    /// Too little work for a device's dispatch.
    Small { elements: u64, work: u64 },
    /// The main backend's device is still building it.
    Building { main: &'static str },
}

impl Routed {
    pub(crate) fn new(why: Why) -> Self {
        Self {
            why,
            text: std::sync::OnceLock::new(),
        }
    }

    /// Whether this routing forces the run onto the ordered backend even when
    /// an upstream input is device-resident (declined by the main backend,
    /// still building, or a long `<= FEW_ELEMENTS` run past [`FEW_LONG_WORK`]).
    /// Cheap device-capable `few`/`small` runs return `false` so upstream
    /// device producers do not eagerly flush readbacks and trap `<~` feedback
    /// on the processor.
    pub fn prefers_prefetch(&self) -> bool {
        match self.why {
            Why::Declined { .. } | Why::Building { .. } => true,
            Why::Few { long, .. } => long,
            Why::Small { .. } => false,
        }
    }
}

impl std::ops::Deref for Routed {
    type Target = str;
    fn deref(&self) -> &str {
        self.text.get_or_init(|| match &self.why {
            Why::Declined { main, why } => format!("not on {main}: {why}"),
            Why::Few { elements, .. } => {
                format!("few: {elements} elements, which a device runs a thread each")
            }
            Why::Small { elements, work } => {
                format!("small: {elements} elements, about {work} operations")
            }
            Why::Building { main } => format!("shown here while {main} builds it"),
        })
    }
}

impl PartialEq for Routed {
    fn eq(&self, other: &Self) -> bool {
        self.why == other.why
    }
}

impl Eq for Routed {}

impl fmt::Debug for Routed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl fmt::Display for Routed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self)
    }
}
