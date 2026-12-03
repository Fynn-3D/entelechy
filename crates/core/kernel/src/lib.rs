#![warn(missing_docs)]
//! Kernel Runtime (L4).
//!
//! The runtime owns the Host, the backend it is given, and the registry
//! of published Kernel versions. It takes validated IR; every backend
//! implements the [`Backend`] contract from `entelechy-rules`. A published
//! version is immutable. [`Runtime::prepare_module`] builds a
//! [`Candidate`] outside the registry; [`Runtime::publish`] swaps it in
//! atomically when the caller's expected generation still holds. A failed
//! preparation leaves the running Kernel untouched, and holders of an
//! `Arc<KernelVersion>` keep executing the version they pinned.
//!
//! [`Runtime::prepare_later`] hands preparation to a worker and returns a
//! [`Ticket`]; [`Runtime::poll`] collects the [`Candidate`]. Without a
//! worker the same calls prepare inline, deterministically.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex};

pub use entelechy_abi::pad;
pub use entelechy_abi::{
    ABI_VERSION, BlockFormat, Capabilities, Capability, Census, CompressedBlocks, Context, Domain,
    Encoding, FieldBytes, FieldData, Handle, Host, HostError, Image, InputState, Invocation,
    Number, Pixel, Scalar, Schema, Scope, Shape, Value,
};
pub use entelechy_abi::{DEFAULT_WORK, MAX_WORK, TYPED, encoding};
pub use entelechy_ir::{KernelId, Manifest, Validated};
pub use entelechy_rules::{
    Backend, Check, ClockedFrame, Downloading, ExecutionError, Extent, IndirectCount, NativeOp,
    Prepared, check_domain_shape, check_input_types, extent, input_type_fault,
};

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
/// the ordered (CPU/JIT) backend when a downstream hardware ray-query
/// `native.trace@2` pass requires its output in Host memory (avoiding a
/// mid-frame GPU->CPU flush and staging download).
pub const HOST_BOUND_ELEMENTS: u64 = 4_096;

/// Maximum typical operation budget for routing a pure host-input
/// `native.trace@2` producer directly onto the ordered backend.
pub const HOST_BOUND_WORK: u64 = 16_000_000;

/// The runs placement remembers what their readers spared, past which
/// it forgets them all ([`Runtime::begin_evaluation`]).
const MAX_SPARED: usize = 1 << 14;

/// Shared Kernel identity for placement keys: copies share the allocation,
/// and equal copies match by pointer before comparing text.
#[derive(Clone, Eq)]
struct VersionTag(Arc<KernelId>);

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
enum ParamWords {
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
type RunKey = (VersionTag, Generation, Domain, ParamWords);

fn run_key(version: &KernelVersion, invocation: &Invocation, scratch: &mut Vec<u32>) -> RunKey {
    scratch.clear();
    for param in &invocation.params {
        param.push_words(scratch);
    }
    let params = if scratch.len() <= 8 {
        let mut words = [0u32; 8];
        words[..scratch.len()].copy_from_slice(scratch);
        ParamWords::Inline {
            len: scratch.len() as u8,
            words,
        }
    } else {
        ParamWords::Heap(Arc::from(scratch.as_slice()))
    };
    (
        VersionTag(Arc::clone(&version.id)),
        version.generation(),
        invocation.domain,
        params,
    )
}

/// The operations one element of a Kernel's run takes as a rule, for
/// sizing it: [`Validated::typical_work`], or, where a loop counts a
/// parameter, [`Validated::typical_work_given`] the run's own.
#[derive(Debug)]
struct Typical {
    work: u64,
    by_params: bool,
    /// The last parameters a run was sized by, and their work: a run's
    /// parameters seldom change from frame to frame.
    given: Mutex<Option<(Vec<Value>, u64)>>,
}

impl Typical {
    /// The work one element of a run given `params` takes.
    fn of(&self, run: &Validated, params: &[Value]) -> u64 {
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

pub mod clock;
mod hash;
mod later;
mod prepare;
pub mod progress;
pub use later::Run;
pub use progress::{Preparing, Progress, Seed, Stage};

/// Monotonic counter identifying one published version, unique across
/// all Kernels in a runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Generation(pub u64);

impl fmt::Display for Generation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "g{}", self.0)
    }
}

/// What a version executes: compiled IR the backend prepared, or one of
/// the backend's native operations.
enum Body {
    Kernel {
        /// The Kernel as compiled, read by fusion and inspection.
        module: Box<Validated>,
        /// The module the backend runs: the Kernel with its work accounted
        /// ([`entelechy_ir::account`]).
        run: Box<Validated>,
        prepared: Box<dyn Prepared>,
        /// Why the main backend left it to the ordered one, decided when it
        /// was prepared; `None` when it runs on the main backend.
        routed: Option<Arc<str>>,
        /// The operations one element takes as a rule
        /// ([`Validated::typical_work`]), for sizing a run.
        typical: Typical,
        /// The module prepared on the ordered backend, the first time a run
        /// small enough goes there; `None` when that backend refuses it.
        on_ordered: std::sync::OnceLock<Option<Box<dyn Prepared>>>,
        /// Why the main backend left it at a run, having prepared it (its
        /// device's own compiler failed on it when the run needed it
        /// built): the runs from then on go to the ordered backend.
        left: std::sync::OnceLock<Arc<str>>,
        /// Whether a run went to the main backend, so a replacement is
        /// finished there ([`Backend::finish`]) before it takes this one's
        /// place.
        ran_main: std::sync::atomic::AtomicBool,
    },
    Native(NativeOp),
}

/// An immutable published Kernel version.
pub struct KernelVersion {
    id: Arc<KernelId>,
    generation: Generation,
    manifest: Manifest,
    source: String,
    body: Body,
}

impl fmt::Debug for KernelVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "KernelVersion({} {})", self.id, self.generation)
    }
}

impl KernelVersion {
    /// The Kernel id.
    pub fn id(&self) -> &KernelId {
        &self.id
    }

    /// The generation this version was published as.
    pub fn generation(&self) -> Generation {
        self.generation
    }

    /// The manifest.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// The validated IR, or `None` for a native operation.
    pub fn module(&self) -> Option<&Validated> {
        match &self.body {
            Body::Kernel { module, .. } => Some(module),
            Body::Native(_) => None,
        }
    }

    /// The native operation this version stands for, if it is one.
    pub fn native(&self) -> Option<NativeOp> {
        match &self.body {
            Body::Native(op) => Some(*op),
            Body::Kernel { .. } => None,
        }
    }

    /// The source this version was compiled from.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Why the main backend left this version to the ordered one, when it
    /// did: in preparing it, or at a run.
    pub(crate) fn routed(&self) -> Option<&Arc<str>> {
        match &self.body {
            Body::Kernel { routed, left, .. } => routed.as_ref().or_else(|| left.get()),
            Body::Native(_) => None,
        }
    }

    /// Where runs of this version went: the main backend, and the ordered
    /// one for runs the size sent there.
    pub(crate) fn ahead(&self) -> Ahead {
        match &self.body {
            Body::Kernel {
                ran_main,
                on_ordered,
                routed: None,
                ..
            } => Ahead {
                main: ran_main.load(std::sync::atomic::Ordering::Relaxed),
                ordered: on_ordered.get().is_some_and(Option::is_some),
            },
            _ => Ahead::default(),
        }
    }

    /// What the ordered backend runs this version from: what was prepared
    /// there when the main backend left it in preparing it, or else what
    /// was prepared there the first time a run went there; `None` when
    /// that backend refuses it.
    pub(crate) fn on_ordered(&self, ordered: &dyn Backend) -> Option<&dyn Prepared> {
        match &self.body {
            Body::Kernel {
                routed: Some(_),
                prepared,
                ..
            } => Some(prepared.as_ref()),
            Body::Kernel {
                run, on_ordered, ..
            } => on_ordered
                .get_or_init(|| prepared_quietly(ordered, run))
                .as_deref(),
            Body::Native(_) => None,
        }
    }

    /// After a run on `main` failed: whether `main` now declines this
    /// version (its device's own compiler failed on it as the run needed
    /// it built), recorded once, the runs from then on going to the
    /// ordered backend.
    pub(crate) fn leaves(&self, main: &dyn Backend) -> bool {
        let Body::Kernel {
            run, routed, left, ..
        } = &self.body
        else {
            return false;
        };
        if routed.is_some() || left.get().is_some() {
            return false;
        }
        match main.declines(run) {
            Some(why) => {
                let _ = left.set(why.into());
                true
            }
            None => false,
        }
    }
}

/// A compiled, validated, backend-prepared Kernel not yet published.
pub struct Candidate {
    module: Validated,
    /// The module the backend prepared: `module` with its work accounted.
    run: Validated,
    source: String,
    prepared: Box<dyn Prepared>,
    /// Why the main backend left it to the ordered one, if it did.
    routed: Option<String>,
    /// What it was prepared with on the ordered backend before it was
    /// ready, for runs the size sends there; `None` when it was not.
    ordered_ahead: Option<Option<Box<dyn Prepared>>>,
}

impl fmt::Debug for Candidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Candidate({})", self.id())
    }
}

impl Candidate {
    /// The id the candidate will publish as.
    pub fn id(&self) -> &KernelId {
        &self.module.manifest.id
    }

    /// The manifest.
    pub fn manifest(&self) -> &Manifest {
        &self.module.manifest
    }

    /// The validated IR.
    pub fn module(&self) -> &Validated {
        &self.module
    }

    /// The version made of it, as `id` at `generation`.
    fn into_version(self, id: KernelId, generation: Generation) -> KernelVersion {
        KernelVersion {
            id: Arc::new(id),
            generation,
            manifest: self.module.manifest.clone(),
            source: self.source,
            body: Body::Kernel {
                typical: Typical {
                    work: self.run.typical_work(),
                    by_params: self.run.typical_reads_params(),
                    given: Mutex::new(None),
                },
                module: Box::new(self.module),
                run: Box::new(self.run),
                prepared: self.prepared,
                routed: self.routed.map(Arc::from),
                on_ordered: {
                    let on = std::sync::OnceLock::new();
                    if let Some(ahead) = self.ordered_ahead {
                        let _ = on.set(ahead);
                    }
                    on
                },
                left: std::sync::OnceLock::new(),
                ran_main: std::sync::atomic::AtomicBool::new(false),
            },
        }
    }
}

/// Why a candidate could not be prepared.
#[derive(Debug)]
pub enum PrepareError {
    /// The backend rejected the module; the message is backend-specific.
    Backend(String),
    /// Accounting the module's work made it invalid: a runtime fault,
    /// reported.
    Accounting(String),
    /// The backend panicked preparing the module; caught, so the running
    /// Kernel and the worker live on.
    Panicked(String),
    /// The Kernel requires capabilities the runtime does not grant.
    NotGranted {
        /// The Kernel.
        id: KernelId,
        /// Required capabilities that are not granted.
        missing: Capabilities,
    },
}

impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend(message) => write!(f, "backend rejected the kernel: {message}"),
            Self::Accounting(message) => {
                write!(f, "accounting the kernel's work made it invalid: {message}")
            }
            Self::Panicked(message) => {
                write!(f, "the backend failed preparing the kernel: {message}")
            }
            Self::NotGranted { id, missing } => write!(
                f,
                "{id} requires {missing}, which this session does not grant"
            ),
        }
    }
}

impl std::error::Error for PrepareError {}

/// What the publisher believes the registry currently holds for the id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expect {
    /// No version is published yet.
    Absent,
    /// Exactly this generation is current.
    Generation(Generation),
    /// Publish regardless of the current state.
    Any,
}

/// The registry did not match the publisher's expectation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaleCandidate {
    /// The Kernel id.
    pub id: KernelId,
    /// What the publisher expected.
    pub expected: Expect,
    /// What the registry holds.
    pub actual: Option<Generation>,
}

impl fmt::Display for StaleCandidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let actual = match self.actual {
            Some(generation) => generation.to_string(),
            None => "nothing".to_owned(),
        };
        if self.actual == Some(Generation(0)) {
            return write!(
                f,
                "cannot publish {}: it is a native operation of the backend",
                self.id
            );
        }
        match self.expected {
            Expect::Absent => write!(
                f,
                "cannot publish {} as new: {actual} is already published",
                self.id
            ),
            Expect::Generation(generation) => write!(
                f,
                "cannot replace {} {generation}: the registry holds {actual}",
                self.id
            ),
            Expect::Any => write!(f, "cannot publish {}", self.id),
        }
    }
}

impl std::error::Error for StaleCandidate {}

/// Errors from the combined prepare-and-publish path.
#[derive(Debug)]
pub enum LoadError {
    /// The candidate could not be prepared.
    Prepare(PrepareError),
    /// The registry state did not match.
    Stale(StaleCandidate),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prepare(error) => write!(f, "{error}"),
            Self::Stale(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// A preparation handed to the worker; redeemed with [`Runtime::poll`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ticket(u64);

impl fmt::Display for Ticket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "t{}", self.0)
    }
}

/// Prepares a module on `main`, or on `ordered` when there is one and
/// `main` declines the module; the candidate keeps `main`'s reason, so
/// where it runs is decided once.
/// Whether every capability `module` requires is in `grants`.
fn granted_by(grants: &Capabilities, module: &Validated) -> Result<(), PrepareError> {
    let missing: Capabilities = module
        .manifest
        .requires
        .iter()
        .filter(|capability| !grants.contains(*capability))
        .collect();
    if missing.iter().next().is_none() {
        return Ok(());
    }
    Err(PrepareError::NotGranted {
        id: module.manifest.id.clone(),
        missing,
    })
}

/// A runtime's backends and grants, to prepare modules on many threads at
/// once ([`Runtime::preparer`]); a candidate it makes is the one the
/// runtime would make.
#[derive(Clone)]
pub struct Preparer {
    backend: Arc<dyn Backend>,
    ordered: Option<Arc<dyn Backend>>,
    grants: Capabilities,
    progress: Progress,
}

impl Preparer {
    /// Starts asynchronous backend work for `version` ([`Backend::warm`])
    /// without blocking until it finishes.
    pub fn warm(&self, version: &KernelVersion) {
        let Body::Kernel {
            prepared,
            routed,
            left,
            ..
        } = &version.body
        else {
            return;
        };
        if routed.is_none() && left.get().is_none() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.backend.warm(prepared.as_ref())
            }));
        }
    }

    /// Finishes `version` on the backend that prepared it
    /// ([`Backend::finish`]), so its first run there waits for nothing; where
    /// the main backend could not build it after all, its runs go to the
    /// ordered backend from now on and finish there. A panic in the backend
    /// leaves it for that run to report.
    pub fn finish(&self, version: &KernelVersion) {
        let Body::Kernel {
            prepared,
            routed,
            left,
            ..
        } = &version.body
        else {
            return;
        };
        if routed.is_some() {
            if let Some(ordered) = self.ordered.as_deref() {
                self.progress.step(version.id(), true, || {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        ordered.finish(prepared.as_ref())
                    }));
                });
            }
            return;
        }
        if left.get().is_none() {
            self.progress.step(version.id(), true, || {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.backend.finish(prepared.as_ref())
                }));
            });
            if let Some(ordered) = self.ordered.as_deref()
                && version.leaves(self.backend.as_ref())
                && let Some(on_ordered) = version.on_ordered(ordered)
            {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    ordered.finish(on_ordered)
                }));
            }
        }
    }

    /// Prepares and finishes `version` on the ordered backend without building
    /// it on the main backend: for Kernels whose small domains route them to
    /// the ordered backend, so their first execution waits for nothing and no
    /// unused device pipeline is built. Where there is no separate ordered
    /// backend, finishes `version` on the main backend instead.
    ///
    /// Side-channel `on_ordered` builds do not touch [`Progress`], matching
    /// [`Preparer::finish`] and `prepare_finished`, so `Stage::Built` strictly
    /// reflects device/primary builds and concurrent main+ordered builds never
    /// race on progress state.
    pub fn finish_ordered(&self, version: &KernelVersion) {
        let Body::Kernel {
            prepared, routed, ..
        } = &version.body
        else {
            return;
        };
        let Some(ordered) = self.ordered.as_deref() else {
            self.progress.step(version.id(), true, || {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.backend.finish(prepared.as_ref())
                }));
            });
            return;
        };
        if routed.is_some() {
            self.progress.step(version.id(), true, || {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    ordered.finish(prepared.as_ref())
                }));
            });
            return;
        }
        if let Some(on_ordered) = version.on_ordered(ordered) {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ordered.finish(on_ordered)
            }));
        }
    }

    /// Says the Kernels `ids` are about to be prepared or finished here, so
    /// what is watched ([`Runtime::progress`]) counts them before they begin.
    pub fn expect<'a>(&self, ids: impl IntoIterator<Item = &'a KernelId>) {
        self.progress.expect(ids);
    }

    /// Prepares `module` to replace `running` as [`Runtime::prepare_later`]
    /// does: made ready where `running` ran.
    pub fn prepare_replacing(
        &self,
        module: Validated,
        source: &str,
        running: &KernelVersion,
    ) -> Result<Candidate, PrepareError> {
        granted_by(&self.grants, &module)?;
        let mut ahead = running.ahead();
        if let Body::Kernel {
            prepared,
            routed: Some(_),
            ..
        } = &running.body
            && let Some(ordered) = self.ordered.as_deref()
        {
            ahead.ordered |= ordered.finished(prepared.as_ref());
        }
        prepare_finished(
            self.backend.as_ref(),
            self.ordered.as_deref(),
            module,
            source.to_owned(),
            ahead,
            &self.progress,
        )
    }

    /// Prepares `module` as [`Runtime::prepare_module`] does.
    pub fn prepare(&self, module: Validated, source: &str) -> Result<Candidate, PrepareError> {
        granted_by(&self.grants, &module)?;
        prepare_on(
            self.backend.as_ref(),
            self.ordered.as_deref(),
            module,
            source.to_owned(),
            &self.progress,
        )
    }
}

fn prepare_on(
    main: &dyn Backend,
    ordered: Option<&dyn Backend>,
    module: Validated,
    source: String,
    progress: &Progress,
) -> Result<Candidate, PrepareError> {
    let id = module.manifest.id.clone();
    progress.step(&id, false, || {
        prepare_unrecorded(main, ordered, module, source)
    })
}

fn prepare_unrecorded(
    main: &dyn Backend,
    ordered: Option<&dyn Backend>,
    module: Validated,
    source: String,
) -> Result<Candidate, PrepareError> {
    let routed = ordered.and_then(|_| main.declines(&module));
    let backend = match ordered {
        Some(ordered) if routed.is_some() => ordered,
        _ => main,
    };
    // Work accounting is one rule in the IR, shared by every backend.
    let run =
        entelechy_ir::account(&module).map_err(|e| PrepareError::Accounting(e.to_string()))?;
    let prepared = prepared_on(backend, &run);
    // The main backend found in preparing it that it cannot run it after
    // all (its device's own compiler failed on a valid shader): it says so
    // now, and the ordered backend runs it, as it runs what the main one
    // declines beforehand.
    let (prepared, routed) = match (prepared, ordered) {
        (Err(error), Some(ordered)) if routed.is_none() => match main.declines(&run) {
            Some(why) => (prepared_on(ordered, &run)?, Some(why)),
            None => return Err(error),
        },
        (prepared, _) => (prepared?, routed),
    };
    Ok(Candidate {
        module,
        run,
        source,
        prepared,
        routed,
        ordered_ahead: None,
    })
}

/// Where a running version ran, so its replacement is made ready there
/// before it takes its place: finished on the main backend
/// ([`Backend::finish`]), prepared on the ordered one for runs the size
/// sends there.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Ahead {
    main: bool,
    ordered: bool,
}

/// `module` prepared as [`prepare_on`] does, made ready where `ahead`
/// says; prepared again where the main backend could not build it after
/// all, for the ordered backend to run.
pub(crate) fn prepare_finished(
    main: &dyn Backend,
    ordered: Option<&dyn Backend>,
    module: Validated,
    source: String,
    ahead: Ahead,
    progress: &Progress,
) -> Result<Candidate, PrepareError> {
    let mut candidate = prepare_on(main, ordered, module, source, progress)?;
    if candidate.routed.is_some() {
        if ahead.ordered
            && let Some(ordered) = ordered
        {
            progress.step(&candidate.module.manifest.id, true, || {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    ordered.finish(candidate.prepared.as_ref())
                }));
            });
        }
        return Ok(candidate);
    }
    if ahead.main {
        progress.step(&candidate.module.manifest.id, true, || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                main.finish(candidate.prepared.as_ref())
            }));
        });
        if ordered.is_some() && main.declines(&candidate.run).is_some() {
            let rerouted = prepare_on(main, ordered, candidate.module, candidate.source, progress)?;
            if let Some(ordered) = ordered {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    ordered.finish(rerouted.prepared.as_ref())
                }));
            }
            return Ok(rerouted);
        }
    }
    if let Some(ordered) = ordered.filter(|_| ahead.ordered) {
        let on_ordered = prepared_quietly(ordered, &candidate.run);
        if let Some(prepared) = on_ordered.as_deref() {
            let _ =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ordered.finish(prepared)));
        }
        candidate.ordered_ahead = Some(on_ordered);
    }
    Ok(candidate)
}

/// `run` prepared on `backend`. A backend panic is reported as a
/// rejection; the candidate is dropped unseen by the registry.
fn prepared_on(backend: &dyn Backend, run: &Validated) -> Result<Box<dyn Prepared>, PrepareError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| backend.prepare(run)))
        .map_err(|panic| {
            let said = panic
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic".to_owned());
            PrepareError::Panicked(said)
        })?
        .map_err(PrepareError::Backend)
}

/// `run` prepared on `backend`, or `None` where it declines or fails it: a
/// run small enough for the ordered backend then stays on the main one.
fn prepared_quietly(backend: &dyn Backend, run: &Validated) -> Option<Box<dyn Prepared>> {
    if backend.declines(run).is_some() {
        return None;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| backend.prepare(run)))
        .ok()?
        .ok()
}

/// What executions answer besides their outputs, kept until taken: bytes
/// moved between Host and device, the device's time for the last
/// execution, and checks of unwaited device runs.
#[derive(Default)]
struct Telemetry {
    /// The device's time for the last execution, when measured; see
    /// [`Runtime::last_measured`].
    last_measured: Option<std::time::Duration>,
    /// Bytes carried since last taken; see [`Runtime::take_moved`].
    moved: Moved,
    /// Whether an unwaited device run failed; see [`Runtime::take_checks`].
    checks: Vec<Box<dyn Check>>,
    /// Device-resident input bytes that kept a small (`<= FEW_ELEMENTS`) run on
    /// the main device instead of routing it to the ordered backend; `0` otherwise.
    held_on_device: u64,
    /// Whether the last execution moved its authorized consumable input's
    /// device storage in place into its output Field.
    consumed_base: bool,
}

impl Telemetry {
    /// Counts what `backend` uploaded since it said `before`.
    fn carried(&mut self, backend: &dyn Backend, before: u64) {
        self.moved.uploaded += backend.uploaded().saturating_sub(before);
    }

    /// Keeps what `backend` measured of the execution just done.
    fn measured(&mut self, backend: &dyn Backend) {
        self.last_measured = backend.last_device_time();
    }
}

/// The Kernel Runtime.
pub struct Runtime {
    host: Host,
    backend: Arc<dyn Backend>,
    /// The backend for ordered work (a scan) when the main one hands it off,
    /// as a GPU runtime does to the JIT. Its inputs are brought into Host
    /// memory; its outputs are Host Fields the main backend uploads.
    ordered: Option<Arc<dyn Backend>>,
    kernels: BTreeMap<KernelId, Arc<KernelVersion>>,
    next_generation: u64,
    /// Moved by every change to what is published.
    revision: u64,
    /// Kernels being prepared, on a worker or inline.
    preparer: prepare::Preparer,
    /// What preparing is doing ([`Runtime::progress`]).
    progress: Progress,
    /// What executions answered besides their outputs.
    telemetry: Telemetry,
    runs: later::Runs,
    /// The capabilities a Kernel may be given; all of them unless set by
    /// [`Runtime::set_grants`]. A Kernel is prepared only when its
    /// requirements are granted, and runs with exactly those.
    grants: Capabilities,
    /// The most operations a run may take, by its elements and its
    /// Kernel's typical work, and go to the ordered backend: a device's
    /// dispatch costs more than a small run takes on the processor. Zero
    /// keeps every run on the main backend.
    small: u64,
    /// Fields the main backend made in this evaluation: a small run that
    /// reads one stays on the main backend, as bringing it back would wait
    /// for the device's work before it. A Field made before, state or an
    /// input, comes back once while the device has little else to do.
    fresh: hash::QuickSet<Handle>,
    /// Fields the main backend made in the previous evaluation, which may
    /// still be in flight under 2-frame device overlap; treated as active on
    /// the device so dynamic `<~` state chains never stall on readbacks.
    prev_fresh: hash::QuickSet<Handle>,
    /// The run that made each Field of this evaluation, wherever it ran,
    /// and whether a run of this evaluation read it.
    made: hash::QuickMap<Handle, (RunKey, bool)>,
    /// Reusable scratch map drained from `made` at evaluation boundaries.
    made_scratch: hash::QuickMap<RunKey, bool>,
    /// Reusable scratch words for building placement keys.
    param_scratch: Vec<u32>,
    /// What the readers of each run in this evaluation would spare it,
    /// summed ([`Runtime::sized_off`]).
    sparing: hash::QuickMap<RunKey, u64>,
    /// What its readers spared each run the last evaluation that made it
    /// and ran any of them: beside `small`, the operations it may take and
    /// go to the ordered backend.
    spared: hash::QuickMap<RunKey, u64>,
    /// Where the last execution ran, and why when off the main backend.
    last_placement: Option<Placement>,
    /// The Kernels whose runs go to the ordered backend while the main one
    /// has not finished them ([`Runtime::set_shown_while_building`]).
    shown_while_building: BTreeSet<KernelId>,
    /// Resident Fields whose readback was queued when they were made
    /// ([`Runtime::prefetch`]), redeemed by [`Runtime::bring_home`].
    coming: hash::QuickMap<Handle, (usize, Box<dyn entelechy_rules::Downloading>)>,
    /// Optional sole-consumer input handle authorized by the graph evaluator
    /// for an in-place device storage move during the next execution.
    consumable: Option<Handle>,
}

impl Runtime {
    /// Creates a runtime over the given backend.
    pub fn with_backend(budget_words: usize, backend: Box<dyn Backend>) -> Self {
        Self::with_backends(budget_words, backend, None)
    }

    /// Creates a runtime over `backend`, with `ordered` running the scans
    /// when given; see [`Runtime::executes_on`].
    pub fn with_backends(
        budget_words: usize,
        backend: Box<dyn Backend>,
        ordered: Option<Box<dyn Backend>>,
    ) -> Self {
        let mut runtime = Self {
            host: Host::new(budget_words),
            backend: Arc::from(backend),
            ordered: ordered.map(Arc::from),
            kernels: BTreeMap::new(),
            next_generation: 1,
            revision: 0,
            preparer: prepare::Preparer::default(),
            progress: Progress::default(),
            telemetry: Telemetry::default(),
            runs: later::Runs::new(),
            grants: Capability::ALL.into_iter().collect(),
            small: DEFAULT_SMALL,
            fresh: hash::QuickSet::default(),
            prev_fresh: hash::QuickSet::default(),
            made: hash::QuickMap::default(),
            made_scratch: hash::QuickMap::default(),
            param_scratch: Vec::new(),
            sparing: hash::QuickMap::default(),
            spared: hash::QuickMap::default(),
            last_placement: None,
            shown_while_building: BTreeSet::new(),
            coming: hash::QuickMap::default(),
            consumable: None,
        };
        // Native operations are published at generation zero, so graphs
        // bind to them like any Kernel.
        for op in NativeOp::ALL {
            runtime.kernels.insert(
                op.id(),
                Arc::new(KernelVersion {
                    id: Arc::new(op.id()),
                    generation: Generation(0),
                    manifest: op.manifest(),
                    source: op.source().to_owned(),
                    body: Body::Native(op),
                }),
            );
        }
        runtime
    }

    /// Starts or stops the preparation worker. With a worker,
    /// [`Runtime::prepare_later`] returns before the backend builds; without
    /// one (or where no thread can start) it prepares inline. Stopping waits
    /// for jobs in flight and keeps their results for [`Runtime::poll`].
    pub fn set_background(&mut self, enabled: bool) {
        if enabled == self.preparer.running() {
            return;
        }
        if enabled {
            self.preparer.start(
                Arc::clone(&self.backend),
                self.ordered.clone(),
                self.progress.clone(),
            );
        } else {
            self.preparer.stop();
        }
    }

    /// Whether a preparation worker is running.
    pub fn background(&self) -> bool {
        self.preparer.running()
    }

    /// Where no thread can start, prepares at most `most` of the queued
    /// modules; elsewhere the workers do and this does nothing. The modules
    /// still waiting.
    pub fn prepare_turn(&mut self, most: usize) -> usize {
        self.preparer.turn(most)
    }

    /// Prepares in turns ([`Runtime::prepare_turn`]) instead of on workers,
    /// as where no thread can start: what a page does, for a test.
    pub fn prepare_in_turns(&mut self) {
        self.preparer.start_turns(
            Arc::clone(&self.backend),
            self.ordered.clone(),
            self.progress.clone(),
        );
    }

    /// Whether it prepares in turns ([`Runtime::prepare_turn`]): where no
    /// thread can start, a new Kernel too waits its turn rather than holding
    /// the sync that found it.
    pub fn prepares_in_turns(&self) -> bool {
        self.preparer.in_turns()
    }

    /// The modules waiting their turn ([`Runtime::prepare_turn`]).
    pub fn prepare_queued(&self) -> usize {
        self.preparer.queued()
    }

    /// Hands a validated module to the worker, or prepares it now when
    /// there is none. `source` is kept for inspection. A replacement is
    /// made ready where the version it replaces ran: finished on the main
    /// backend ([`Backend::finish`]), prepared on the ordered one for runs
    /// the size sends there; so the runs after it takes that version's
    /// place do not wait for it.
    pub fn prepare_later(&mut self, module: Validated, source: String) -> Ticket {
        let ahead = self
            .kernels
            .get(&module.manifest.id)
            .map(|running| {
                let mut ahead = running.ahead();
                if let Body::Kernel {
                    prepared,
                    routed: Some(_),
                    ..
                } = &running.body
                    && let Some(ordered) = self.ordered.as_deref()
                {
                    ahead.ordered |= ordered.finished(prepared.as_ref());
                }
                ahead
            })
            .unwrap_or_default();
        self.prepare_later_ahead(module, source, ahead)
    }

    /// Prepares `module` as [`Runtime::prepare_later`] does, to run in
    /// `beside`'s place (a fused group in its consumer's): made ready on
    /// the main backend where `beside` ran there or was built there, so
    /// its first run waits for no compiler; on the ordered one where
    /// `beside` ran there or was built there.
    pub fn prepare_later_beside(
        &mut self,
        module: Validated,
        source: String,
        beside: &KernelVersion,
    ) -> Ticket {
        let mut ahead = beside.ahead();
        match &beside.body {
            Body::Kernel {
                prepared,
                routed: None,
                ..
            } => {
                ahead.main |= self.backend.finished(prepared.as_ref());
            }
            Body::Kernel {
                prepared,
                routed: Some(_),
                ..
            } => {
                if let Some(ordered) = self.ordered.as_deref() {
                    ahead.ordered |= ordered.finished(prepared.as_ref());
                }
            }
            Body::Native(_) => {}
        }
        self.prepare_later_ahead(module, source, ahead)
    }

    fn prepare_later_ahead(&mut self, module: Validated, source: String, ahead: Ahead) -> Ticket {
        let ticket = self.preparer.ticket();
        if let Err(refused) = self.granted(&module) {
            self.preparer.finish(ticket, Err(refused));
            return ticket;
        }
        self.progress.expect([&module.manifest.id]);
        if let Some((module, source)) = self.preparer.send(ticket, module, source, ahead) {
            let result = prepare_finished(
                self.backend.as_ref(),
                self.ordered.as_deref(),
                module,
                source,
                ahead,
                &self.progress,
            );
            self.preparer.finish(ticket, result);
        }
        ticket
    }

    /// Takes a finished preparation, or `None` while it runs. A ticket is
    /// redeemed once.
    pub fn poll(&mut self, ticket: Ticket) -> Option<Result<Candidate, PrepareError>> {
        self.preparer.poll(ticket)
    }

    /// Uncollected preparations, finished or forgotten. Each holds a module
    /// and its prepared backend state; a session that publishes and evaluates
    /// in step leaves none.
    pub fn uncollected(&self) -> usize {
        self.preparer.uncollected()
    }

    /// Forgets a preparation whose result is unwanted.
    pub fn discard(&mut self, ticket: Ticket) {
        self.preparer.discard(ticket);
    }

    /// Turns a candidate into an unregistered version under the given id,
    /// executable like any pinned version.
    pub fn detach(&mut self, candidate: Candidate, id: KernelId) -> Arc<KernelVersion> {
        let generation = Generation(self.next_generation);
        self.next_generation += 1;
        Arc::new(candidate.into_version(id, generation))
    }

    /// Name of the backend executing Kernels.
    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    /// Whether the main backend executes general compute and native
    /// rasterization on a GPU device (`true` on `wgpu`, `false` on WebGL2 or
    /// processor backends).
    pub fn has_compute_device(&self) -> bool {
        self.backend.has_compute_device()
    }

    /// Whether `native.trace@2` reads its `meshes` and `instances` inputs in
    /// Host memory on the main backend (hardware ray-query TLAS construction).
    pub fn needs_host_trace_instances(&self) -> bool {
        self.backend.needs_host_trace_instances()
    }

    /// Waits for the backend's device to finish what it was given. See
    /// [`Backend::settle_device`].
    pub fn settle_device(&self) {
        self.backend().settle_device();
    }

    /// How long callers have been blocked on the main backend's device in
    /// all ([`Backend::waited`]).
    pub fn device_waited(&self) -> std::time::Duration {
        self.backend.waited()
    }

    /// A mark of every run submitted so far ([`Backend::submitted`]).
    pub fn submitted(&self) -> Option<Box<dyn Check>> {
        self.backend().submitted()
    }

    /// Whether frames are clocked on the device ([`Backend::set_clocked`]).
    pub fn set_clocked(&self, on: bool) {
        self.backend().set_clocked(on);
    }

    /// How many runs the open clocked frame has been given
    /// ([`Backend::clock_mark`]).
    pub fn clock_mark(&self) -> usize {
        self.backend().clock_mark()
    }

    /// Ends a clocked frame, answering its number ([`Backend::end_frame`]).
    pub fn end_frame(&self) -> Option<u64> {
        self.backend().end_frame()
    }

    /// The latest clocked frame the device has done
    /// ([`Backend::clocked_frame`]).
    pub fn clocked_frame(&self) -> Option<ClockedFrame> {
        self.backend().clocked_frame()
    }

    /// What the backends hold of their own between runs
    /// ([`Backend::memory`]): each part named after its backend, in bytes.
    pub fn backend_memory(&self) -> Vec<(String, u64)> {
        std::iter::once(&self.backend)
            .chain(self.ordered.as_ref())
            .flat_map(|backend| {
                let name = backend.name();
                backend
                    .memory()
                    .into_iter()
                    .map(move |(part, bytes)| (format!("{name} {part}"), bytes))
            })
            .collect()
    }

    /// The device's busy time for the latest clocked frame it has done.
    pub fn frame_device_time(&self) -> Option<std::time::Duration> {
        self.clocked_frame().map(|frame| frame.busy())
    }

    /// Whether the backend's device work is done only when
    /// [`Runtime::settle_device`] returns, not when `execute` does.
    pub fn has_device(&self) -> bool {
        self.backend().has_device()
    }

    /// The backend executing Kernels.
    pub fn backend(&self) -> &dyn Backend {
        self.backend.as_ref()
    }

    /// The Host, for interfaces that import and export resources.
    pub fn host(&self) -> &Host {
        &self.host
    }

    /// Brings a resident Field back into Host memory through its owning
    /// backend; a Field in memory stays as it is.
    pub fn materialize(&mut self, handle: Handle) -> Result<(), ExecutionError> {
        self.bring_home(handle).map(|_| ())
    }

    /// Gives a Field a copy on the main backend's device ahead of the runs
    /// that read it ([`Backend::upload`]); answers whether it is there.
    pub fn upload(&mut self, handle: Handle) -> Result<bool, ExecutionError> {
        let backend = Arc::clone(&self.backend);
        let before = backend.uploaded();
        let granted = [Capability::FieldRead].into_iter().collect();
        let uploaded = backend.upload(handle, &mut Scope::new(&mut self.host, granted));
        self.telemetry.carried(backend.as_ref(), before);
        uploaded
    }

    /// A new Field of the elements of `parts`, each a Field's range of
    /// elements kept as `schema` keeps them, one part's after another's,
    /// as `Rows`: joined on the main backend's device where it has one and
    /// an element is whole words ([`Backend::join`]), else in Host memory,
    /// each part brought home.
    pub fn join(
        &mut self,
        parts: &[(Handle, std::ops::Range<usize>)],
        schema: &Schema,
    ) -> Result<Handle, ExecutionError> {
        let count: usize = parts.iter().map(|(_, range)| range.len()).sum();
        // More rows than a `Rows` counts are more than any budget holds.
        let domain = Domain::Rows(u32::try_from(count).unwrap_or(u32::MAX));
        self.join_domain(parts, schema, domain)
    }

    /// Like [`Runtime::join`], joining `parts` into a Field over an explicit
    /// `domain` (`Rows` or `Volume` of 2D texture layers).
    ///
    /// When joining whole layers of identical block-compressed textures into a
    /// `Volume`, concatenates compressed blocks directly (GPU-to-GPU via
    /// `copy_texture_to_texture` on a GPU backend, or raw compressed blocks on
    /// CPU/JIT) without decompressing pixels.
    pub fn join_domain(
        &mut self,
        parts: &[(Handle, std::ops::Range<usize>)],
        schema: &Schema,
        domain: Domain,
    ) -> Result<Handle, ExecutionError> {
        let abi = |e: HostError| ExecutionError::Abi(e.into());
        let mut count = 0usize;
        for (part, range) in parts {
            if self.host.schema(*part).map_err(abi)? != schema {
                return Err(ExecutionError::Device(format!(
                    "a part joined is not kept as {schema}"
                )));
            }
            let has = self.host.domain(*part).map_err(abi)?.count();
            if range.start > range.end || range.end > has {
                return Err(ExecutionError::Device(format!(
                    "a part joined has {has} elements, not {range:?}"
                )));
            }
            count += range.len();
        }
        if count != domain.count() {
            return Err(ExecutionError::Device(format!(
                "the parts joined hold {count} elements, where {domain} takes {}",
                domain.count()
            )));
        }
        let whole_words = schema.element_bytes().is_multiple_of(4);
        if (whole_words || domain.shape() == Shape::Volume)
            && !parts.is_empty()
            && self.backend.has_device()
        {
            let backend = Arc::clone(&self.backend);
            let before = backend.uploaded();
            let granted = [Capability::FieldRead, Capability::FieldWrite]
                .into_iter()
                .collect();
            let joined = backend.join(
                parts,
                schema,
                domain,
                &mut Scope::new(&mut self.host, granted),
            );
            self.telemetry.carried(backend.as_ref(), before);
            if let Some(handle) = joined? {
                return Ok(handle);
            }
        }
        // Zero-decompression Host block concatenation when every part holds
        // whole layers of the same BlockFormat for a Volume array.
        if let Domain::Volume(w, h, _total_layers) = domain
            && !parts.is_empty()
            && let Some(layer_elems) = (w as usize).checked_mul(h as usize).filter(|&n| n > 0)
        {
            let mut common_format: Option<BlockFormat> = None;
            let mut common_mips = u32::MAX;
            let mut all_compressed = true;
            for (part, range) in parts {
                if range.is_empty()
                    || !range.start.is_multiple_of(layer_elems)
                    || !range.len().is_multiple_of(layer_elems)
                {
                    all_compressed = false;
                    break;
                }
                let Ok(data) = self.host.data(*part) else {
                    all_compressed = false;
                    break;
                };
                let pd = data.domain();
                let Some(blocks) = data.blocks() else {
                    all_compressed = false;
                    break;
                };
                if pd.width() != w
                    || pd.height() != h
                    || !matches!(pd.shape(), Shape::Grid | Shape::Volume)
                {
                    all_compressed = false;
                    break;
                }
                match common_format {
                    Some(prev) if prev != blocks.format() => {
                        all_compressed = false;
                        break;
                    }
                    None => common_format = Some(blocks.format()),
                    _ => {}
                }
                common_mips = common_mips.min(blocks.mip_count());
            }
            if all_compressed
                && let Some(format) = common_format
                && common_mips >= 1
                && let Some(total_bytes) = format.mip_chain_byte_len(domain, common_mips)
            {
                let mut joined_bytes = Vec::with_capacity(total_bytes);
                for mip in 0..common_mips {
                    let mip_layer_dom = entelechy_abi::block::mip_domain(Domain::Grid(w, h), mip);
                    let mip_layer_bytes = format.byte_len(mip_layer_dom).expect("valid mip");
                    for (part, range) in parts {
                        let data = self.host.data(*part).map_err(abi)?;
                        let blocks = data.blocks().expect("verified compressed");
                        let mip_slice = blocks.mip_bytes(data.domain(), mip);
                        let src_layer = range.start / layer_elems;
                        let layers = range.len() / layer_elems;
                        let byte_start = src_layer * mip_layer_bytes;
                        let byte_end = (src_layer + layers) * mip_layer_bytes;
                        joined_bytes.extend_from_slice(&mip_slice[byte_start..byte_end]);
                    }
                }
                let blocks =
                    CompressedBlocks::new_with_mips(format, domain, common_mips, joined_bytes)
                        .map_err(abi)?;
                let data = FieldData::from_blocks(domain, blocks).map_err(abi)?;
                return self.host.adopt(data).map_err(abi);
            }
        }
        for (part, _) in parts {
            self.bring_home(*part)?;
        }
        let handle = self
            .host
            .create_for_fill(schema.clone(), domain)
            .map_err(abi)?;
        let mut words = Vec::new();
        if !whole_words {
            let each = schema.value_words();
            for (part, range) in parts {
                let values = self.host.data(*part).map_err(abi)?.values();
                words.extend_from_slice(&values[range.start * each..range.end * each]);
            }
            self.host.write_values(handle, &words).map_err(abi)?;
            return Ok(handle);
        }
        // A part's words at a time: the Host lends one Field's at once.
        let each = schema.element_bytes() / 4;
        let mut at = 0;
        for (part, range) in parts {
            words.clear();
            words.extend_from_slice(
                &self.host.data(*part).map_err(abi)?.storage()
                    [range.start * each..range.end * each],
            );
            self.host.storage_mut(handle).map_err(abi)?[at..at + words.len()]
                .copy_from_slice(&words);
            at += words.len();
        }
        Ok(handle)
    }

    /// Whether two Fields hold the same words: compared in Host memory
    /// when both are there, on the device when both are resident on it, or
    /// across Host and device when one lives on each (so a small node moving
    /// between backends keeps its cache epoch when its output words match).
    /// Fields of different extents or layouts are not.
    pub fn same_words(&self, a: Handle, b: Handle) -> bool {
        if a == b {
            return true;
        }
        let host = &self.host;
        if let (Ok(x), Ok(y)) = (host.data(a), host.data(b)) {
            return x == y;
        }
        let (Ok(domain), Ok(other), Ok(schema), Ok(layout)) = (
            host.domain(a),
            host.domain(b),
            host.schema(a),
            host.schema(b),
        ) else {
            return false;
        };
        if domain != other || schema != layout {
            return false;
        }
        let byte_len = schema.storage_words(domain.count()) * 4;
        if let (Ok(Some(x)), Ok(Some(y))) = (host.resident(a), host.resident(b)) {
            return self.backend.same_resident(x, y, byte_len).unwrap_or(false);
        }
        if host.is_block_compressed(a) || host.is_block_compressed(b) {
            return false;
        }
        let (host_data, device) = match (
            host.data(a),
            host.resident(b),
            host.data(b),
            host.resident(a),
        ) {
            (Ok(h), Ok(Some(d)), _, _) | (_, _, Ok(h), Ok(Some(d))) => (h, d),
            _ => return false,
        };
        self.backend
            .download(device, byte_len)
            .ok()
            .is_some_and(|words| words.as_slice() == host_data.storage())
    }

    /// A Field's words taken later ([`Fetch::take`]): from Host memory
    /// now, or from the device once the work submitted before this call
    /// has run, not waiting for what is submitted since. The Field may be
    /// released meanwhile.
    pub fn fetch(&self, handle: Handle) -> Result<Fetch, ExecutionError> {
        if let Ok(data) = self.host.data(handle) {
            return Ok(Fetch::Here(data.clone()));
        }
        let host = |e: entelechy_abi::HostError| ExecutionError::Abi(e.into());
        let device = self
            .host
            .resident(handle)
            .map_err(host)?
            .ok_or_else(|| ExecutionError::Device("the Field holds no words".into()))?;
        let domain = self.host.domain(handle).map_err(host)?;
        let schema = self.host.schema(handle).map_err(host)?.clone();
        let byte_len = schema.storage_words(domain.count()) * 4;
        let coming = self
            .backend
            .download_later(device, byte_len)
            .map_err(ExecutionError::Device)?;
        Ok(Fetch::Coming {
            schema,
            domain,
            coming,
        })
    }

    /// Queues a resident Field's readback behind the work submitted so far
    /// ([`Backend::download_later`]), so a later [`Runtime::materialize`] or
    /// ordered execution waits only up to this submission, not for device
    /// work submitted after it.
    pub fn prefetch(&mut self, handle: Handle) {
        if self.coming.len() > 64 {
            self.coming
                .retain(|held, _| self.host.domain(*held).is_ok());
        }
        if self.coming.contains_key(&handle) || self.host.data(handle).is_ok() {
            return;
        }
        let (Ok(Some(device)), Ok(domain), Ok(schema)) = (
            self.host.resident(handle),
            self.host.domain(handle),
            self.host.schema(handle),
        ) else {
            return;
        };
        let byte_len = schema.storage_words(domain.count()) * 4;
        if let Ok(coming) = self.backend.download_later(device, byte_len) {
            self.coming.insert(handle, (byte_len, coming));
        }
    }

    /// Releases a Field from the Host, dropping any queued readback for it.
    pub fn release(&mut self, handle: Handle) -> Result<(), HostError> {
        self.coming.remove(&handle);
        self.host.release(handle)
    }

    /// Brings a resident Field's words into Host memory and answers the
    /// bytes moved.
    fn bring_home(&mut self, handle: Handle) -> Result<u64, ExecutionError> {
        // Words kept in memory beside the device's need no trip.
        if self.host.data(handle).is_ok() {
            self.coming.remove(&handle);
            return Ok(0);
        }
        if let Some((byte_len, coming)) = self.coming.remove(&handle) {
            if self
                .host
                .resident(handle)
                .map_err(|e| ExecutionError::Abi(e.into()))?
                .is_none()
            {
                return Ok(0);
            }
            let words = coming.take().map_err(ExecutionError::Device)?;
            self.host
                .materialize(handle, words)
                .map_err(|e| ExecutionError::Abi(e.into()))?;
            self.fresh.remove(&handle);
            self.prev_fresh.remove(&handle);
            return Ok(byte_len as u64);
        }
        let Some(device) = self
            .host
            .resident(handle)
            .map_err(|e| ExecutionError::Abi(e.into()))?
        else {
            return Ok(0);
        };
        let domain = self
            .host
            .domain(handle)
            .map_err(|e| ExecutionError::Abi(e.into()))?;
        // The memory as kept: packed when narrow.
        let byte_len = self
            .host
            .schema(handle)
            .map_err(|e| ExecutionError::Abi(e.into()))?
            .storage_words(domain.count())
            * 4;
        let words = self
            .backend
            .download(device, byte_len)
            .map_err(ExecutionError::Device)?;
        self.host
            .materialize(handle, words)
            .map_err(|e| ExecutionError::Abi(e.into()))?;
        self.fresh.remove(&handle);
        self.prev_fresh.remove(&handle);
        Ok(byte_len as u64)
    }

    /// The image view of a Field of pixels, materialized if resident: an
    /// observation boundary, where device work is waited for.
    pub fn image(&mut self, handle: Handle) -> Result<Image, ExecutionError> {
        self.materialize(handle)?;
        self.host
            .image(handle)
            .map_err(|e| ExecutionError::Abi(e.into()))
    }

    /// Mutable Host access, for interfaces that import and release resources.
    pub fn host_mut(&mut self) -> &mut Host {
        &mut self.host
    }

    /// Backend-prepares a compiled, validated module; `source` is kept for
    /// inspection.
    pub fn prepare_module(
        &self,
        module: Validated,
        source: &str,
    ) -> Result<Candidate, PrepareError> {
        self.granted(&module)?;
        prepare_on(
            self.backend.as_ref(),
            self.ordered.as_deref(),
            module,
            source.to_owned(),
            &self.progress,
        )
    }

    /// Sets the capabilities a Kernel may be given, by whoever runs the
    /// session. A Kernel requiring more is refused at preparation, before any
    /// swap; a published one runs with only what is granted of what it
    /// requires.
    pub fn set_grants(&mut self, grants: Capabilities) {
        self.grants = grants;
    }

    /// The capabilities a Kernel may be given.
    pub fn grants(&self) -> &Capabilities {
        &self.grants
    }

    /// Whether every capability `module` requires is granted: checked first
    /// by preparation, and asked by callers before committing to a module.
    pub fn granted(&self, module: &Validated) -> Result<(), PrepareError> {
        granted_by(&self.grants, module)
    }

    /// What prepares modules as [`Runtime::prepare_module`] does, from any
    /// thread: this runtime's backends and grants, as they are now.
    pub fn preparer(&self) -> Preparer {
        Preparer {
            backend: Arc::clone(&self.backend),
            ordered: self.ordered.clone(),
            grants: self.grants,
            progress: self.progress.clone(),
        }
    }

    /// What preparing is doing, readable from any thread while it runs.
    pub fn progress(&self) -> Progress {
        self.progress.clone()
    }

    /// What a version runs with: what it requires, of what is granted.
    pub(crate) fn scope_grants(&self, version: &KernelVersion) -> Capabilities {
        version
            .manifest()
            .requires
            .iter()
            .filter(|capability| self.grants.contains(*capability))
            .collect()
    }

    /// The device's own time for the last execution, when the backend
    /// measured it (a GPU under a profile); else `None`.
    pub fn last_measured(&self) -> Option<std::time::Duration> {
        self.telemetry.last_measured
    }

    /// What measuring one node costs before the node does anything; see
    /// [`Backend::measurement_floor`].
    pub fn measurement_floor(&self) -> std::time::Duration {
        self.backend.measurement_floor()
    }

    /// The name of the backend a version executes on.
    pub fn executes_on(&self, version: &KernelVersion) -> &'static str {
        self.placement(version).backend
    }

    /// Where a version executes and, off the main backend, why: shown beside
    /// each node in a report.
    pub fn placement(&self, version: &KernelVersion) -> Placement {
        if let (Body::Kernel { prepared, .. }, Some(ordered), None) =
            (&version.body, &self.ordered, version.routed())
            && let Some(why) = self.building(version, prepared.as_ref())
        {
            return Placement {
                backend: ordered.name(),
                routed: Some(Routed::new(why)),
            };
        }
        match (version.routed(), &self.ordered) {
            (Some(why), Some(ordered)) => Placement {
                backend: ordered.name(),
                routed: Some(Routed::new(Why::Declined {
                    main: self.backend.name(),
                    why: Arc::clone(why),
                })),
            },
            _ => Placement {
                backend: self.backend.name(),
                routed: None,
            },
        }
    }

    /// Whether a run of [`FEW_ELEMENTS`] or fewer that reads nothing the
    /// device made in its evaluation goes to the ordered backend: there is
    /// one beside a device, and sizing is on.
    pub fn routes_few(&self) -> bool {
        self.small != 0 && self.ordered.is_some() && self.backend.has_device()
    }

    /// Sets the most operations a run may take and go to the ordered
    /// backend (see [`DEFAULT_SMALL`]); zero keeps every run on the main one.
    pub fn set_small(&mut self, operations: u64) {
        self.small = operations;
    }

    /// The operation budget below which pure Host-input runs route to the
    /// ordered backend ([`Runtime::set_small`]).
    pub fn small_budget(&self) -> u64 {
        self.small
    }

    /// Sets the Kernels whose runs go to the ordered backend while the
    /// main one has not finished them ([`Backend::finished`]), and to the
    /// main one from the run after it has: what a device's compiler still
    /// builds is shown from the processor meanwhile. Which backend runs one
    /// then depends on how long the compiler takes, so only Kernels whose
    /// outputs no state and no written file reads belong here.
    pub fn set_shown_while_building(&mut self, ids: BTreeSet<KernelId>) {
        self.shown_while_building = ids;
    }

    /// Why a run of `version` goes to the ordered backend because the main
    /// one is still building it ([`Runtime::set_shown_while_building`]).
    fn building(&self, version: &KernelVersion, prepared: &dyn Prepared) -> Option<Why> {
        (self.ordered.is_some()
            && self.shown_while_building.contains(version.id())
            && !self.backend.finished(prepared))
        .then(|| Why::Building {
            main: self.backend.name(),
        })
    }

    /// Starts an evaluation: rotates the previous evaluation's fresh device
    /// outputs into `prev_fresh` (still potentially in flight under 2-frame
    /// overlap) and starts a new `fresh` set for this evaluation.
    pub fn begin_evaluation(&mut self) {
        std::mem::swap(&mut self.prev_fresh, &mut self.fresh);
        self.fresh.clear();
        self.consumable = None;
        self.telemetry.consumed_base = false;
        // What the last evaluation's readers spared each run it made. A
        // run none of whose readers ran keeps what they spared it before:
        // readers passed by, their inputs found unchanged, have not
        // stopped sparing it, and taking it for unspared would send it to
        // the main backend for one evaluation and its readers after it,
        // then back, turn and turn about.
        self.made_scratch.clear();
        for (_, (key, read)) in self.made.drain() {
            *self.made_scratch.entry(key).or_default() |= read;
        }
        for (key, read) in self.made_scratch.drain() {
            match self.sparing.remove(&key) {
                Some(spare) => {
                    self.spared.insert(key, spare);
                }
                // Read by runs that spared it nothing: spared nothing.
                None if read => {
                    self.spared.remove(&key);
                }
                None => {}
            }
        }
        self.sparing.clear();
        // Runs of versions since replaced are not kept for ever.
        if self.spared.len() > MAX_SPARED {
            self.spared.clear();
        }
        self.backend.evaluation_begun();
        if let Some(ordered) = &self.ordered {
            ordered.evaluation_begun();
        }
    }

    /// Where the last execution ran, and why when off the main backend.
    pub fn last_placement(&self) -> Option<&Placement> {
        self.last_placement.as_ref()
    }

    /// Device-resident input bytes that kept the last `<= FEW_ELEMENTS` run on
    /// the device instead of routing it to the ordered backend; `0` otherwise.
    pub fn last_held_on_device(&self) -> u64 {
        self.telemetry.held_on_device
    }

    /// Whether the backend the last execution ran on writes the same words
    /// for the same run every time ([`Backend::repeats_exactly`]).
    pub fn last_repeats_exactly(&self) -> bool {
        let Some(placement) = &self.last_placement else {
            return false;
        };
        let mut ran = std::iter::once(&self.backend)
            .chain(self.ordered.as_ref())
            .filter(|backend| backend.name() == placement.backend)
            .peekable();
        ran.peek().is_some() && ran.all(|backend| backend.repeats_exactly())
    }

    /// Returns the device-only byte size of `handle` if reading it on the
    /// ordered backend would stall or exceed `max_promote_bytes`; returns
    /// `None` when `handle` is already in Host memory, not on a device,
    /// prefetched from a prior frame (`coming`), or a settled uncompressed
    /// static Field within `max_promote_bytes` and Host headroom that can be
    /// promoted once.
    fn device_only_bytes(&self, handle: Handle, max_promote_bytes: u64) -> Option<u64> {
        let bytes = || match (self.host.schema(handle), self.host.domain(handle)) {
            (Ok(schema), Ok(domain)) => schema.storage_words(domain.count()) as u64 * 4,
            _ => u64::MAX / 4,
        };
        if self.fresh.contains(&handle) {
            return Some(bytes());
        }
        if self.host.data(handle).is_ok() || self.coming.contains_key(&handle) {
            return None;
        }
        let Ok(Some(_)) = self.host.resident(handle) else {
            return None;
        };
        let needed = bytes();
        if self.prev_fresh.contains(&handle) || self.host.is_block_compressed(handle) {
            return Some(needed);
        }
        let cap = max_promote_bytes.min((self.host.budget_words() as u64).saturating_mul(4) / 4);
        if cap == 0 || needed > cap {
            return Some(needed);
        }
        None
    }

    /// Total device-only bytes across `handles` that keep a run on the device
    /// under `max_promote_bytes` (enforced both per Field and across distinct
    /// promotable static Fields); `None` when every handle is off the device
    /// or promotable within the cap.
    pub fn device_inputs_bytes(
        &self,
        handles: impl IntoIterator<Item = Handle>,
        max_promote_bytes: u64,
    ) -> Option<u64> {
        let mut held_any = false;
        let mut held = 0u64;
        let mut promotable = 0u64;
        let mut seen: Vec<Handle> = Vec::new();
        for handle in handles {
            if let Some(bytes) = self.device_only_bytes(handle, max_promote_bytes) {
                held_any = true;
                held = held.saturating_add(bytes);
            } else if max_promote_bytes > 0
                && !seen.contains(&handle)
                && let Some(bytes) = self.device_only_bytes(handle, 0)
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

    /// Maximum bytes of settled static device-only Fields a single
    /// `<= FEW_ELEMENTS` run may promote once into Host memory.
    pub fn static_promote_cap(&self) -> u64 {
        STATIC_PROMOTE_BYTES.min((self.host.budget_words() as u64).saturating_mul(4) / 4)
    }

    /// Why a run of a Kernel the main backend takes goes to the ordered one
    /// by its size, or `None`: its elements times its typical work are at
    /// most `small` and what its readers spared it, and it reads no Field
    /// the main backend made in this evaluation.
    ///
    /// A run small enough on its own spares each run that made what it
    /// reads `small` less its own work: were they on the main backend, it
    /// would stay there beside them, a dispatch of its own; were they not,
    /// it goes to the ordered backend too. A run its readers spare more
    /// than it takes goes there with them, whichever backend it ran on, so
    /// the choice holds from one evaluation to the next, and spares the
    /// runs it reads what is left, so a chain of small runs goes whole. It
    /// reads the runs and nothing of time.
    /// The second answer is what the run spares those runs, when it is
    /// small enough on its own; [`Runtime::spare`] counts it once it runs.
    fn sized_off(
        &self,
        key: &RunKey,
        run: &Validated,
        typical: &Typical,
        invocation: &Invocation,
        prefer_host: bool,
    ) -> SizedOff {
        if self.small == 0 || self.ordered.is_none() || !self.backend.has_device() {
            return SizedOff::default();
        }
        let typical = typical.of(run, &invocation.params);
        let elements = match run.manifest.mode {
            entelechy_ir::Mode::Reduce | entelechy_ir::Mode::Prefix { .. } => invocation
                .inputs
                .first()
                .and_then(|input| self.host.domain(*input).ok())
                .map_or(0, |domain| domain.count()),
            _ => invocation.domain.count(),
        } as u64;
        // A scatter carries its target whole: where it runs, the target
        // is copied and written there, and its readers take it from there.
        let carried = match run.manifest.mode {
            entelechy_ir::Mode::Scatter { base, .. } => invocation
                .inputs
                .get(base as usize)
                .and_then(|input| self.host.domain(*input).ok())
                .map_or(0, |domain| domain.count() as u64),
            _ => 0,
        };
        let is_few_domain = elements.max(carried) <= FEW_ELEMENTS;
        // What it reads that lives only on the device without an already-queued
        // async readback (`self.coming`): running on the ordered backend would
        // flush the open GPU batch and stall waiting to download it. For
        // `<= FEW_ELEMENTS` runs, settled uncompressed device-only Fields
        // within `static_promote_cap()` (both per-Field and in aggregate) may
        // promote once into Host memory so static assets do not trap small
        // control logic onto the GPU forever.
        let promote_cap = if is_few_domain {
            self.static_promote_cap()
        } else {
            0
        };
        let fresh = self
            .device_inputs_bytes(invocation.inputs.iter().copied(), promote_cap)
            .unwrap_or(0);
        let work = elements.saturating_mul(typical).saturating_add(carried);
        // Fewer elements than one of the device's groups holds gain nothing
        // there, the device running them a thread each, far slower than
        // the processor. They leave it, but for one that reads what the
        // device made in this evaluation: the processor would wait for
        // the device and bring it down, breaking the device's work in
        // two, which pays only when the run itself is long
        // ([`FEW_LONG_WORK`]) and what comes down is not large.
        // What its readers spared it counts as its own budget, and what is
        // left of that it spares the runs it reads in turn: a chain of
        // small runs goes to the ordered backend whole, not its tail alone
        // with the head left on the device for the tail to wait on.
        let spared = self.spared.get(key).copied().unwrap_or(0);
        let budget = self.small.saturating_add(spared);
        let alone = elements.max(carried) <= FEW_ELEMENTS || work <= budget;
        let spare = alone.then(|| budget.saturating_sub(work));
        let few = elements.max(carried) <= FEW_ELEMENTS
            && (fresh == 0 || (work > FEW_LONG_WORK && fresh <= FEW_FRESH_BYTES));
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
            let held_on_device = if elements.max(carried) <= FEW_ELEMENTS {
                fresh
            } else {
                0
            };
            return SizedOff {
                why: None,
                spare,
                held_on_device,
            };
        }
        // When a downstream hardware ray-query `native.trace@2` pass must read
        // this output on the Host (e.g. dynamic TLAS instances), executing a
        // pure host-input producer directly on the ordered (CPU/JIT) backend
        // avoids a GPU batch flush and staging download altogether.
        if prefer_host && elements.max(carried) <= HOST_BOUND_ELEMENTS && work <= HOST_BOUND_WORK {
            return SizedOff {
                why: Some(Why::Small { elements, work }),
                spare,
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

    /// Counts what a run that executes spares each other run that made what
    /// it reads ([`Runtime::sized_off`]).
    /// A reader that spares nothing is noted too: the run it reads was
    /// read in this evaluation, and is spared what its readers of this
    /// evaluation spare it, not what others did before.
    fn spare(&mut self, own: &RunKey, invocation: &Invocation, spare: Option<u64>) {
        let Some(spare) = spare else {
            for input in &invocation.inputs {
                if let Some((_, read)) = self.made.get_mut(input) {
                    *read = true;
                }
            }
            return;
        };
        for input in &invocation.inputs {
            if let Some((key, read)) = self.made.get_mut(input)
                && key != own
            {
                *read = true;
                let sum = self.sparing.entry(key.clone()).or_default();
                *sum = sum.saturating_add(spare);
            }
        }
    }

    /// Remembers which run made `outputs`, for its readers to spare it.
    fn made_by(&mut self, key: RunKey, outputs: &[Handle]) {
        let mut iter = outputs.iter().copied();
        let Some(first) = iter.next() else {
            return;
        };
        for output in iter {
            self.made.insert(output, (key.clone(), false));
        }
        self.made.insert(first, (key, false));
    }

    /// The checks executions answered since the last call, in run order.
    /// Device runs are not waited for; a check reports failure when waited
    /// on. A caller that commits only after waiting on every check matches
    /// the reference's failures exactly.
    pub fn take_checks(&mut self) -> Vec<Box<dyn Check>> {
        std::mem::take(&mut self.telemetry.checks)
    }

    /// The bytes moved between Host memory and a device since the last call;
    /// taken around one node's run, its traffic.
    pub fn take_moved(&mut self) -> Moved {
        std::mem::take(&mut self.telemetry.moved)
    }

    /// Authorizes the next main-backend execution to move `handle`'s purely
    /// device-resident storage in place into its output Field instead of
    /// copying. Cleared automatically after the execution consumes it.
    pub fn set_consumable(&mut self, handle: Option<Handle>) {
        self.consumable = handle;
    }

    /// Whether the last execution moved its authorized consumable input's
    /// device storage in place into its output Field.
    pub fn take_consumed_base(&mut self) -> bool {
        std::mem::take(&mut self.telemetry.consumed_base)
    }

    /// The ordered backend's name, when it is not the main one.
    pub fn ordered_backend_name(&self) -> Option<&'static str> {
        self.ordered.as_ref().map(|backend| backend.name())
    }

    /// Atomically publishes a candidate if `expect` matches the registry.
    /// Existing `Arc<KernelVersion>` holders keep their pinned version.
    pub fn publish(
        &mut self,
        candidate: Candidate,
        expect: Expect,
    ) -> Result<Arc<KernelVersion>, StaleCandidate> {
        self.expected(candidate.id(), expect)?;
        Ok(self.swap_in(candidate))
    }

    /// Publishes several candidates as one change: every expectation is
    /// checked before any swap, so all are published or none. For Kernels
    /// that must change together, such as two sides of one interface.
    pub fn publish_all(
        &mut self,
        candidates: Vec<(Candidate, Expect)>,
    ) -> Result<Vec<Arc<KernelVersion>>, StaleCandidate> {
        let mut seen = std::collections::BTreeSet::new();
        for (candidate, expect) in &candidates {
            self.expected(candidate.id(), *expect)?;
            // One change publishes an id once.
            if !seen.insert(candidate.id().clone()) {
                return Err(StaleCandidate {
                    id: candidate.id().clone(),
                    expected: *expect,
                    actual: None,
                });
            }
        }
        Ok(candidates
            .into_iter()
            .map(|(candidate, _)| self.swap_in(candidate))
            .collect())
    }

    /// Restores exactly these versions and generations, or no version where
    /// an id had none: the undo of a [`Runtime::publish_all`] whose change
    /// was refused. An agent's expectation of what runs holds again.
    pub fn reinstate(&mut self, versions: Vec<(KernelId, Option<Arc<KernelVersion>>)>) {
        self.revision += 1;
        for (id, version) in versions {
            match version {
                Some(version) => {
                    self.kernels.insert(id, version);
                }
                None => {
                    self.kernels.remove(&id);
                }
            }
        }
    }

    /// Whether `expect` holds for `id` now and `id` is not a native
    /// operation.
    fn expected(&self, id: &KernelId, expect: Expect) -> Result<(), StaleCandidate> {
        let actual = self.kernels.get(id).map(|version| version.generation);
        let native = self.kernels.get(id).is_some_and(|v| v.native().is_some());
        let matches = match expect {
            Expect::Absent => actual.is_none(),
            Expect::Generation(generation) => actual == Some(generation),
            Expect::Any => true,
        };
        if native || !matches {
            return Err(StaleCandidate {
                id: id.clone(),
                expected: expect,
                actual,
            });
        }
        Ok(())
    }

    /// Swaps a checked candidate in as the id's next generation.
    fn swap_in(&mut self, candidate: Candidate) -> Arc<KernelVersion> {
        let id = candidate.id().clone();
        let generation = Generation(self.next_generation);
        self.next_generation += 1;
        let version = Arc::new(candidate.into_version(id.clone(), generation));
        self.kernels.insert(id, Arc::clone(&version));
        self.revision += 1;
        version
    }

    /// Prepares and publishes in one step, replacing any current version.
    /// `source` is kept for inspection.
    pub fn load(
        &mut self,
        module: Validated,
        source: &str,
    ) -> Result<Arc<KernelVersion>, LoadError> {
        let candidate = self
            .prepare_module(module, source)
            .map_err(LoadError::Prepare)?;
        self.publish(candidate, Expect::Any)
            .map_err(LoadError::Stale)
    }

    /// The current version of a Kernel.
    pub fn kernel(&self, id: &KernelId) -> Option<Arc<KernelVersion>> {
        self.kernels.get(id).cloned()
    }

    /// All current versions in id order.
    pub fn kernels(&self) -> impl Iterator<Item = &Arc<KernelVersion>> {
        self.kernels.values()
    }

    /// Removes a Kernel from the registry; pinned versions stay executable.
    /// A native operation stays and answers `None`.
    pub fn retire(&mut self, id: &KernelId) -> Option<Arc<KernelVersion>> {
        // A native operation is the Host's own and is never replaced.
        if self
            .kernels
            .get(id)
            .is_some_and(|version| version.native().is_some())
        {
            return None;
        }
        self.revision += 1;
        self.kernels.remove(id)
    }

    /// What every change to the published Kernels moves: the same revision,
    /// the same Kernels.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Executes one Kernel `repeat` times, each time reading input `input`
    /// from the previous time's output `output`: a node placed several times
    /// over its own output. The Fields between runs are made and released
    /// here, visible to nothing else.
    pub fn execute_repeated(
        &mut self,
        version: &KernelVersion,
        invocation: &Invocation,
        repeat: u32,
        chain: (usize, usize),
    ) -> Result<Vec<Handle>, ExecutionError> {
        self.consumable = None;
        self.telemetry.consumed_base = false;
        // A backend that runs every time itself keeps the Fields between.
        if let Body::Kernel {
            run,
            prepared,
            typical,
            ran_main,
            ..
        } = &version.body
            && version.routed().is_none()
            && self.building(version, prepared.as_ref()).is_none()
        {
            let key = run_key(version, invocation, &mut self.param_scratch);
            let sized = self.sized_off(&key, run, typical, invocation, false);
            if sized.why.is_none() {
                self.spare(&key, invocation, sized.spare);
                let granted = self.scope_grants(version);
                let backend = Arc::clone(&self.backend);
                let before = backend.uploaded();
                let answered = {
                    let mut scope = Scope::new(&mut self.host, granted);
                    backend.execute_repeated(
                        prepared.as_ref(),
                        run,
                        invocation,
                        &mut scope,
                        repeat,
                        chain,
                    )
                };
                self.telemetry.carried(backend.as_ref(), before);
                // The main backend could not build it as the runs needed it: they
                // are made one by one where it now goes.
                let left = matches!(answered, Some(Err(_)))
                    && self.ordered.is_some()
                    && version.leaves(backend.as_ref());
                if let Some(outputs) = answered.filter(|_| !left) {
                    self.telemetry.measured(backend.as_ref());
                    self.telemetry.held_on_device = sized.held_on_device;
                    if outputs.is_ok() {
                        ran_main.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.last_placement = Some(Placement {
                        backend: backend.name(),
                        routed: None,
                    });
                    let outputs = held_to(version.manifest(), &mut self.host, outputs)?;
                    self.fresh.extend(outputs.iter().copied());
                    self.made_by(key, &outputs);
                    return Ok(outputs);
                }
            }
        }
        let (input, output) = chain;
        let mut invocation = invocation.clone();
        let mut held: Option<Vec<Handle>> = None;
        for _ in 0..repeat.max(1) {
            let outputs = match self.execute(version, &invocation) {
                Ok(outputs) => outputs,
                Err(error) => {
                    for handle in held.into_iter().flatten() {
                        let _ = self.host.release(handle);
                    }
                    return Err(error);
                }
            };
            invocation.inputs[input] = outputs[output];
            // The previous output has one reader, so it goes once read.
            if let Some(gone) = held.replace(outputs) {
                for handle in gone {
                    let _ = self.host.release(handle);
                }
            }
        }
        Ok(held.expect("a run of at least one"))
    }

    /// Whether `version` can execute on the main backend as a GPU-driven
    /// indirect scatter driven by a device-resident count (zero GPU->CPU readback).
    pub fn supports_indirect_scatter(&self, version: &KernelVersion, bounded: bool) -> bool {
        let Body::Kernel { run, prepared, .. } = &version.body else {
            return false;
        };
        version.routed().is_none()
            && self.building(version, prepared.as_ref()).is_none()
            && self
                .backend
                .supports_indirect_scatter(prepared.as_ref(), run, bounded)
    }

    /// Executes a `Mode::Scatter` whose 1D execution count stays on the device
    /// (`indirect`), avoiding a GPU->CPU readback stall. Returns `None` if the
    /// backend declines indirect dispatch for this call.
    pub fn execute_indirect_scatter(
        &mut self,
        version: &KernelVersion,
        invocation: &Invocation,
        indirect: IndirectCount,
    ) -> Option<Result<Vec<Handle>, ExecutionError>> {
        let Body::Kernel {
            run,
            prepared,
            ran_main,
            ..
        } = &version.body
        else {
            return None;
        };
        if version.routed().is_some() || self.building(version, prepared.as_ref()).is_some() {
            return None;
        }
        let granted = self.scope_grants(version);
        self.telemetry.last_measured = None;
        self.telemetry.held_on_device = 0;
        self.telemetry.consumed_base = false;
        let consumable = self.consumable.take();
        let backend = Arc::clone(&self.backend);
        let before = backend.uploaded();
        let (answered, consumed) = {
            let mut scope = Scope::with_consumable(&mut self.host, granted, consumable);
            let answered = backend.execute_indirect_scatter(
                prepared.as_ref(),
                run,
                invocation,
                &mut scope,
                indirect,
            );
            (answered, scope.was_consumed())
        };
        self.telemetry.consumed_base = consumed;
        let Some(answered) = answered else {
            if !consumed {
                self.consumable = consumable;
            }
            return None;
        };
        self.telemetry.carried(backend.as_ref(), before);
        self.telemetry.measured(backend.as_ref());
        let outputs = answered.map(|(outputs, check)| {
            self.telemetry.checks.extend(check);
            outputs
        });
        if outputs.is_ok() {
            ran_main.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.last_placement = Some(Placement {
            backend: backend.name(),
            routed: None,
        });
        let key = run_key(version, invocation, &mut self.param_scratch);
        let result = held_to(version.manifest(), &mut self.host, outputs);
        if let Ok(ref handles) = result {
            self.fresh.extend(handles.iter().copied());
            self.made_by(key, handles);
        }
        Some(result)
    }

    /// Executes a pinned version, with the Host scoped to exactly the
    /// capabilities the manifest declares.
    pub fn execute(
        &mut self,
        version: &KernelVersion,
        invocation: &Invocation,
    ) -> Result<Vec<Handle>, ExecutionError> {
        self.execute_inner(version, invocation, false)
    }

    /// Executes like [`Runtime::execute`], hinting that a downstream operation
    /// (such as hardware ray-query `native.trace@2` TLAS construction) must
    /// read the output in Host memory, so modest pure host-input producers
    /// prefer the ordered (CPU/JIT) backend over a GPU round-trip.
    pub fn execute_for_host(
        &mut self,
        version: &KernelVersion,
        invocation: &Invocation,
    ) -> Result<Vec<Handle>, ExecutionError> {
        self.execute_inner(version, invocation, true)
    }

    fn execute_inner(
        &mut self,
        version: &KernelVersion,
        invocation: &Invocation,
        prefer_host: bool,
    ) -> Result<Vec<Handle>, ExecutionError> {
        let granted = self.scope_grants(version);
        // Cleared per execution: a backend that does not measure this one
        // answers `None`.
        self.telemetry.last_measured = None;
        self.telemetry.held_on_device = 0;
        self.telemetry.consumed_base = false;
        let consumable = self.consumable.take();
        match &version.body {
            Body::Kernel {
                run,
                prepared,
                typical,
                ran_main,
                ..
            } => {
                let key = run_key(version, invocation, &mut self.param_scratch);
                // The ordered backend, when the main one left the Kernel to
                // it or the run is small enough; the main one otherwise.
                let mut held_on_device = 0u64;
                let sized = match version.routed() {
                    Some(_) => None,
                    None => match self.building(version, prepared.as_ref()) {
                        Some(why) => Some(why),
                        None => {
                            let decided =
                                self.sized_off(&key, run, typical, invocation, prefer_host);
                            self.spare(&key, invocation, decided.spare);
                            held_on_device = decided.held_on_device;
                            decided.why
                        }
                    },
                };
                let off: Option<(Arc<dyn Backend>, &dyn Prepared, Why)> =
                    match (&self.ordered, version.routed(), sized) {
                        (Some(ordered), Some(why), _) => {
                            version.on_ordered(ordered.as_ref()).map(|on| {
                                (
                                    Arc::clone(ordered),
                                    on,
                                    Why::Declined {
                                        main: self.backend.name(),
                                        why: Arc::clone(why),
                                    },
                                )
                            })
                        }
                        (Some(ordered), None, Some(why)) => version
                            .on_ordered(ordered.as_ref())
                            .map(|on| (Arc::clone(ordered), on, why)),
                        _ => None,
                    };
                if off.is_none() {
                    self.telemetry.held_on_device = held_on_device;
                }
                if off.is_some() {
                    // The ordered backend reads Host memory, so resident
                    // Fields come back first.
                    for handle in &invocation.inputs {
                        let brought = self.bring_home(*handle)?;
                        self.telemetry.moved.downloaded += brought;
                    }
                }
                let (backend, prepared, placement) = match off {
                    Some((backend, on, why)) => {
                        let name = backend.name();
                        (
                            backend,
                            on,
                            Placement {
                                backend: name,
                                routed: Some(Routed::new(why)),
                            },
                        )
                    }
                    None => (
                        Arc::clone(&self.backend),
                        prepared.as_ref(),
                        Placement {
                            backend: self.backend.name(),
                            routed: None,
                        },
                    ),
                };
                let before = backend.uploaded();
                let main_consumable = placement.routed.is_none().then_some(consumable).flatten();
                let (outputs, consumed) = {
                    let mut scope =
                        Scope::with_consumable(&mut self.host, granted, main_consumable);
                    let outputs = backend.execute_checked(prepared, run, invocation, &mut scope);
                    (outputs, scope.was_consumed())
                };
                self.telemetry.consumed_base = consumed;
                self.telemetry.carried(backend.as_ref(), before);
                self.telemetry.measured(backend.as_ref());
                let outputs = outputs.map(|(outputs, check)| {
                    self.telemetry.checks.extend(check);
                    outputs
                });
                let main = placement.routed.is_none();
                if main {
                    // The main backend could not build it as this run needed
                    // it: the run is made again where it now goes.
                    if outputs.is_err()
                        && self.ordered.is_some()
                        && version.leaves(self.backend.as_ref())
                    {
                        return self.execute_inner(version, invocation, prefer_host);
                    }
                    if outputs.is_ok() {
                        ran_main.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                self.last_placement = Some(placement);
                let outputs = held_to(version.manifest(), &mut self.host, outputs)?;
                if main {
                    self.fresh.extend(outputs.iter().copied());
                }
                self.made_by(key, &outputs);
                Ok(outputs)
            }
            Body::Native(op) => {
                // Redeem any already-queued async prefetch for hardware RT
                // `meshes` (3) / `instances` (4) so `trace_hw` reads Host RAM
                // directly without triggering a redundant synchronous download.
                if *op == NativeOp::TraceInstances && self.backend.needs_host_trace_instances() {
                    for slot in [3usize, 4usize] {
                        if let Some(&handle) = invocation.inputs.get(slot)
                            && self.coming.contains_key(&handle)
                        {
                            let brought = self.bring_home(handle)?;
                            self.telemetry.moved.downloaded += brought;
                        }
                    }
                }
                self.last_placement = Some(Placement {
                    backend: self.backend.name(),
                    routed: None,
                });
                let backend = Arc::clone(&self.backend);
                let before = backend.uploaded();
                let outputs = {
                    let mut scope = Scope::new(&mut self.host, granted);
                    backend.execute_native(*op, invocation, &mut scope)
                };
                self.telemetry.carried(backend.as_ref(), before);
                self.telemetry.measured(backend.as_ref());
                let outputs = held_to(version.manifest(), &mut self.host, outputs)?;
                self.fresh.extend(outputs.iter().copied());
                Ok(outputs)
            }
        }
    }
}

/// What a backend handed back, held to the manifest: one Field per
/// declared output, in order. Another count is a broken contract: what
/// it made is released and the execution fails.
pub(crate) fn held_to(
    manifest: &Manifest,
    host: &mut Host,
    outputs: Result<Vec<Handle>, ExecutionError>,
) -> Result<Vec<Handle>, ExecutionError> {
    let outputs = outputs?;
    if outputs.len() == manifest.outputs.len() {
        return Ok(outputs);
    }
    for handle in &outputs {
        let _ = host.release(*handle);
    }
    Err(ExecutionError::Device(format!(
        "the backend gave {} Field(s) for `{}`, which declares {} output(s)",
        outputs.len(),
        manifest.id,
        manifest.outputs.len()
    )))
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

/// Outcome of [`Runtime::sized_off`]: optional routing reason, spare budget
/// passed to upstream producers, and device-resident input bytes that held a
/// small (`<= FEW_ELEMENTS`) run on the device.
#[derive(Default)]
struct SizedOff {
    why: Option<Why>,
    spare: Option<u64>,
    held_on_device: u64,
}

#[derive(Clone, PartialEq, Eq)]
enum Why {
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
    fn new(why: Why) -> Self {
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

/// Bytes carried between Host memory and a device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Moved {
    /// Brought to a device from Host memory.
    pub uploaded: u64,
    /// Brought back to Host memory from a device, for a backend that reads
    /// there.
    pub downloaded: u64,
}

/// A Field's words on their way: [`Runtime::fetch`].
pub enum Fetch {
    /// In Host memory already.
    Here(FieldData),
    /// Coming from a device.
    Coming {
        /// How the words are laid out.
        schema: Schema,
        /// Over what extent.
        domain: Domain,
        /// The words on their way.
        coming: Box<dyn Downloading>,
    },
}

impl Fetch {
    /// The Field's words, once they have come.
    pub fn take(self) -> Result<FieldData, ExecutionError> {
        match self {
            Self::Here(data) => Ok(data),
            Self::Coming {
                schema,
                domain,
                coming,
            } => {
                let words = coming.take().map_err(ExecutionError::Device)?;
                FieldData::from_storage(schema, domain, words)
                    .map_err(|e| ExecutionError::Abi(e.into()))
            }
        }
    }
}
