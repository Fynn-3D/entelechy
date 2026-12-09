//! Published Kernel versions, candidates, preparation helpers, errors,
//! transfer handles, and execution telemetry.

use std::fmt;
use std::sync::Arc;

use entelechy_abi::{Capabilities, Domain, FieldData, Schema};
use entelechy_ir::{IrHash, KernelId, Manifest, Validated};
use entelechy_rules::{Backend, Check, Downloading, ExecutionError, NativeOp, Prepared};

use crate::cache::{CachedMain, PreparedCache};
use crate::placement::Typical;
use crate::progress::Progress;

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
pub(crate) enum Body {
    Kernel {
        /// The Kernel as compiled, read by fusion and inspection.
        module: Box<Validated>,
        /// Content-addressed alpha-canonical semantic identity of `module`.
        semantic_hash: IrHash,
        /// The module the backend runs: the Kernel with its work accounted
        /// ([`entelechy_ir::account`]).
        run: Box<Validated>,
        prepared: Arc<dyn Prepared>,
        /// Why the main backend left it to the ordered one, decided when it
        /// was prepared; `None` when it runs on the main backend.
        routed: Option<Arc<str>>,
        /// The operations one element takes as a rule
        /// ([`Validated::typical_work`]), for sizing a run.
        typical: Typical,
        /// The module prepared on the ordered backend, the first time a run
        /// small enough goes there; `None` when that backend refuses it.
        on_ordered: std::sync::OnceLock<Option<Arc<dyn Prepared>>>,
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
    pub(crate) id: Arc<KernelId>,
    pub(crate) generation: Generation,
    pub(crate) manifest: Manifest,
    pub(crate) source: String,
    pub(crate) body: Body,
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

    pub(crate) fn id_arc(&self) -> Arc<KernelId> {
        Arc::clone(&self.id)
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

    /// Content-addressed semantic IR identity, or `None` for a native operation.
    pub fn semantic_hash(&self) -> Option<IrHash> {
        match &self.body {
            Body::Kernel { semantic_hash, .. } => Some(*semantic_hash),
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
        self.on_ordered_cached(ordered, None)
    }

    /// Like [`KernelVersion::on_ordered`], consulting `cache` by semantic
    /// [`IrHash`] before compiling on `ordered`.
    pub(crate) fn on_ordered_cached(
        &self,
        ordered: &dyn Backend,
        cache: Option<&PreparedCache>,
    ) -> Option<&dyn Prepared> {
        match &self.body {
            Body::Kernel {
                routed: Some(_),
                prepared,
                ..
            } => Some(prepared.as_ref()),
            Body::Kernel {
                semantic_hash,
                run,
                on_ordered,
                ..
            } => on_ordered
                .get_or_init(|| prepared_quietly_cached(ordered, *semantic_hash, run, cache))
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
    /// Content-addressed semantic identity of `module`.
    semantic_hash: IrHash,
    /// The module the backend prepared: `module` with its work accounted.
    run: Validated,
    source: String,
    prepared: Arc<dyn Prepared>,
    /// Why the main backend left it to the ordered one, if it did.
    routed: Option<Arc<str>>,
    /// What it was prepared with on the ordered backend before it was
    /// ready, for runs the size sends there; `None` when it was not.
    ordered_ahead: Option<Option<Arc<dyn Prepared>>>,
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

    /// Content-addressed semantic IR identity of this candidate.
    pub fn semantic_hash(&self) -> IrHash {
        self.semantic_hash
    }

    /// The version made of it, as `id` at `generation`.
    pub(crate) fn into_version(self, id: KernelId, generation: Generation) -> KernelVersion {
        KernelVersion {
            id: Arc::new(id),
            generation,
            manifest: self.module.manifest.clone(),
            source: self.source,
            body: Body::Kernel {
                typical: Typical::from_validated(&self.run),
                module: Box::new(self.module),
                semantic_hash: self.semantic_hash,
                run: Box::new(self.run),
                prepared: self.prepared,
                routed: self.routed,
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

/// A preparation handed to the worker; redeemed with [`crate::Runtime::poll`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ticket(pub(crate) u64);

impl fmt::Display for Ticket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "t{}", self.0)
    }
}

/// Whether every capability `module` requires is in `grants`.
pub(crate) fn granted_by(grants: &Capabilities, module: &Validated) -> Result<(), PrepareError> {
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
/// once ([`crate::Runtime::preparer`]); a candidate it makes is the one the
/// runtime would make.
#[derive(Clone)]
pub struct Preparer {
    pub(crate) backend: Arc<dyn Backend>,
    pub(crate) ordered: Option<Arc<dyn Backend>>,
    pub(crate) grants: Capabilities,
    pub(crate) progress: Progress,
    pub(crate) cache: PreparedCache,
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
                && let Some(on_ordered) = version.on_ordered_cached(ordered, Some(&self.cache))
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
        if let Some(on_ordered) = version.on_ordered_cached(ordered, Some(&self.cache)) {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ordered.finish(on_ordered)
            }));
        }
    }

    /// Says the Kernels `ids` are about to be prepared or finished here, so
    /// what is watched ([`crate::Runtime::progress`]) counts them before they begin.
    pub fn expect<'a>(&self, ids: impl IntoIterator<Item = &'a KernelId>) {
        self.progress.expect(ids);
    }

    /// Prepares `module` to replace `running` as [`crate::Runtime::prepare_later`]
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
            &self.cache,
        )
    }

    /// Prepares `module` as [`crate::Runtime::prepare_module`] does.
    pub fn prepare(&self, module: Validated, source: &str) -> Result<Candidate, PrepareError> {
        granted_by(&self.grants, &module)?;
        prepare_on(
            self.backend.as_ref(),
            self.ordered.as_deref(),
            module,
            source.to_owned(),
            &self.progress,
            &self.cache,
        )
    }
}

pub(crate) fn prepare_on(
    main: &dyn Backend,
    ordered: Option<&dyn Backend>,
    module: Validated,
    source: String,
    progress: &Progress,
    cache: &PreparedCache,
) -> Result<Candidate, PrepareError> {
    let id = module.manifest.id.clone();
    progress.step(&id, false, || {
        prepare_unrecorded(main, ordered, module, source, cache)
    })
}

fn prepare_unrecorded(
    main: &dyn Backend,
    ordered: Option<&dyn Backend>,
    module: Validated,
    source: String,
    cache: &PreparedCache,
) -> Result<Candidate, PrepareError> {
    let semantic_hash = module.semantic_hash();
    let routed = ordered.and_then(|_| main.declines(&module));
    let backend = match ordered {
        Some(ordered) if routed.is_some() => ordered,
        _ => main,
    };
    let cacheable = backend.shares_prepared_by_semantic_hash();

    if cacheable {
        if let Some(why) = routed.as_ref() {
            if let Some(cached) = cache.get_routed(semantic_hash) {
                return Ok(Candidate {
                    module,
                    semantic_hash,
                    run: cached.run,
                    source,
                    prepared: cached.prepared,
                    routed: Some(Arc::from(why.as_str())),
                    ordered_ahead: None,
                });
            }
        } else if let Some(cached) = cache.get_main(semantic_hash) {
            let stale = ordered.is_some() && main.declines(&cached.run).is_some();
            if !stale {
                return Ok(Candidate {
                    module,
                    semantic_hash,
                    run: cached.run,
                    source,
                    prepared: cached.prepared,
                    routed: None,
                    ordered_ahead: None,
                });
            }
            cache.invalidate_main(semantic_hash);
        }
        cache.record_miss();
    }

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
    let prepared: Arc<dyn Prepared> = Arc::from(prepared);
    let routed: Option<Arc<str>> = routed.map(Arc::from);
    let actual_cacheable = match (&routed, ordered) {
        (Some(_), Some(ordered)) => ordered.shares_prepared_by_semantic_hash(),
        _ => main.shares_prepared_by_semantic_hash(),
    };
    if actual_cacheable {
        let entry = CachedMain {
            run: run.clone(),
            prepared: Arc::clone(&prepared),
        };
        if routed.is_some() {
            cache.insert_routed(semantic_hash, entry);
        } else {
            cache.insert_main(semantic_hash, entry);
        }
    }
    Ok(Candidate {
        module,
        semantic_hash,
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
    pub(crate) main: bool,
    pub(crate) ordered: bool,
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
    cache: &PreparedCache,
) -> Result<Candidate, PrepareError> {
    let mut candidate = prepare_on(main, ordered, module, source, progress, cache)?;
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
            cache.invalidate_main(candidate.semantic_hash);
            let rerouted = prepare_on(
                main,
                ordered,
                candidate.module,
                candidate.source,
                progress,
                cache,
            )?;
            if let Some(ordered) = ordered {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    ordered.finish(rerouted.prepared.as_ref())
                }));
            }
            return Ok(rerouted);
        }
    }
    if let Some(ordered) = ordered.filter(|_| ahead.ordered) {
        let on_ordered = prepared_quietly_cached(
            ordered,
            candidate.semantic_hash,
            &candidate.run,
            Some(cache),
        );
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

/// `run` prepared on `backend`, consulting `cache` by `semantic_hash` first,
/// or `None` where `backend` declines or fails it.
fn prepared_quietly_cached(
    backend: &dyn Backend,
    semantic_hash: IrHash,
    run: &Validated,
    cache: Option<&PreparedCache>,
) -> Option<Arc<dyn Prepared>> {
    let cache = cache.filter(|_| backend.shares_prepared_by_semantic_hash());
    if let Some(cache) = cache
        && let Some(hit) = cache.get_ordered(semantic_hash)
    {
        return Some(hit);
    }
    if backend.declines(run).is_some() {
        return None;
    }
    let prepared: Arc<dyn Prepared> =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| backend.prepare(run)))
            .ok()?
            .ok()
            .map(Arc::from)?;
    if let Some(cache) = cache {
        cache.insert_ordered(semantic_hash, Arc::clone(&prepared));
    }
    Some(prepared)
}

/// What executions answer besides their outputs, kept until taken: bytes
/// moved between Host and device, the device's time for the last
/// execution, and checks of unwaited device runs.
#[derive(Default)]
pub(crate) struct Telemetry {
    /// The device's time for the last execution, when measured; see
    /// [`crate::Runtime::last_measured`].
    pub(crate) last_measured: Option<std::time::Duration>,
    /// Bytes carried since last taken; see [`crate::Runtime::take_moved`].
    pub(crate) moved: Moved,
    /// Whether an unwaited device run failed; see [`crate::Runtime::take_checks`].
    pub(crate) checks: Vec<Box<dyn Check>>,
    /// Device-resident input bytes that kept a small (`<= FEW_ELEMENTS`) run on
    /// the main device instead of routing it to the ordered backend; `0` otherwise.
    pub(crate) held_on_device: u64,
    /// Whether the last execution moved its authorized consumable input's
    /// device storage in place into its output Field.
    pub(crate) consumed_base: bool,
}

impl Telemetry {
    /// Counts what `backend` uploaded since it said `before`.
    pub(crate) fn carried(&mut self, backend: &dyn Backend, before: u64) {
        self.moved.uploaded += backend.uploaded().saturating_sub(before);
    }

    /// Keeps what `backend` measured of the execution just done.
    pub(crate) fn measured(&mut self, backend: &dyn Backend) {
        self.last_measured = backend.last_device_time();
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

/// A Field's words on their way: [`crate::Runtime::fetch`].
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
