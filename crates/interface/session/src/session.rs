//! The session: its runtime, evaluator and backing scene (either live
//! source documents or a compiled [`crate::bundle::Bundle`]).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
#[cfg(feature = "documents")]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "documents")]
use entelechy_documents::{Event, inputs, kernels, scene, writes};
use entelechy_graph::{EvaluateError, Evaluator, Graph, Report};
use entelechy_kernel::{Backend, Context, Handle, KernelId, Runtime, Value};

use crate::{Limits, SessionError};

#[cfg(feature = "documents")]
mod bake;
mod bundled;
#[cfg(feature = "documents")]
mod compose;
mod grad;
#[cfg(feature = "documents")]
mod inspect;
#[cfg(feature = "documents")]
mod project;
pub(crate) mod prove;
#[cfg(feature = "documents")]
mod publish;
mod saves;
pub(crate) mod solve;
#[cfg(feature = "documents")]
mod source;
#[cfg(feature = "documents")]
mod time;

#[cfg(all(
    feature = "jit",
    not(target_os = "ios"),
    any(feature = "cpu", target_os = "ios")
))]
pub(super) const BEST: &[&str] = &["gpu", "jit", "cpu"];
#[cfg(all(
    feature = "jit",
    not(target_os = "ios"),
    not(any(feature = "cpu", target_os = "ios"))
))]
pub(super) const BEST: &[&str] = &["gpu", "jit"];
#[cfg(all(
    not(all(feature = "jit", not(target_os = "ios"))),
    all(
        feature = "native-jit",
        not(target_arch = "wasm32"),
        not(target_os = "ios")
    ),
    any(feature = "cpu", target_os = "ios")
))]
pub(super) const BEST: &[&str] = &["gpu", "native", "aot", "cpu"];
#[cfg(all(
    not(all(feature = "jit", not(target_os = "ios"))),
    all(
        feature = "native-jit",
        not(target_arch = "wasm32"),
        not(target_os = "ios")
    ),
    not(any(feature = "cpu", target_os = "ios"))
))]
pub(super) const BEST: &[&str] = &["gpu", "native"];
#[cfg(all(
    not(all(feature = "jit", not(target_os = "ios"))),
    not(all(
        feature = "native-jit",
        not(target_arch = "wasm32"),
        not(target_os = "ios")
    )),
    any(feature = "cpu", target_os = "ios")
))]
pub(super) const BEST: &[&str] = &["gpu", "aot", "cpu"];
#[cfg(all(
    not(all(feature = "jit", not(target_os = "ios"))),
    not(all(
        feature = "native-jit",
        not(target_arch = "wasm32"),
        not(target_os = "ios")
    )),
    not(any(feature = "cpu", target_os = "ios"))
))]
pub(super) const BEST: &[&str] = &["gpu"];

/// One live world's document/bundle backing, warm graph evaluator, and
/// Post-Quantum capsule provenance.
///
/// [`Session`] holds the active `World` directly; inactive multiverse branches
/// park their `World` inside [`crate::multiverse::BranchWorkspace`] and swap it
/// with `Session` in one O(1) exchange so backing, evaluator, and PQ provenance
/// can never drift out of sync.
pub(crate) struct World {
    pub(crate) backing: Backing,
    pub(crate) evaluator: Evaluator,
    pub(crate) capsule_trust: Option<crate::capsule::CapsuleTrust>,
    pub(crate) capsule_sources: Vec<(String, String)>,
    pub(crate) forked_from: Option<[u8; 32]>,
    /// Per-world zero-trust loop-iteration cap applied while this world is
    /// active on a shared multiverse `Runtime`.
    pub(crate) sandbox_work: Option<u64>,
    /// Transient non-destructive node-port output overrides (`(node, port) -> Handle`),
    /// scoped per `World` so multiverse branches stay isolated.
    pub(crate) port_overrides: BTreeMap<(entelechy_graph::NodeId, String), Handle>,
    /// Cached overridden graph view keyed by `(base_graph_weak, override_keys)` so
    /// value-only updates preserve `Arc<Graph>` identity and avoid replanning.
    pub(crate) override_graph_cache: Option<OverrideGraphCache>,
    /// Monotonic counter bumped whenever any port override value or set changes.
    pub(crate) override_epoch: u64,
}

impl World {
    pub(crate) fn new(backing: Backing) -> Self {
        Self {
            backing,
            evaluator: Evaluator::new(),
            capsule_trust: None,
            capsule_sources: Vec::new(),
            forked_from: None,
            sandbox_work: None,
            port_overrides: BTreeMap::new(),
            override_graph_cache: None,
            override_epoch: 0,
        }
    }

    /// Releases every Host handle retained by this parked world's backing
    /// inputs, transient port overrides, and warm evaluator cache.
    pub(crate) fn release_handles(mut self, runtime: &mut Runtime) {
        for handle in self.backing.handles().values().copied() {
            let _ = runtime.release(handle);
        }
        for (_, handle) in std::mem::take(&mut self.port_overrides) {
            let _ = runtime.release(handle);
        }
        self.override_graph_cache = None;
        self.evaluator.clear(runtime);
    }
}

/// A scene, the Kernels it uses, and the runtime state built from them.
pub struct Session {
    pub(crate) world: World,
    /// The inputs whose Host copies were let go once on a device
    /// ([`Session::let_go_of_input_copies`]).
    pub(crate) copies_let_go: BTreeSet<Handle>,
    pub(super) runtime: Runtime,
    /// Baseline per-run Host work cap this session opened with; restored when
    /// switching back from a stricter sandboxed capsule `World`.
    pub(crate) base_work: u64,
    /// Compiled VJP and fan-out accumulator Kernels cached across `grad` calls,
    /// keyed by `(KernelId, Generation, AdjointTarget)` so hot-reloads
    /// automatically invalidate stale VJP pipelines.
    pub(super) adjoint_cache: entelechy_graph::adjoint::AdjointCache,
    /// The Kernels the graph's nodes use on the main backend, by the version
    /// last seen ([`Session::finish_used`]).
    used: BTreeMap<KernelId, entelechy_kernel::Generation>,
    /// The `few`-only and `small`-budget Kernels finished ahead on the ordered
    /// backend, by the version last seen ([`Session::finish_used`]).
    used_ordered: BTreeMap<KernelId, entelechy_kernel::Generation>,
    /// Last inputs observed by [`Session::finish_used`]; when every field
    /// matches and no background finish thread is in flight, steady-state
    /// frames skip graph reachability, `runs_off_device`, and `shown_only`
    /// scans.
    finish_used_key: Option<FinishUsedKey>,
    /// Active background `"entelechy-finish"` worker threads still building
    /// `shown_while_building` Kernels.
    in_flight_finishes: Arc<AtomicUsize>,
    /// The headless window: size in pixels and scale factor.
    window: Option<([f32; 2], f32)>,
    /// The names asked to stay materialized ([`Session::pin`]), resolved
    /// against the running graph before each evaluation.
    pub(super) pins: Vec<entelechy_graph::NodeId>,
    /// Last graph [`Session::repin`] applied pins for; invalidated on pin
    /// changes, scene overrides, audio-offload transitions, or graph swaps.
    pub(super) repin_at: Option<Arc<Graph>>,
    /// Each clocked frame's nodes' runs, until the device tells the frame.
    node_clock: crate::clocked::NodeClock,
    /// The clipboard: the session's own, or the system's given.
    pub(super) board: crate::clipboard::Board,
    /// The Kernels an input `= progress` reads: the session's own, or
    /// another's given.
    watched: crate::preparing::Watched,
    /// The context the last frame was evaluated under, which outputs let
    /// go cold are made again under when read ([`Session::warm`]).
    pub(super) last_context: Context,
    /// Whether at least one evaluation or warp tick has succeeded since the
    /// scene opened or state was last reset.
    pub(super) has_evaluated: bool,
    /// The most recent successful evaluation report, for live diagnostics.
    pub(super) last_report: Option<Report>,
    /// Why the last evaluation failed, until one succeeds.
    pub(super) failing: Option<String>,
    /// Whether what only shows is shown from the processor while the
    /// device's compiler builds it ([`Session::show_while_building`]).
    shown_while_building: bool,
    /// The Kernels handed to threads of their own to be built there
    /// ([`Session::finish_used`]).
    handed: BTreeSet<KernelId>,
    /// Kernels queued to finish in turns where no thread can start (a page),
    /// and how many at the front have already been warmed ahead.
    finishing: VecDeque<Arc<entelechy_kernel::KernelVersion>>,
    /// `few`-only Kernels queued to finish on the ordered backend in turns
    /// without touching device pipelines or device progress.
    finishing_ordered: VecDeque<Arc<entelechy_kernel::KernelVersion>>,
    warmed: usize,
    /// Active audio-offload pair `(original_graph, main_graph)`: while
    /// `original_graph` matches the running scene's `Arc<Graph>`, frame
    /// evaluation runs `main_graph` and skips the audio-private cone owned by
    /// an external real-time sound worker.
    audio_offload: Option<(Arc<Graph>, Arc<Graph>)>,
    /// One-frame-behind async GPU->Host fetches for device-resident audio
    /// boundary Fields (such as GPU-computed neural `loss`), avoiding
    /// synchronous pipeline stalls while keeping the 120 Hz SoundWorker live.
    audio_boundary_fetches:
        BTreeMap<(entelechy_graph::NodeId, String), (Handle, entelechy_kernel::Fetch)>,
    /// Most recently landed Host copy of each device-resident audio boundary.
    audio_boundary_cache: BTreeMap<(entelechy_graph::NodeId, String), entelechy_kernel::FieldData>,
    /// Monotonic counter incremented by [`Session::reset_state`] so an
    /// offloaded real-time sound worker resets its own state in lockstep.
    pub(super) state_epoch: u64,
    /// Committed frame counter for multiverse timelines (incremented on every
    /// successful evaluation or causal state step, reset on `reset_state`).
    pub(super) eval_frames: u64,
    /// Weak handle to the last device-resident picture shared into `= stage`,
    /// avoiding redundant handle churn when the target world is resting.
    last_stage_dev: Option<std::sync::Weak<dyn std::any::Any + Send + Sync>>,
    /// Latest JSON reply text held in `= protocol` inputs, avoiding redundant
    /// allocations when unchanged.
    last_protocol_reply: Option<String>,
    /// Bounded in-memory named snapshots keyed by slot name (`snapshot { slot }` / `restore { slot }`).
    #[cfg(feature = "documents")]
    snapshot_slots: BTreeMap<String, crate::Snapshot>,
    /// Insertion/update order for FIFO eviction of [`Self::snapshot_slots`].
    #[cfg(feature = "documents")]
    snapshot_slot_order: VecDeque<String>,
    /// Content-addressed multiverse DAG retaining zero-copy universe snapshots.
    pub(super) multiverse: crate::multiverse::Multiverse,
}

/// Maximum number of in-memory named snapshot slots retained simultaneously per session.
#[cfg(feature = "documents")]
const MAX_SNAPSHOT_SLOTS: usize = 16;

impl Drop for Session {
    fn drop(&mut self) {
        self.clear_port_overrides();
        self.multiverse_clear();
    }
}

pub(crate) struct OverrideGraphCache {
    base: std::sync::Weak<Graph>,
    keys: Vec<(entelechy_graph::NodeId, String)>,
    graph: Arc<Graph>,
}

pub(super) enum Backing {
    #[cfg(feature = "documents")]
    Documents(Box<Docs>),
    Bundled(Box<bundled::BundledScene>),
}

/// One candidate document staged in memory after a refused `compose`.
#[cfg(feature = "documents")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftDocument {
    /// Canonical store path under the scene directory.
    pub path: PathBuf,
    /// Candidate document text retained for incremental retry.
    pub text: String,
    /// Version digest of the document in the store when staged, or empty if new.
    pub base_version: String,
}

/// In-memory candidate documents retained from the most recent refused
/// `compose`, enabling atomic retry by patching only the failing file(s).
#[cfg(feature = "documents")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposeDraft {
    /// Content-derived token identifying this staged draft.
    pub id: String,
    /// Staged candidate documents keyed by canonical store path.
    pub documents: BTreeMap<PathBuf, DraftDocument>,
}

#[cfg(feature = "documents")]
pub(super) struct Docs {
    pub(super) scene: scene::Scene,
    pub(super) kernels: kernels::Kernels,
    pub(super) inputs: inputs::Inputs,
    pub(super) reads: Arc<std::sync::Mutex<entelechy_documents::reads::Reads>>,
    pub(super) writes: writes::Writes,
    pub(super) nothing_saved: bool,
    pub(super) placed: BTreeMap<String, Option<entelechy_kernel::Routed>>,
    /// Last `(graph, runtime_revision, handed_len, shown_while_building,
    /// in_flight_building)` synced by `sync_placements`.
    pub(super) placed_at: Option<(Arc<Graph>, u64, usize, bool, bool)>,
    pub(super) idle: BTreeMap<PathBuf, Vec<KernelId>>,
    pub(super) unrun: BTreeMap<String, String>,
    pub(super) shaped: Option<(Arc<Graph>, u64)>,
    pub(super) history: entelechy_documents::history::History,
    pub(super) origin: crate::Origin,
    pub(super) claim: Claim,
    pub(super) later: Vec<Event>,
    pub(super) resized: bool,
    pub(super) bound: BTreeMap<String, PathBuf>,
    pub(super) chosen: Option<(PathBuf, Vec<crate::Allowance>)>,
    /// Last accepted text of each local scene document (other than the root)
    /// that loaded or published cleanly, so `snapshot` captures the running
    /// world even when an unread or refused edit waits on disk.
    pub(super) accepted: BTreeMap<PathBuf, String>,
    /// Mounted read-only organ metadata when running over a differential overlay.
    pub(super) organ: Option<crate::OrganInfo>,
    /// Candidate documents retained in memory after a refused `compose` until
    /// accepted, cleared, or replaced by another refusal.
    pub(super) compose_draft: Option<ComposeDraft>,
    /// Optional in-memory [`Kept`] working buffer layered over the session's
    /// underlying store so interactive Studio edits stay unsaved until explicit
    /// `save_working_buffer` (or discarded cleanly by `revert_working_buffer`).
    pub(super) working_buffer: Option<Arc<entelechy_documents::store::Kept>>,
}

/// A request's claim on the scene it wrote, from asked to landed.
#[cfg(feature = "documents")]
#[derive(Default)]
pub(crate) enum Claim {
    #[default]
    None,
    Asked,
    Waiting(crate::Origin, Vec<Event>),
    Landed(Vec<Event>),
}

impl Backing {
    #[cfg(feature = "documents")]
    pub(super) fn try_docs(&self) -> Option<&Docs> {
        match self {
            Self::Documents(docs) => Some(docs),
            Self::Bundled(_) => None,
        }
    }

    #[cfg(feature = "documents")]
    pub(super) fn try_docs_mut(&mut self) -> Option<&mut Docs> {
        match self {
            Self::Documents(docs) => Some(docs),
            Self::Bundled(_) => None,
        }
    }

    #[cfg(feature = "documents")]
    pub(super) fn docs(&self) -> &Docs {
        match self {
            Self::Documents(docs) => docs,
            Self::Bundled(_) => panic!("document operation called on a bundled session"),
        }
    }

    #[cfg(feature = "documents")]
    pub(super) fn docs_mut(&mut self) -> &mut Docs {
        match self {
            Self::Documents(docs) => docs,
            Self::Bundled(_) => panic!("document operation called on a bundled session"),
        }
    }

    pub(super) fn bundled_mut(&mut self) -> Option<&mut bundled::BundledScene> {
        match self {
            #[cfg(feature = "documents")]
            Self::Documents(_) => None,
            Self::Bundled(b) => Some(b),
        }
    }

    pub(super) fn graph(&self) -> Option<&Graph> {
        match self {
            #[cfg(feature = "documents")]
            Self::Documents(docs) => docs.scene.graph(),
            Self::Bundled(b) => b.graph.as_deref(),
        }
    }

    pub(super) fn shared_graph(&self) -> Option<&Arc<Graph>> {
        match self {
            #[cfg(feature = "documents")]
            Self::Documents(docs) => docs.scene.shared_graph(),
            Self::Bundled(b) => b.graph.as_ref(),
        }
    }

    pub(super) fn handles(&self) -> &BTreeMap<String, Handle> {
        match self {
            #[cfg(feature = "documents")]
            Self::Documents(docs) => docs.inputs.handles(),
            Self::Bundled(b) => &b.handles,
        }
    }

    pub(super) fn params(&self) -> &BTreeMap<String, Value> {
        match self {
            #[cfg(feature = "documents")]
            Self::Documents(docs) => docs.scene.params(),
            Self::Bundled(b) => &b.params,
        }
    }

    fn is_presented(&self, output: &str) -> bool {
        match self {
            #[cfg(feature = "documents")]
            Self::Documents(docs) => docs
                .scene
                .files()
                .presented
                .iter()
                .any(|p| p.output == output),
            Self::Bundled(b) => b.presented.iter().any(|(out, _)| out == output),
        }
    }

    fn presented_output(&self, device: &str) -> Option<&str> {
        match self {
            #[cfg(feature = "documents")]
            Self::Documents(docs) => docs
                .scene
                .files()
                .presented
                .iter()
                .find(|p| p.device == device)
                .map(|p| p.output.as_str()),
            Self::Bundled(b) => b
                .presented
                .iter()
                .find(|(_, dev)| dev == device)
                .map(|(out, _)| out.as_str()),
        }
    }
}

/// The error an evaluation returns when no scene has loaded.
pub(super) fn no_scene() -> EvaluateError {
    EvaluateError::Graph(entelechy_graph::GraphError::UnknownOutput(
        entelechy_graph::Source::External("<no scene>".into()),
    ))
}

impl crate::Warm {
    /// Opens `backend` (`cpu`, `gpu` or `jit`) once, for many sessions.
    pub fn open(backend: &str, limits: Limits) -> Result<Self, String> {
        let (main, ordered) = Session::backends(backend, entelechy_gpu::Wait::blocking())?;
        Ok(Self::over(main, ordered, limits))
    }

    /// Opens `backend` (`cpu`, `gpu`, `jit`, or `best`) once for a live window
    /// that may switch scenes across sessions while sharing one device display
    /// and compiled Kernel cache.
    pub fn open_for_window(
        backend: &str,
        limits: Limits,
        wait: entelechy_gpu::Wait,
    ) -> Result<(Self, Option<Display>, Vec<String>), String> {
        let mut passed_over = Vec::new();
        let one = [backend];
        let named: &[&str] = match backend {
            "best" => BEST,
            _ => &one,
        };
        for name in named {
            match Session::opened(name, wait) {
                Ok((main, ordered, display)) => {
                    return Ok((Self::over(main, ordered, limits), display, passed_over));
                }
                Err(why) if named.len() > 1 => passed_over.push(format!("{name}: {why}")),
                Err(why) => return Err(why),
            }
        }
        Err(format!("no backend opens: {}", passed_over.join("; ")))
    }
}

/// A main backend and the one for ordered work beside it.
pub(crate) type Backends = (Box<dyn Backend>, Option<Box<dyn Backend>>);
type Display = entelechy_gpu::present::Display;
/// Backends opened, and the main one's display when it has one.
type Opened = (Box<dyn Backend>, Option<Box<dyn Backend>>, Option<Display>);

/// How long a sync prepares Kernels where no thread can start, at least
/// one each.
pub(super) const TURN: std::time::Duration = std::time::Duration::from_millis(12);
/// How many Kernels at most warm their device pipelines concurrently ahead
/// of [`Session::finish_turn`] in a page, feeding the browser's multi-threaded
/// shader compiler pool while capping concurrent heavy shaders at
/// [`MAX_HEAVY_IN_FLIGHT`].
const WARM_AHEAD: usize = 8;
/// Maximum heavy shaders permitted in flight concurrently in a browser page.
/// With literal-selector specialization and WGSL multi-call outlining keeping
/// individual heavy shaders bounded, three concurrent heavy builds saturate
/// browser DXC/Metal compiler workers while staying clear of Dawn watchdogs.
const MAX_HEAVY_IN_FLIGHT: usize = 3;

/// Estimated shader compile weight for LPT (longest-processing-time-first)
/// ordering in page turn queues.
///
/// Large shaders (`total > 1_200`) have multi-call fanout capped by WGSL
/// outlining, so emitted IR size (`total`) tracks GPU driver compile time
/// monotonically. Compact shaders (`total <= 1_200`, such as procedural
/// noise/FBM kernels) often inline helpers directly in DXC, so their flattened
/// call-graph size (`total.max(flat)`) better predicts compile time.
fn shader_compile_weight(version: &entelechy_kernel::KernelVersion) -> u64 {
    version.module().map_or(0, |m| {
        let total = entelechy_ir::sizes(m).total() as u64;
        if total > 1_200 {
            total
        } else {
            total.max(entelechy_ir::flattened_instructions(m))
        }
    })
}

/// Whether `version` is genuinely heavy to compile on a GPU driver: measured
/// by actual emitted IR size (`sizes(m).total() > 1_200`), since WGSL
/// multi-call outlining bounds call-graph expansion for compact shaders.
fn is_heavy_shader(version: &entelechy_kernel::KernelVersion) -> bool {
    version
        .module()
        .is_some_and(|m| entelechy_ir::sizes(m).total() > 1_200)
}

/// Orders turn-based pipeline compilation for work-stealing LPT backfill:
///
/// 1. Both heavy and light shaders are sorted longest-first (`H_0 >= H_1 >= ...`,
///    `L_0 >= L_1 >= ...`).
/// 2. The opening wave of `k = min(heavy.len(), MAX_HEAVY_IN_FLIGHT)` heaviest
///    shaders is placed in ascending order `[H_{k-1}, ..., H_0]` at the front,
///    followed by the `WARM_AHEAD - k` heaviest light shaders so all `k` heavy
///    shaders (including the single heaviest `H_0`) and the slowest light
///    shaders launch immediately at `t = 0`, while [`Session::finish_turn`]
///    wakes up on the shortest of the wave (`H_{k-1}`) and immediately
///    backfills `H_k` onto the freed compiler thread instead of idling behind
///    `H_0`.
/// 3. Remaining heavy shaders sit at the backfill horizon (`WARM_AHEAD`) in
///    LPT order, followed by remaining light shaders.
fn interleave_heavy_and_light(
    versions: Vec<Arc<entelechy_kernel::KernelVersion>>,
) -> Vec<Arc<entelechy_kernel::KernelVersion>> {
    let mut heavy = Vec::new();
    let mut light = Vec::new();
    for version in versions {
        if is_heavy_shader(&version) {
            heavy.push(version);
        } else {
            light.push(version);
        }
    }
    heavy.sort_by_key(|a| std::cmp::Reverse(shader_compile_weight(a)));
    light.sort_by_key(|a| std::cmp::Reverse(shader_compile_weight(a)));
    if heavy.is_empty() {
        return light;
    }
    let mut out = Vec::with_capacity(heavy.len() + light.len());
    let mut heavy_iter = heavy.into_iter();
    let mut wave: Vec<_> = heavy_iter.by_ref().take(MAX_HEAVY_IN_FLIGHT).collect();
    wave.reverse();
    let wave_len = wave.len();
    out.extend(wave);
    let opening_lights = WARM_AHEAD.saturating_sub(wave_len);
    let mut light_iter = light.into_iter();
    out.extend(light_iter.by_ref().take(opening_lights));
    out.extend(heavy_iter);
    out.extend(light_iter);
    out
}

impl Session {
    pub(super) fn from_backing(runtime: Runtime, backing: Backing) -> Self {
        let base_work = runtime.host().work();
        Self {
            world: World::new(backing),
            copies_let_go: BTreeSet::new(),
            runtime,
            base_work,
            adjoint_cache: entelechy_graph::adjoint::AdjointCache::new(),
            used: BTreeMap::new(),
            used_ordered: BTreeMap::new(),
            finish_used_key: None,
            in_flight_finishes: Arc::new(AtomicUsize::new(0)),
            window: None,
            pins: Vec::new(),
            repin_at: None,
            node_clock: crate::clocked::NodeClock::default(),
            board: crate::clipboard::Board::default(),
            watched: crate::preparing::Watched::default(),
            last_context: Context::default(),
            has_evaluated: false,
            last_report: None,
            failing: None,
            shown_while_building: false,
            handed: BTreeSet::new(),
            finishing: VecDeque::new(),
            finishing_ordered: VecDeque::new(),
            warmed: 0,
            audio_offload: None,
            audio_boundary_fetches: BTreeMap::new(),
            audio_boundary_cache: BTreeMap::new(),
            state_epoch: 0,
            eval_frames: 0,
            last_stage_dev: None,
            last_protocol_reply: None,
            #[cfg(feature = "documents")]
            snapshot_slots: BTreeMap::new(),
            #[cfg(feature = "documents")]
            snapshot_slot_order: VecDeque::new(),
            multiverse: crate::multiverse::Multiverse::default(),
        }
    }

    /// The runtime, for inspection.
    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Synchronizes the shared Host's per-run work cap to the active `World`:
    /// sandboxed capsule worlds stay clamped to their policy ceiling while
    /// trusted worlds restore `self.base_work`.
    pub(crate) fn apply_active_world_work_limit(&mut self) {
        let effective = self
            .world
            .sandbox_work
            .map_or(self.base_work, |cap| self.base_work.min(cap));
        self.runtime.host_mut().set_work(effective);
    }

    /// Monotonic committed evaluation frame counter (reset on [`Session::reset_state`]).
    pub fn eval_frames(&self) -> u64 {
        self.eval_frames
    }

    /// Builds a runtime over a named backend ([`Session::build`]),
    /// blocking on the device.
    pub fn runtime_for(backend: &str, limits: Limits) -> Result<Runtime, String> {
        Self::build(backend, limits, entelechy_gpu::Wait::blocking()).map(|built| built.runtime)
    }

    /// Builds a runtime over `cpu`, `gpu`, `jit`, or `best` (the first
    /// available backend that opens). The device is waited for as `wait`
    /// says.
    pub fn build(
        backend: &str,
        limits: Limits,
        wait: entelechy_gpu::Wait,
    ) -> Result<crate::Built, String> {
        let mut passed_over = Vec::new();
        let one = [backend];
        let named: &[&str] = match backend {
            "best" => BEST,
            _ => &one,
        };
        for name in named {
            match Self::backend_runtime(name, limits.words, wait) {
                Ok((mut runtime, display)) => {
                    runtime.host_mut().set_work(limits.work);
                    runtime.set_small(limits.small);
                    return Ok(crate::Built {
                        runtime,
                        display,
                        passed_over,
                    });
                }
                Err(why) if named.len() > 1 => passed_over.push(format!("{name}: {why}")),
                Err(why) => return Err(why),
            }
        }
        Err(format!("no backend opens: {}", passed_over.join("; ")))
    }

    fn backend_runtime(
        backend: &str,
        budget_words: usize,
        wait: entelechy_gpu::Wait,
    ) -> Result<(Runtime, Option<Display>), String> {
        let (main, ordered, display) = Self::opened(backend, wait)?;
        Ok((Runtime::with_backends(budget_words, main, ordered), display))
    }

    /// The backends `backend` names, opened: the main one and the one for
    /// ordered work (the JIT beside a GPU).
    pub(crate) fn backends(backend: &str, wait: entelechy_gpu::Wait) -> Result<Backends, String> {
        Self::opened(backend, wait).map(|(main, ordered, _)| (main, ordered))
    }

    fn opened(backend: &str, wait: entelechy_gpu::Wait) -> Result<Opened, String> {
        match backend {
            #[cfg(any(feature = "cpu", target_os = "ios"))]
            "cpu" => Ok((Box::new(entelechy_cpu::CpuBackend), None, None)),
            #[cfg(not(any(feature = "cpu", target_os = "ios")))]
            "cpu" => Err(
                "the interpreter backend is not included in this runtime; use gpu, jit, or best"
                    .to_owned(),
            ),
            "gpu" => {
                let gpu = entelechy_gpu::GpuBackend::with_wait(wait)
                    .map_err(|error| error.to_string())?;
                let display = gpu.display();
                Ok((Box::new(gpu), Self::ordered_beside_gpu(), Some(display)))
            }
            "jit" => Ok((Self::jit()?, None, None)),
            "native" => Ok((Self::native()?, None, None)),
            "cranelift" => Ok((Self::cranelift()?, None, None)),
            "aot" => Ok((Self::aot()?, None, None)),
            other => Err(format!(
                "unknown backend `{other}`; use cpu, gpu, jit, native, cranelift, aot, or best"
            )),
        }
    }

    /// Ahead-of-time statically linked native code, falling back to `cpu` for
    /// any dynamic Kernel not present in the registered AOT tables.
    #[cfg(all(
        not(target_arch = "wasm32"),
        any(
            feature = "jit",
            feature = "native-jit",
            feature = "cranelift",
            feature = "cpu",
            feature = "aot",
            target_os = "ios"
        )
    ))]
    pub(super) fn aot() -> Result<Box<dyn Backend>, String> {
        if entelechy_jit::aot::registered_aot_count() == 0 {
            return Err("no AOT kernel table is registered in this process".into());
        }
        #[cfg(any(feature = "cpu", target_os = "ios"))]
        let fallback: Option<Box<dyn Backend>> = Some(Box::new(entelechy_cpu::CpuBackend));
        #[cfg(not(any(feature = "cpu", target_os = "ios")))]
        let fallback: Option<Box<dyn Backend>> = None;
        Ok(Box::new(entelechy_jit::aot::AotBackend::new(fallback)))
    }

    #[cfg(not(all(
        not(target_arch = "wasm32"),
        any(
            feature = "jit",
            feature = "native-jit",
            feature = "cranelift",
            feature = "cpu",
            feature = "aot",
            target_os = "ios"
        )
    )))]
    pub(super) fn aot() -> Result<Box<dyn Backend>, String> {
        Err("the AOT backend is unavailable in this build".into())
    }

    /// The JIT: first-party zero-Cranelift native machine-code JIT on supported
    /// desktop architectures (`aarch64` / `x86_64`), WebAssembly JIT on
    /// `wasm32`, or opt-in Cranelift on other targets.
    #[cfg(all(feature = "jit", not(target_os = "ios")))]
    pub(super) fn jit() -> Result<Box<dyn Backend>, String> {
        #[cfg(target_arch = "wasm32")]
        {
            entelechy_jit::JitBackend::new().map(|jit| Box::new(jit) as Box<dyn Backend>)
        }
        #[cfg(all(
            any(target_arch = "aarch64", target_arch = "x86_64"),
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        ))]
        {
            entelechy_jit::native::NativeJitBackend::new()
                .map(|native| Box::new(native) as Box<dyn Backend>)
        }
        #[cfg(not(any(
            target_arch = "wasm32",
            all(
                any(target_arch = "aarch64", target_arch = "x86_64"),
                any(target_os = "macos", target_os = "linux", target_os = "windows")
            )
        )))]
        {
            Self::cranelift()
        }
    }

    /// First-party zero-Cranelift native machine-code JIT (`--backend native`).
    #[cfg(all(
        not(target_arch = "wasm32"),
        not(target_os = "ios"),
        any(feature = "jit", feature = "native-jit")
    ))]
    pub(super) fn native() -> Result<Box<dyn Backend>, String> {
        entelechy_jit::native::NativeJitBackend::new()
            .map(|native| Box::new(native) as Box<dyn Backend>)
    }

    #[cfg(not(all(
        not(target_arch = "wasm32"),
        not(target_os = "ios"),
        any(feature = "jit", feature = "native-jit")
    )))]
    pub(super) fn native() -> Result<Box<dyn Backend>, String> {
        Err("the first-party native JIT backend is unavailable in this build".into())
    }

    /// Optional third-party Cranelift JIT backend (`--backend cranelift`).
    #[cfg(all(
        not(target_arch = "wasm32"),
        not(target_os = "ios"),
        feature = "cranelift"
    ))]
    pub(super) fn cranelift() -> Result<Box<dyn Backend>, String> {
        entelechy_jit::JitBackend::new().map(|jit| Box::new(jit) as Box<dyn Backend>)
    }

    #[cfg(not(all(
        not(target_arch = "wasm32"),
        not(target_os = "ios"),
        feature = "cranelift"
    )))]
    pub(super) fn cranelift() -> Result<Box<dyn Backend>, String> {
        Err(
            "the optional Cranelift JIT is not included in this build (enable `--features cranelift` or use `--backend jit`)"
                .into(),
        )
    }

    /// Unavailable on iOS (no executable pages) or in slim runners built without `jit`.
    #[cfg(not(all(feature = "jit", not(target_os = "ios"))))]
    pub(super) fn jit() -> Result<Box<dyn Backend>, String> {
        if cfg!(target_os = "ios") {
            Err("the JIT is unavailable on iOS: executable memory cannot be mapped".into())
        } else {
            Err(
                "the JIT backend is not included in this runtime; use gpu, aot, cpu, or best"
                    .into(),
            )
        }
    }

    /// The processor backend kept beside a GPU for small or ordered runs:
    /// prefers registered precompiled AOT native code (zero startup compile
    /// latency when bundled), else runtime JIT (first-party zero-Cranelift
    /// native JIT or optional Cranelift), else the CPU bytecode interpreter.
    fn ordered_beside_gpu() -> Option<Box<dyn Backend>> {
        if let Ok(aot) = Self::aot() {
            return Some(aot);
        }
        if let Ok(jit) = Self::jit() {
            return Some(jit);
        }
        if let Ok(native) = Self::native() {
            return Some(native);
        }
        #[cfg(any(feature = "cpu", target_os = "ios"))]
        {
            Some(Box::new(entelechy_cpu::CpuBackend))
        }
        #[cfg(not(any(feature = "cpu", target_os = "ios")))]
        None
    }

    /// The current graph, if the scene loaded.
    pub fn graph(&self) -> Option<&Graph> {
        self.world.backing.graph()
    }

    /// Current graph parameter overrides.
    pub fn params(&self) -> &BTreeMap<String, Value> {
        self.world.backing.params()
    }

    /// Names the run the next evaluations are, from its first frame.
    pub fn recall_as(&mut self, name: Option<String>) {
        self.world.evaluator.recall_as(name);
    }

    /// The bytes remembered runs hold.
    pub fn recalled_bytes(&self) -> usize {
        self.world.evaluator.recalled_bytes()
    }

    /// The system's clipboard for the scene's `= clipboard` inputs and `to
    /// clipboard` outputs, in the session's own one's stead.
    pub fn give_clipboard(&mut self, device: Box<dyn crate::Clipboard>) {
        self.board.give(device);
    }

    /// The Kernels `progress` watches, for the scene's `= progress`
    /// inputs, in the session's own stead: another scene's, preparing.
    pub fn watch(&mut self, progress: entelechy_kernel::Progress) {
        self.watched.give(progress);
    }

    /// Where each node with a published Kernel runs, and why when off the
    /// main backend.
    pub fn placements(&self) -> Vec<(String, entelechy_kernel::Placement)> {
        let Some(graph) = self.graph() else {
            return Vec::new();
        };
        graph
            .nodes
            .iter()
            .filter_map(|node| {
                let version = self.runtime.kernel(&node.kernel)?;
                Some((node.id.to_string(), self.runtime.placement(&version)))
            })
            .collect()
    }

    pub(super) fn finish_used(&mut self) {
        if self.runtime.prepares_in_turns() && self.runtime.prepare_queued() > 0 {
            return;
        }
        let Some(shared) = self.world.backing.shared_graph().cloned() else {
            self.finish_used_key = None;
            return;
        };
        let mut warm_context = self.last_context;
        if warm_context.window[0] <= 0.0 || warm_context.window[1] <= 0.0 {
            warm_context.window = [1280.0, 720.0];
            if warm_context.scale <= 0.0 {
                warm_context.scale = 1.0;
            }
        }
        let revision = self.runtime.revision();
        let routes_few = self.runtime.routes_few();
        let small_budget = self.runtime.small_budget();
        let prepares_in_turns = self.runtime.prepares_in_turns();
        let fusion = self.world.evaluator.fusion();
        let window_bits = [
            warm_context.window[0].to_bits(),
            warm_context.window[1].to_bits(),
        ];
        let scale_bits = warm_context.scale.to_bits();
        let in_flight_before = self.in_flight_finishes.load(Ordering::Acquire) > 0;
        let handles = self.world.backing.handles();
        let params = self.world.backing.params();
        if !in_flight_before
            && self.finish_used_key.as_ref().is_some_and(|cached| {
                !cached.in_flight
                    && Arc::ptr_eq(&cached.graph, &shared)
                    && cached.revision == revision
                    && cached.routes_few == routes_few
                    && cached.small_budget == small_budget
                    && cached.prepares_in_turns == prepares_in_turns
                    && cached.fusion == fusion
                    && cached.shown_while_building == self.shown_while_building
                    && cached.window == window_bits
                    && cached.scale == scale_bits
                    && cached.pins == self.pins
                    && cached.handles == *handles
                    && cached.params == *params
            })
        {
            return;
        }
        self.repin();
        let handles = self.world.backing.handles();
        let params = self.world.backing.params();
        let output_seeds = shared
            .outputs
            .iter()
            .filter_map(|(_, source)| match source {
                entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
                entelechy_graph::Source::External(_) => None,
            });
        let fallback_seeds = shared
            .fallbacks
            .iter()
            .filter(|(name, _)| !handles.contains_key(name))
            .filter_map(|(_, source)| match source {
                entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
                entelechy_graph::Source::External(_) => None,
            });
        let reached = shared.read_through(
            self.pins
                .iter()
                .cloned()
                .chain(output_seeds)
                .chain(fallback_seeds),
        );
        let off = self.world.evaluator.runs_off_device(
            &shared,
            &self.runtime,
            handles,
            params,
            &warm_context,
        );
        let planned = self.world.evaluator.plan_ahead(
            &shared,
            &mut self.runtime,
            handles,
            params,
            &warm_context,
        );
        let graph: &Graph = &shared;
        // Per reached executing Kernel: `(version, raw_kernel_ids, needs_main, needs_ordered)`.
        // - Pre-fusing ahead of finishing lets us warm only the executing fused
        //   Kernels and skip raw producers that fusion absorbs.
        // - `few`-only Kernels need only `ordered` (skipping device pipelines).
        // - `small`-budget Kernels keep their device pipeline if needed while
        //   also warming `ordered` in parallel ahead of Frame 1.
        let mut order_ids: Vec<entelechy_ir::KernelId> = Vec::new();
        let mut wanted: BTreeMap<
            entelechy_ir::KernelId,
            (
                Arc<entelechy_kernel::KernelVersion>,
                Vec<entelechy_ir::KernelId>,
                bool,
                bool,
            ),
        > = BTreeMap::new();
        if let Some(groups) = planned {
            for group in groups {
                let is_reached = reached.contains(&group.node)
                    || group.absorbed.iter().any(|id| reached.contains(id));
                if !is_reached {
                    continue;
                }
                let in_few = off.few.contains(&group.node)
                    && group.absorbed.iter().all(|id| off.few.contains(id));
                let in_small = off.small.contains(&group.node);
                let id = group.version.id().clone();
                let entry = wanted.entry(id.clone()).or_insert_with(|| {
                    order_ids.push(id);
                    (group.version, Vec::new(), false, false)
                });
                entry.1.push(group.kernel);
                entry.2 |= !in_few;
                entry.3 |= in_few || in_small;
            }
        } else {
            for node in &graph.nodes {
                if !reached.contains(&node.id) {
                    continue;
                }
                let Some(version) = self.runtime.kernel(&node.kernel) else {
                    continue;
                };
                let in_few = off.few.contains(&node.id);
                let in_small = off.small.contains(&node.id);
                let id = version.id().clone();
                let entry = wanted.entry(id.clone()).or_insert_with(|| {
                    order_ids.push(id);
                    (version, Vec::new(), false, false)
                });
                entry.1.push(node.kernel.clone());
                entry.2 |= !in_few;
                entry.3 |= in_few || in_small;
            }
        }
        let preparer = self.runtime.preparer();
        let mut now = BTreeMap::new();
        let mut now_ordered = BTreeMap::new();
        let mut first = Vec::new();
        let mut first_ordered = Vec::new();
        for id in &order_ids {
            let (version, _, needs_main, needs_ordered) = &wanted[id];
            let generation = version.generation();
            if *needs_main
                && now.insert(id.clone(), generation).is_none()
                && self.used.get(id) != Some(&generation)
            {
                first.push(Arc::clone(version));
            }
            if *needs_ordered
                && routes_few
                && now_ordered.insert(id.clone(), generation).is_none()
                && self.used_ordered.get(id) != Some(&generation)
            {
                first_ordered.push(Arc::clone(version));
            }
        }
        if prepares_in_turns {
            if !first.is_empty() {
                let first = interleave_heavy_and_light(first);
                preparer.expect(first.iter().map(|version| version.id()));
                self.finishing.extend(first);
                self.warm_finishing(&preparer);
            }
            if !first_ordered.is_empty() {
                self.finishing_ordered.extend(first_ordered);
            }
            self.used = now;
            self.used_ordered = now_ordered;
            self.finish_used_key = Some(FinishUsedKey {
                graph: shared,
                revision,
                routes_few,
                small_budget,
                prepares_in_turns,
                fusion,
                shown_while_building: self.shown_while_building,
                in_flight: in_flight_before,
                window: window_bits,
                scale: scale_bits,
                pins: self.pins.clone(),
                handles: self.world.backing.handles().clone(),
                params: self.world.backing.params().clone(),
            });
            return;
        }
        let mut shown = if self.shown_while_building {
            match &self.world.backing {
                #[cfg(feature = "documents")]
                Backing::Documents(docs) => shown_kernels(
                    graph,
                    docs.scene
                        .files()
                        .presented
                        .iter()
                        .map(|p| (p.output.as_str(), p.device.as_str())),
                ),
                Backing::Bundled(b) => shown_kernels(
                    graph,
                    b.presented
                        .iter()
                        .map(|(out, dev)| (out.as_str(), dev.as_str())),
                ),
            }
        } else {
            BTreeSet::new()
        };
        if !shown.is_empty() {
            for (id, (_, raw_ids, _, _)) in &wanted {
                if raw_ids.iter().any(|raw| shown.contains(raw)) {
                    shown.insert(id.clone());
                }
            }
        }
        let (later, now_first): (Vec<_>, Vec<_>) = first
            .into_iter()
            .partition(|version| shown.contains(version.id()));
        if !now_first.is_empty() {
            preparer.expect(now_first.iter().map(|version| version.id()));
        }
        if !now_first.is_empty() || !first_ordered.is_empty() {
            let mut work = Vec::with_capacity(now_first.len() + first_ordered.len());
            work.extend(now_first.into_iter().map(FinishWork::Main));
            work.extend(first_ordered.into_iter().map(FinishWork::Ordered));
            finish_each(&work, |item| match item {
                FinishWork::Main(version) => preparer.finish(version),
                FinishWork::Ordered(version) => preparer.finish_ordered(version),
            });
        }
        let handed_now: Vec<_> = later.iter().map(|version| version.id().clone()).collect();
        let mut spawned_now = false;
        if !later.is_empty() {
            preparer.expect(later.iter().map(|version| version.id()));
            let guard = InFlightGuard::new(Arc::clone(&self.in_flight_finishes));
            let started = std::thread::Builder::new()
                .name("entelechy-finish".into())
                .spawn(move || {
                    let _guard = guard;
                    finish_each(&later, |version| preparer.finish(version));
                });
            if started.is_ok() {
                self.handed.extend(handed_now);
                spawned_now = true;
            }
        }
        self.runtime
            .set_shown_while_building(shown.intersection(&self.handed).cloned().collect());
        self.used = now;
        self.used_ordered = now_ordered;
        self.finish_used_key = Some(FinishUsedKey {
            graph: shared,
            revision,
            routes_few,
            small_budget,
            prepares_in_turns,
            fusion,
            shown_while_building: self.shown_while_building,
            in_flight: in_flight_before || spawned_now,
            window: window_bits,
            scale: scale_bits,
            pins: self.pins.clone(),
            handles: self.world.backing.handles().clone(),
            params: self.world.backing.params().clone(),
        });
    }

    fn warm_finishing(&mut self, preparer: &entelechy_kernel::Preparer) {
        let mut heavy_in_flight = self
            .finishing
            .iter()
            .take(self.warmed)
            .filter(|version| is_heavy_shader(version))
            .count();
        let target = self.finishing.len().min(WARM_AHEAD);
        while self.warmed < target {
            let next = &self.finishing[self.warmed];
            let next_heavy = is_heavy_shader(next);
            if next_heavy && heavy_in_flight >= MAX_HEAVY_IN_FLIGHT {
                break;
            }
            preparer.warm(next);
            if next_heavy {
                heavy_in_flight += 1;
            }
            self.warmed += 1;
        }
    }

    pub(super) fn finish_turn(&mut self) {
        if self.finishing.is_empty() && self.finishing_ordered.is_empty() {
            self.warmed = 0;
            return;
        }
        let preparer = self.runtime.preparer();
        self.warm_finishing(&preparer);
        let began = entelechy_kernel::clock::now();
        let mut did_work = false;
        while let Some(version) = self.finishing.pop_front() {
            did_work = true;
            self.warmed = self.warmed.saturating_sub(1);
            preparer.finish(&version);
            self.warm_finishing(&preparer);
            if self.finishing.is_empty() || entelechy_kernel::clock::since(began) >= TURN {
                break;
            }
        }
        if self.finishing.is_empty() {
            self.warmed = 0;
            while !did_work || entelechy_kernel::clock::since(began) < TURN {
                let Some(version) = self.finishing_ordered.pop_front() else {
                    break;
                };
                preparer.finish_ordered(&version);
                did_work = true;
            }
        }
    }

    pub(super) fn finish_all_turns(&mut self) {
        if self.finishing.is_empty() && self.finishing_ordered.is_empty() {
            self.warmed = 0;
            return;
        }
        let preparer = self.runtime.preparer();
        self.warm_finishing(&preparer);
        while let Some(version) = self.finishing.pop_front() {
            self.warmed = self.warmed.saturating_sub(1);
            preparer.finish(&version);
            self.warm_finishing(&preparer);
        }
        self.warmed = 0;
        while let Some(version) = self.finishing_ordered.pop_front() {
            preparer.finish_ordered(&version);
        }
    }

    /// Whether this session was opened from a compiled [`crate::bundle::Bundle`]
    /// rather than source documents.
    pub fn is_bundled(&self) -> bool {
        matches!(self.world.backing, Backing::Bundled(_))
    }

    /// Whether the active root `.esn` scene document can be edited in place
    /// (document-backed, non-bundled, and not a read-only verified `.entc` capsule).
    pub fn scene_is_writable(&self) -> bool {
        #[cfg(feature = "documents")]
        {
            self.world.backing.try_docs().is_some() && self.world.capsule_trust.is_none()
        }
        #[cfg(not(feature = "documents"))]
        {
            false
        }
    }

    /// Whether the loaded scene requires a real compute GPU (`wgpu`) to run
    /// interactively without locking up a single-threaded browser main thread:
    /// true for 3D worlds using `Volume` fields, `Group` workgroups, hardware
    /// ray tracing (`native.trace`), heavy parallel shaders over large domains,
    /// or large multi-pass hardware rasterization.
    pub fn needs_compute_gpu(&self) -> bool {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(_) => {}
            Backing::Bundled(b) if b.graph.is_none() || self.pins.is_empty() => {
                return b.needs_compute_gpu;
            }
            Backing::Bundled(_) => {}
        }
        let Some(graph) = self.graph() else {
            return false;
        };
        let handles = self.world.backing.handles();
        let overrides = self.world.backing.params();
        graph_needs_compute_gpu(
            graph,
            &self.pins,
            handles,
            self.runtime.host(),
            overrides,
            |id| self.runtime.kernel(id).map(GateKernel::Version),
        )
    }

    /// Shows what only shows from the processor while the device's
    /// compiler builds it.
    pub fn show_while_building(&mut self, on: bool) {
        self.shown_while_building = on;
    }

    /// Prepares replacements of Kernels and fused groups on a worker
    /// thread.
    pub fn set_background(&mut self, enabled: bool) {
        self.runtime.set_background(enabled);
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.inputs.set_background(enabled);
        }
    }

    /// Whether replacements prepare on a worker thread.
    pub fn background(&self) -> bool {
        self.runtime.background()
    }

    /// Prepares Kernels a few each sync instead of on workers, as where no
    /// thread can start (a page).
    pub fn prepare_in_turns(&mut self) {
        self.runtime.prepare_in_turns();
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.inputs.set_background(true);
        }
    }

    /// One wait for a preparation to finish.
    pub fn wait_a_turn(&mut self) {
        if self.runtime.prepares_in_turns() {
            self.runtime.prepare_turn(usize::MAX);
            self.finish_all_turns();
        } else {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// What preparing the scene's Kernels is doing, readable from any
    /// thread while a sync prepares them ([`entelechy_kernel::Progress`]).
    pub fn progress(&self) -> entelechy_kernel::Progress {
        self.runtime.progress()
    }

    /// The Kernels still waiting their turn to prepare or finish where no
    /// thread can start, and one more while what they prepare for has yet
    /// to land; zero elsewhere.
    pub fn preparing_left(&self) -> usize {
        let waiting = match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => docs.scene.waiting() || docs.kernels.preparing(),
            Backing::Bundled(b) => b.pending.is_some(),
        };
        let landing = self.runtime.prepares_in_turns() && waiting;
        self.runtime.prepare_queued()
            + self.finishing.len()
            + self.finishing_ordered.len()
            + usize::from(landing)
    }

    /// Whether the scene last read waits for its Kernels before it
    /// replaces the running one.
    pub fn scene_waiting(&self) -> bool {
        !self.finishing.is_empty()
            || !self.finishing_ordered.is_empty()
            || match &self.world.backing {
                #[cfg(feature = "documents")]
                Backing::Documents(docs) => docs.scene.waiting() || docs.kernels.preparing(),
                Backing::Bundled(b) => b.pending.is_some(),
            }
    }

    /// The Field a scene input holds now.
    pub fn external(&self, name: &str) -> Option<Handle> {
        self.world.backing.handles().get(name).copied()
    }

    /// The node and port that produce what `node.port` names.
    pub fn producer(
        &self,
        node: &entelechy_graph::NodeId,
        port: &str,
    ) -> (entelechy_graph::NodeId, String) {
        self.graph()
            .and_then(|graph| graph.producer(node, port))
            .unwrap_or_else(|| (node.clone(), port.to_owned()))
    }

    /// Makes `node.port` readable when it was let go cold, skipped by an
    /// offloaded audio cone, or deferred by a headless [`Session::step_state`]:
    /// runs a pure non-committing trial under the last frame's context without
    /// disturbing committed state or the real-time sound worker.
    pub fn warm(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
    ) -> Result<(), EvaluateError> {
        let (producer, port_name) = self.producer(node, port);
        let producer = self
            .world
            .evaluator
            .resolve_port_alias(&producer, &port_name)
            .map(|(n, _)| n)
            .unwrap_or(producer);
        if self.has_evaluated && self.world.evaluator.outputs_deferred() {
            self.repin();
            let graph = self
                .world
                .backing
                .shared_graph()
                .cloned()
                .ok_or_else(no_scene)?;
            let mut context = self.last_context;
            let is_sound_target = self.is_offloaded_node(&producer)
                || self
                    .sound_output_name()
                    .and_then(|name| self.output_source(Some(name)))
                    .is_some_and(|(sound_node, sound_port)| {
                        let (sound_prod, _) = self.producer(&sound_node, &sound_port);
                        sound_prod == producer
                    });
            if context.rate <= 0.0 && is_sound_target {
                context.rate = 48_000.0;
            }
            return self.world.evaluator.materialize_deferred_for_reading(
                &graph,
                &mut self.runtime,
                self.world.backing.handles(),
                &context,
                self.world.backing.params(),
                &producer,
            );
        }
        if self.world.evaluator.is_cold(&producer) {
            let graph = self.world.backing.graph().ok_or_else(no_scene)?;
            let context = self.last_context;
            return self.world.evaluator.warm_for_reading(
                graph,
                &mut self.runtime,
                self.world.backing.handles(),
                &context,
                self.world.backing.params(),
                &producer,
            );
        }
        if self.has_evaluated && self.is_offloaded_node(&producer) {
            let refresh = self.offloaded_nodes();
            let graph = self.world.backing.graph().ok_or_else(no_scene)?;
            let mut context = self.last_context;
            if context.rate <= 0.0 {
                context.rate = 48_000.0;
            }
            return self.world.evaluator.materialize_for_reading(
                graph,
                &mut self.runtime,
                self.world.backing.handles(),
                &context,
                self.world.backing.params(),
                &producer,
                &refresh,
            );
        }
        Ok(())
    }

    /// The nodes whose outputs were let go cold
    /// ([`entelechy_graph::Evaluator::is_cold`]).
    pub fn cold_nodes(&self) -> Vec<entelechy_graph::NodeId> {
        self.world.evaluator.cold_nodes()
    }

    /// The scene's inputs, by name, and the Fields they are now.
    pub(crate) fn input_handles(&self) -> &BTreeMap<String, Handle> {
        self.world.backing.handles()
    }

    /// The Fields fields nodes hold of the files in, by node and path.
    pub(crate) fn chunk_handles(&self) -> Vec<(String, Handle)> {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => docs.inputs.chunk_handles().collect(),
            Backing::Bundled(_) => Vec::new(),
        }
    }

    /// Every Field the evaluator holds ([`entelechy_graph::Evaluator::holdings`]).
    pub(crate) fn holdings(&self) -> Vec<entelechy_graph::Holding> {
        self.world.evaluator.holdings()
    }

    /// The Field last evaluated for what `node.port` names, if any.
    pub fn cached(&self, node: &entelechy_graph::NodeId, port: &str) -> Option<Handle> {
        let (node, port) = self.producer(node, port);
        self.world.evaluator.cached(&node, &port)
    }

    /// The node `node` runs fused into, if any
    /// ([`entelechy_graph::Evaluator::fused_into`]).
    pub fn fused_into(&self, node: &entelechy_graph::NodeId) -> Option<entelechy_graph::NodeId> {
        let (node, _) = self.producer(node, "result");
        self.world.evaluator.fused_into(&node).cloned()
    }

    /// The state ports (`node.port`) whose initial source is a node running
    /// `kernel`.
    pub fn started_by(&self, kernel: &KernelId) -> Vec<String> {
        let Some(graph) = self.graph() else {
            return Vec::new();
        };
        let runs = |node: &entelechy_graph::NodeId| {
            graph
                .nodes
                .iter()
                .any(|n| &n.id == node && &n.kernel == kernel)
        };
        let mut out = Vec::new();
        for node in &graph.nodes {
            for (port, binding) in &node.inputs {
                if let entelechy_graph::Binding::Previous {
                    initial: entelechy_graph::Source::Node { node: from, .. },
                    ..
                } = binding
                    && runs(from)
                {
                    out.push(format!("{}.{port}", node.id));
                }
            }
        }
        out
    }

    /// Waits for every `async` node's run and takes it in; see
    /// [`entelechy_graph::Evaluator::settle`].
    pub fn settle(&mut self) -> Result<Vec<entelechy_graph::NodeId>, EvaluateError> {
        self.world.evaluator.settle(&mut self.runtime)
    }

    /// Whether any `async` node's run is still going.
    pub fn has_running(&self) -> bool {
        self.world.evaluator.has_running()
    }

    /// Whether the session has no background work in flight: no `async`
    /// node running, no fused Kernel preparing, and no scene waiting to
    /// prepare or land.
    pub fn is_quiescent(&self) -> bool {
        !self.world.evaluator.has_running()
            && !self.world.evaluator.has_pending_fusions()
            && self.preparing_left() == 0
            && !self.scene_waiting()
    }

    /// Whether any node reached by a frame (`demand` `None`) or by a state
    /// step (`demand` `Some`) reads the clock (`time.read`) or a timed
    /// image sequence.
    pub fn reads_clock_for(&self, demand: Option<&BTreeSet<entelechy_graph::NodeId>>) -> bool {
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &self.world.backing
            && !docs.scene.files().sequences.is_empty()
        {
            return true;
        }
        let Some(graph) = self.graph() else {
            return false;
        };
        let handles = self.world.backing.handles();
        let fallbacks = graph
            .fallbacks
            .iter()
            .filter(|(name, _)| !handles.contains_key(name))
            .filter_map(|(_, source)| match source {
                entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
                entelechy_graph::Source::External(_) => None,
            });
        let reached = match demand {
            None => graph.read_through(self.pins.iter().cloned().chain(fallbacks)),
            Some(extra) => {
                graph.read_state_awake(extra.iter().cloned().chain(fallbacks), &BTreeSet::new())
            }
        };
        let at = graph.index();
        reached.iter().any(|id| {
            at.get(id)
                .and_then(|idx| self.runtime.kernel(&graph.nodes[*idx].kernel))
                .is_some_and(|version| {
                    version
                        .manifest()
                        .requires
                        .contains(entelechy_abi::Capability::TimeRead)
                })
        })
    }

    pub(super) fn one_frame_in_flight(&self) {
        if self.runtime.has_device() {
            self.runtime.settle_device();
        }
    }

    /// Whether later evaluations overlap the device's work on the frame
    /// before; see [`entelechy_graph::Evaluator::set_overlap`].
    pub fn set_overlap(&mut self, on: bool) -> Result<(), EvaluateError> {
        let set = self.world.evaluator.set_overlap(on, &mut self.runtime);
        self.tally();
        set
    }

    /// Whether evaluations overlap ([`Session::set_overlap`]).
    pub fn overlaps(&self) -> bool {
        self.world.evaluator.overlaps()
    }

    /// Whether frames are clocked on the device as they run; see
    /// [`entelechy_kernel::Runtime::set_clocked`].
    pub fn set_clocked(&mut self, on: bool) {
        self.runtime.set_clocked(on);
        if !on {
            self.node_clock.clear();
        }
    }

    /// Whether asynchronous device frame clocking is active.
    pub fn is_clocked(&self) -> bool {
        self.runtime.is_clocked()
    }

    /// Clock source backing asynchronous device timings (`"gpu_timestamp"` or
    /// `"queue_wait"`), or `None` when unclocked / CPU.
    pub fn device_clock_source(&self) -> Option<&'static str> {
        self.runtime.device_clock_source()
    }

    /// The device's busy time for the latest clocked frame this session ran.
    pub fn frame_device_time(&self) -> Option<std::time::Duration> {
        if !self.is_clocked() {
            return None;
        }
        if !self.node_clock.is_empty() {
            return self.device_times().map(|times| times.busy);
        }
        self.runtime.frame_device_time()
    }

    /// The latest clocked frame the device has done for this session, node by
    /// node. On a warm device shared by multiple sessions (e.g. world + Shell),
    /// matches only frames ended by this session.
    pub fn device_times(&self) -> Option<crate::DeviceTimes> {
        if !self.is_clocked() {
            return None;
        }
        let frames = self.runtime.clocked_frames();
        self.node_clock.latest_times(&frames)
    }

    /// How long callers have been blocked on the device's work in all.
    pub fn device_waited(&self) -> std::time::Duration {
        self.runtime.device_waited()
    }

    /// Confirms the frame in flight, if any; see
    /// [`entelechy_graph::Evaluator::confirm`].
    pub fn confirm(&mut self) -> Result<(), EvaluateError> {
        let confirmed = self.world.evaluator.confirm(&mut self.runtime);
        self.tally();
        #[cfg(feature = "documents")]
        self.write_confirmed();
        self.write_bundled_confirmed();
        confirmed
    }

    fn tally(&mut self) {
        let taken = self.world.evaluator.take_taken_back();
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.history.taken_back(taken);
        }
        #[cfg(not(feature = "documents"))]
        let _ = taken;
    }

    pub(super) fn before_tick(&mut self, time: f64, force_wait: bool) {
        #[cfg(not(feature = "documents"))]
        let _ = time;
        #[cfg(feature = "documents")]
        self.place_by_rows();
        if force_wait || !self.world.evaluator.overlaps() {
            self.one_frame_in_flight();
        }
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing
            && !docs.scene.files().sequences.is_empty()
        {
            let store = Arc::clone(docs.scene.store());
            docs.inputs
                .select_frames(store.as_ref(), self.runtime.host_mut(), time);
        }
        self.hold_progress();
        self.repin();
        self.await_written();
    }

    pub(super) fn after_tick_committed(&mut self) {
        self.failing = None;
        self.has_evaluated = true;
        self.eval_frames = self.eval_frames.wrapping_add(1);
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.history.ran();
        }
        self.feed_fonts();
        #[cfg(feature = "documents")]
        {
            self.feed_file_nodes();
            self.feed_field_nodes();
        }
        self.let_go_of_input_copies();
    }

    /// Evaluates the current graph under `context`.
    pub fn evaluate(&mut self, context: &Context) -> Result<Report, EvaluateError> {
        self.before_tick(context.time, false);
        self.last_context = *context;
        let current = self
            .world
            .backing
            .shared_graph()
            .cloned()
            .ok_or_else(no_scene)?;
        let graph = match &self.audio_offload {
            Some((for_graph, main_graph)) if Arc::ptr_eq(for_graph, &current) => {
                Arc::clone(main_graph)
            }
            _ => current,
        };
        let (graph, merged_externals) = self.apply_port_overrides(graph);
        let handles = merged_externals
            .as_ref()
            .unwrap_or_else(|| self.world.backing.handles());
        let evaluated = self.world.evaluator.evaluate(
            &graph,
            &mut self.runtime,
            handles,
            context,
            self.world.backing.params(),
        );
        let report = match evaluated {
            Ok(report) => report,
            Err(error) => {
                self.tally();
                let error = self.with_refusal(error);
                self.failing = Some(self.told(&error));
                return Err(error);
            }
        };
        self.after_tick_committed();
        if let Some(frame) = self.runtime.end_frame() {
            self.node_clock.ended(frame, report.clocked.clone());
        }
        self.written_after(&report);
        #[cfg(feature = "documents")]
        self.follow_rows();
        self.last_report = Some(report.clone());
        Ok(report)
    }

    pub(super) fn written_after(&mut self, report: &Report) {
        match &mut self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => {
                if !docs.scene.files().writes.is_empty() {
                    docs.writes
                        .ask(&docs.scene.files().writes, &report.outputs, &self.runtime);
                    self.write_confirmed();
                }
                if let Backing::Documents(docs) = &self.world.backing {
                    self.board.after(
                        docs.scene
                            .files()
                            .presented
                            .iter()
                            .filter(|p| p.device == crate::devices::CLIPBOARD)
                            .map(|p| p.output.as_str()),
                        report,
                        &mut self.runtime,
                    );
                }
            }
            Backing::Bundled(b) => {
                self.board.after(
                    b.presented
                        .iter()
                        .filter(|(_, dev)| dev == crate::devices::CLIPBOARD)
                        .map(|(out, _)| out.as_str()),
                    report,
                    &mut self.runtime,
                );
                if !b.saves.is_empty() {
                    self.ask_bundled_saves(&report.outputs);
                    self.write_bundled_confirmed();
                }
            }
        }
    }

    /// A failed evaluation as it is said: a node that ran others fused
    /// into it names them, as the fault may be any of theirs.
    pub fn told(&self, error: &EvaluateError) -> String {
        let said = error.to_string();
        let EvaluateError::Execution { node, .. } = error else {
            return said;
        };
        let parts = self.world.evaluator.fused_parts(node);
        if parts.is_empty() {
            return said;
        }
        let parts: Vec<String> = parts.iter().map(|part| format!("`{part}`")).collect();
        format!(
            "{said} (it ran {} fused into it: the fault may be any of theirs)",
            parts.join(", ")
        )
    }

    pub(super) fn with_refusal(&self, error: EvaluateError) -> EvaluateError {
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &self.world.backing
            && let EvaluateError::UnknownKernel {
                node,
                kernel,
                near,
                refused: None,
            } = error
        {
            let refused = docs.kernels.refused(&kernel).map(str::to_owned);
            return EvaluateError::UnknownKernel {
                node,
                kernel,
                near,
                refused,
            };
        }
        error
    }

    pub(super) fn hold_progress(&mut self) {
        match &mut self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => {
                if !docs
                    .scene
                    .files()
                    .feeds
                    .iter()
                    .any(|feed| feed.device == crate::devices::PROGRESS)
                {
                    return;
                }
                let own = self.runtime.progress();
                let progresses = docs.scene.files().fed_by(crate::devices::PROGRESS);
                let already = progresses.iter().all(|name| docs.inputs.holds(name));
                let inputs = &mut docs.inputs;
                let said = self.watched.sync(
                    &progresses,
                    already,
                    &own,
                    self.runtime.host_mut(),
                    |host, name, h| inputs.hold(host, name, h),
                );
                docs.later
                    .extend(said.into_iter().map(|why| Event::Rejected {
                        path: PathBuf::from(crate::devices::PROGRESS),
                        error: crate::Diagnostic::new(why),
                    }));
            }
            Backing::Bundled(b) => {
                if !b
                    .feeds
                    .iter()
                    .any(|(_, dev)| dev == crate::devices::PROGRESS)
                {
                    return;
                }
                let own = self.runtime.progress();
                let progresses: Vec<String> = b
                    .feeds
                    .iter()
                    .filter(|(_, dev)| dev == crate::devices::PROGRESS)
                    .map(|(inp, _)| inp.clone())
                    .collect();
                let already = progresses.iter().all(|name| b.handles.contains_key(name));
                let handles = &mut b.handles;
                let said = self.watched.sync(
                    &progresses,
                    already,
                    &own,
                    self.runtime.host_mut(),
                    |host, name, h| bundled::hold_in(handles, host, name, h),
                );
                b.said
                    .extend(said.into_iter().map(|why| format!("progress: {why}")));
            }
        }
    }

    /// Returns empty UI metadata in stripped builds without `documents`.
    #[cfg(not(feature = "documents"))]
    pub fn kernel_ui_meta(&self, _id: &entelechy_kernel::KernelId) -> crate::KernelUiMeta {
        crate::KernelUiMeta::default()
    }

    /// Forgets committed state; `<~` bindings restart from their initial
    /// sources on the next evaluation.
    pub fn reset_state(&mut self) {
        self.clear_port_overrides();
        self.world.evaluator.reset_state(&mut self.runtime);
        self.has_evaluated = false;
        self.eval_frames = 0;
        self.last_report = None;
        self.audio_boundary_fetches.clear();
        self.audio_boundary_cache.clear();
        self.state_epoch = self.state_epoch.wrapping_add(1);
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.history
                .changed(crate::Change::Reset, docs.origin.clone());
        }
    }

    pub(crate) fn clear_finish_used_key(&mut self) {
        self.finish_used_key = None;
    }

    /// Compact summary of the active multiverse HEAD, if initialized.
    pub fn multiverse_head(
        &self,
    ) -> Option<(
        Option<&str>,
        crate::UniverseId,
        entelechy_ir::IrHash,
        usize,
        usize,
    )> {
        self.multiverse.head_info()
    }

    /// Ordered names of every live branch in the multiverse (empty when not initialized).
    pub fn multiverse_branches(&self) -> Vec<String> {
        self.multiverse.branch_names()
    }

    /// Whether `branch` currently sits parked in low-VRAM dormant state.
    pub fn multiverse_branch_is_dormant(&self, branch: &str) -> bool {
        self.multiverse.is_branch_dormant(branch)
    }

    /// Monotonic counter incremented each time [`Session::reset_state`] runs.
    pub fn state_epoch(&self) -> u64 {
        self.state_epoch
    }

    /// The most recent successful evaluation report, if any.
    pub fn last_report(&self) -> Option<&Report> {
        self.last_report.as_ref()
    }

    /// Why the last evaluation failed, until a subsequent evaluation succeeds.
    pub fn failing(&self) -> Option<&str> {
        self.failing.as_deref()
    }

    /// Sets the window a headless session reports when an evaluation names
    /// none: size in pixels and scale factor.
    pub fn set_window(&mut self, window: Option<([f32; 2], f32)>) {
        self.window = window;
    }

    /// The window a headless session reports, if one was set.
    pub fn window(&self) -> Option<([f32; 2], f32)> {
        self.window
    }

    /// The context the last frame was evaluated under.
    pub fn last_context(&self) -> Context {
        self.last_context
    }

    /// Makes the backend wait for its device after every node, so a
    /// profile measures the work, not the submission.
    pub fn set_measured(&mut self, on: bool) {
        self.runtime.backend().set_measured(on);
    }

    /// The fixed cost of measuring one node.
    pub fn measurement_floor(&self) -> std::time::Duration {
        self.runtime().measurement_floor()
    }

    /// Whether a profile's numbers come from the device's own clock.
    pub fn measures_the_device(&self) -> bool {
        self.runtime().backend().measures_the_device()
    }

    /// Enables or disables fusion of pointwise chains.
    pub fn set_fusion(&mut self, enabled: bool) {
        self.world.evaluator.set_fusion(enabled);
    }

    /// Whether fusion is enabled.
    pub fn fusion(&self) -> bool {
        self.world.evaluator.fusion()
    }

    /// Keeps what `node` names materialized so it can be read.
    pub fn pin(&mut self, node: entelechy_graph::NodeId) {
        if !self.pins.contains(&node) {
            self.pins.push(node);
            self.repin_at = None;
        }
        self.repin();
    }

    /// What would execute right now, in order, with fusion applied.
    pub fn plan(&mut self) -> Result<Vec<entelechy_graph::PlanEntry>, EvaluateError> {
        if self.is_audio_offloaded() {
            self.repin_at = None;
        }
        self.repin();
        let graph = self
            .world
            .backing
            .shared_graph()
            .cloned()
            .ok_or_else(no_scene)?;
        let mut context = self.last_context;
        if context.window == [0.0, 0.0]
            && let Some((size, scale)) = self.window
        {
            context.window = size;
            context.scale = scale;
        }
        self.world.evaluator.plan_summary(
            &graph,
            &mut self.runtime,
            self.world.backing.handles(),
            self.world.backing.params(),
            &context,
        )
    }

    /// Lets fusion have what `node` names back.
    pub fn unpin(&mut self, node: &entelechy_graph::NodeId) {
        self.pins.retain(|pinned| pinned != node);
        for inner in self.pinned_by(node) {
            self.world.evaluator.unpin(&inner);
        }
        self.repin_at = None;
    }

    pub(super) fn pinned_by(&self, name: &entelechy_graph::NodeId) -> Vec<entelechy_graph::NodeId> {
        let graph = self.graph();
        let last = graph
            .and_then(|graph| {
                graph
                    .repeated
                    .iter()
                    .find(|(repeated, _)| *repeated == name.0)
            })
            .map_or_else(|| name.clone(), |(_, last)| last.clone());
        let name = &last;
        let placed = graph.and_then(|graph| graph.placed.iter().find(|(id, _)| *id == name.0));
        match placed {
            Some((_, outputs)) => outputs
                .iter()
                .filter_map(|(_, source)| match source {
                    entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
                    entelechy_graph::Source::External(_) => None,
                })
                .collect(),
            None => vec![name.clone()],
        }
    }

    pub(super) fn repin(&mut self) {
        let key = (!self.scene_waiting())
            .then(|| self.world.backing.shared_graph().cloned())
            .flatten();
        if let (Some(current), Some(cached)) = (&key, &self.repin_at)
            && Arc::ptr_eq(current, cached)
        {
            return;
        }
        for name in self.pins.clone() {
            for node in self.pinned_by(&name) {
                self.world.evaluator.pin(node);
            }
        }
        for node in self.fed_sources() {
            self.world.evaluator.pin(node);
        }
        for node in self.written_sources() {
            self.world.evaluator.pin(node);
        }
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &self.world.backing {
            let rows = docs.scene.times_rows();
            for (row, _) in rows {
                let source = entelechy_graph::NodeId(row.source.0.as_str().into());
                for node in self.pinned_by(&source) {
                    self.world.evaluator.pin(node);
                }
            }
        }
        let mut host_out_names = BTreeSet::new();
        for device in [
            crate::devices::PROTOCOL,
            crate::devices::STAGE,
            crate::devices::CLIPBOARD,
            crate::devices::SOUND,
            crate::devices::POINTER_TIP,
        ] {
            if let Some(out_name) = self.world.backing.presented_output(device) {
                host_out_names.insert(out_name.to_owned());
            }
        }
        self.world.evaluator.set_host_outputs(host_out_names);
        self.repin_at = key;
    }

    pub(super) fn await_written(&mut self) {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => {
                let writes = &docs.scene.files().writes;
                self.world
                    .evaluator
                    .await_outputs(writes.iter().map(|write| write.output.as_str()));
            }
            Backing::Bundled(b) => {
                self.world
                    .evaluator
                    .await_outputs(b.saves.iter().map(|save| save.output.as_str()));
            }
        }
    }

    pub(super) fn written_sources(&self) -> Vec<entelechy_graph::NodeId> {
        let Some(graph) = self.graph() else {
            return Vec::new();
        };
        let resolve =
            |output_name: &str| match graph.outputs.iter().find(|(name, _)| name == output_name)? {
                (_, entelechy_graph::Source::Node { node, port }) => {
                    Some(self.producer(node, port).0)
                }
                (_, entelechy_graph::Source::External(_)) => None,
            };
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => docs
                .scene
                .files()
                .writes
                .iter()
                .filter_map(|write| resolve(&write.output))
                .collect(),
            Backing::Bundled(b) => b
                .saves
                .iter()
                .filter_map(|save| resolve(&save.output))
                .collect(),
        }
    }

    pub(super) fn fed_sources(&self) -> Vec<entelechy_graph::NodeId> {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => {
                let files = docs.scene.files();
                files
                    .fonts
                    .iter()
                    .map(|font| &font.codes)
                    .chain(files.file_nodes.iter().map(|node| &node.paths))
                    .chain(files.field_nodes.iter().map(|node| &node.paths))
                    .filter_map(|source| match source {
                        entelechy_graph::Source::Node { node, port } => {
                            Some(self.producer(node, port).0)
                        }
                        entelechy_graph::Source::External(_) => None,
                    })
                    .collect()
            }
            Backing::Bundled(b) => b
                .fonts
                .iter()
                .filter_map(|font| match &font.atlas.codes {
                    entelechy_graph::Source::Node { node, port } => {
                        Some(self.producer(node, port).0)
                    }
                    entelechy_graph::Source::External(_) => None,
                })
                .collect(),
        }
    }

    pub(super) fn feed_fonts(&mut self) {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(_) => self.feed_document_fonts(),
            Backing::Bundled(_) => self.feed_bundled_fonts(),
        }
    }

    /// A Field's words taken later, not waiting for the work submitted
    /// after this call; see [`entelechy_kernel::Runtime::fetch`].
    pub fn fetch(&self, handle: Handle) -> Result<entelechy_kernel::Fetch, SessionError> {
        self.runtime
            .fetch(handle)
            .map_err(|e| SessionError::Observe(e.to_string()))
    }

    /// A Field's data as the Host holds it, brought back from the device
    /// first.
    pub fn field(&mut self, handle: Handle) -> Result<&entelechy_kernel::FieldData, SessionError> {
        self.runtime
            .materialize(handle)
            .map_err(|e| SessionError::Observe(e.to_string()))?;
        self.runtime.host().data(handle).map_err(SessionError::Host)
    }

    /// The output of `report` every interface shows: the first picture
    /// ([`entelechy_kernel::Schema::is_picture`]) the scene gives no
    /// device.
    pub fn picture_of(&self, report: &Report) -> Option<Handle> {
        report
            .outputs
            .iter()
            .filter(|(name, _)| !self.world.backing.is_presented(name))
            .map(|(_, handle)| *handle)
            .find(|handle| self.is_picture(*handle))
    }

    /// Whether the Field `handle` is a picture
    /// ([`entelechy_kernel::Schema::is_picture`]).
    pub fn is_picture(&self, handle: Handle) -> bool {
        let host = self.runtime.host();
        match (host.schema(handle), host.domain(handle)) {
            (Ok(schema), Ok(domain)) => schema.is_picture(domain),
            _ => false,
        }
    }

    /// The producing `(node, port)` of scene output `name` (or the primary
    /// output when `name` is `None`), when the output is wired from a node.
    pub fn output_source(&self, name: Option<&str>) -> Option<(entelechy_graph::NodeId, String)> {
        let graph = self.graph()?;
        let (_, source) = match name {
            Some(name) => graph.outputs.iter().find(|(output, _)| output == name)?,
            None => graph.primary_output()?,
        };
        match source {
            entelechy_graph::Source::Node { node, port } => Some((node.clone(), port.clone())),
            entelechy_graph::Source::External(_) => None,
        }
    }

    /// The Field of the scene output `name` (the first when `None`) as
    /// the last evaluation left it; the one place outputs are read by
    /// name.
    pub fn output(&self, name: Option<&str>) -> Result<Handle, String> {
        let graph = self.graph().ok_or("no scene is loaded")?;
        let (name, source) = match name {
            Some(name) => graph
                .outputs
                .iter()
                .find(|(output, _)| output == name)
                .ok_or_else(|| {
                    #[cfg(feature = "documents")]
                    let hint = entelechy_language::did_you_mean(
                        name,
                        graph.outputs.iter().map(|(output, _)| output.as_str()),
                    );
                    #[cfg(not(feature = "documents"))]
                    let hint = "";
                    format!("no output named `{name}`{hint}")
                })?,
            None => graph.primary_output().ok_or("the graph has no output")?,
        };
        match source {
            entelechy_graph::Source::Node { node, port } => self
                .cached(node, port)
                .ok_or_else(|| "evaluate before reading an output".to_owned()),
            entelechy_graph::Source::External(_) => {
                Err(format!("output `{name}` is an external image"))
            }
        }
    }

    /// Where the device holds `handle`, its size, and its pixel storage
    /// encoding when it is a directly presentable depth-1 pixel grid (`Vec4`,
    /// `Vec4 as f16`, or `Vec4 as unorm8`), shown as it lies without download.
    /// Anything else is shown through [`Session::picture`].
    pub fn on_device(
        &self,
        handle: Handle,
    ) -> Option<(
        &(dyn std::any::Any + Send + Sync),
        u32,
        u32,
        entelechy_kernel::Encoding,
    )> {
        let host = self.runtime.host();
        let schema = host.schema(handle).ok()?;
        let encoding = if !schema.is_pixel() {
            return None;
        } else if schema.is_wide() {
            entelechy_kernel::Encoding::Word
        } else {
            match schema.uniform_encoding()? {
                e @ (entelechy_kernel::Encoding::F16 | entelechy_kernel::Encoding::Unorm8) => e,
                _ => return None,
            }
        };
        if !host.domain(handle).is_ok_and(|d| d.depth() == 1) {
            return None;
        }
        let device = host.resident(handle).ok().flatten()?;
        let (width, height) = host.image_size(handle).ok()?;
        Some((device, width, height, encoding))
    }

    /// The Field of `report` the scene gives device `device`, when it
    /// gives one and the Field is of the structure the device takes.
    pub fn presented(&self, report: &Report, device: &str) -> Option<Handle> {
        let output = self.world.backing.presented_output(device)?;
        let handle = report
            .outputs
            .iter()
            .find(|(name, _)| name == output)
            .map(|(_, handle)| *handle)?;
        let host = self.runtime.host();
        let (schema, domain) = (host.schema(handle).ok()?, host.domain(handle).ok()?);
        crate::devices::fits_output(device, domain.shape(), schema).then_some(handle)
    }

    /// The output of `report` every interface shows as its pointer: the
    /// picture the scene gives `to pointer`.
    pub fn pointer_of(&self, report: &Report) -> Option<Handle> {
        self.presented(report, crate::devices::POINTER)
    }

    /// The output of `report` that says where the pointer points within its
    /// picture: the rows the scene gives `to pointer_tip`.
    pub fn hotspot_of(&self, report: &Report) -> Option<Handle> {
        self.presented(report, crate::devices::POINTER_TIP)
            .filter(|handle| {
                self.runtime
                    .host()
                    .domain(*handle)
                    .is_ok_and(|d| d.count() > 0)
            })
    }

    /// The output of `report` every interface plays, and its channels: the
    /// rows the scene gives `to sound`.
    pub fn sound_of(&self, report: &Report) -> Option<(Handle, usize)> {
        let handle = self.presented(report, crate::devices::SOUND)?;
        let channels = self.runtime.host().schema(handle).ok()?.value_words();
        Some((handle, channels))
    }

    /// Name of the output declared `to sound`, if any.
    pub fn sound_output_name(&self) -> Option<&str> {
        self.world.backing.presented_output(crate::devices::SOUND)
    }

    /// Names of inputs fed by Host device `device` (`= stage`, `= protocol`, ...).
    pub fn fed_by_device(&self, device: &str) -> Vec<String> {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => docs.scene.files().fed_by(device),
            Backing::Bundled(b) => b
                .feeds
                .iter()
                .filter(|(_, dev)| dev == device)
                .map(|(inp, _)| inp.clone())
                .collect(),
        }
    }

    /// Declared asset paths residing under a virtual `__world__/` directory,
    /// returned as `(file_name, resolved_path)` pairs so a Shell bridge can
    /// project only the world tables this scene actually reads.
    #[cfg(feature = "documents")]
    pub fn virtual_world_assets(&self) -> Vec<(String, PathBuf)> {
        let Some(docs) = self.world.backing.try_docs() else {
            return Vec::new();
        };
        docs.scene
            .files()
            .assets
            .iter()
            .filter(|asset| {
                asset
                    .path
                    .components()
                    .any(|c| c.as_os_str() == std::ffi::OsStr::new("__world__"))
            })
            .filter_map(|asset| {
                let file = asset.path.file_name()?.to_str()?.to_owned();
                Some((file, asset.path.clone()))
            })
            .collect()
    }

    /// Declared `__world__/` inputs together with each input's scene name and
    /// compiled [`entelechy_documents::inputs::TableElement`] layout, enabling
    /// direct zero-JSON [`FieldData`] projection into both source-backed and
    /// capsule-bundled Shell inputs.
    #[cfg(feature = "documents")]
    pub fn virtual_world_inputs(&self) -> Vec<crate::VirtualWorldInput> {
        let tables = entelechy_documents::inputs::table_elements(self.graph(), &self.runtime);
        match &self.world.backing {
            Backing::Documents(docs) => docs
                .scene
                .files()
                .assets
                .iter()
                .filter(|asset| {
                    asset
                        .path
                        .components()
                        .any(|c| c.as_os_str() == std::ffi::OsStr::new("__world__"))
                })
                .filter_map(|asset| {
                    let file_name = asset.path.file_name()?.to_str()?.to_owned();
                    let table = tables.get(&asset.name).cloned();
                    Some(crate::VirtualWorldInput {
                        input_name: asset.name.clone(),
                        file_name,
                        table,
                    })
                })
                .collect(),
            Backing::Bundled(b) => b
                .feeds
                .iter()
                .filter_map(|(input_name, device)| {
                    let file_name = device.strip_prefix("__world__/")?.to_owned();
                    let table = tables.get(input_name).cloned();
                    Some(crate::VirtualWorldInput {
                        input_name: input_name.clone(),
                        file_name,
                        table,
                    })
                })
                .collect(),
        }
    }

    /// Adopts a native [`entelechy_kernel::FieldData`] directly into external
    /// input `name` without serializing through text files or triggering a
    /// document reload.
    pub fn feed_input_field(
        &mut self,
        name: &str,
        data: entelechy_kernel::FieldData,
    ) -> Result<(), String> {
        let handle = self
            .runtime
            .host_mut()
            .adopt(data)
            .map_err(|e| e.to_string())?;
        self.hold_device_input(name, handle);
        Ok(())
    }

    /// Monotonic counter bumped whenever any transient port override changes.
    pub fn override_epoch(&self) -> u64 {
        self.world.override_epoch
    }

    /// Installs or updates a transient non-destructive output override for
    /// `(node, port)` from flat numeric values matching the port's schema and
    /// domain without modifying scene documents or committed `<~` state.
    pub fn override_port_values(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
        values: &[f64],
    ) -> Result<usize, String> {
        let key = (node.clone(), port.to_owned());
        let (schema, domain) = if let Some(&existing) = self.world.port_overrides.get(&key) {
            let host = self.runtime.host();
            (
                host.schema(existing).map_err(|e| e.to_string())?.clone(),
                host.domain(existing).map_err(|e| e.to_string())?,
            )
        } else if let Some(cached) = self.cached(node, port) {
            let host = self.runtime.host();
            (
                host.schema(cached).map_err(|e| e.to_string())?.clone(),
                host.domain(cached).map_err(|e| e.to_string())?,
            )
        } else {
            let graph = self
                .graph()
                .ok_or_else(|| "no scene is loaded".to_owned())?;
            let gnode = graph
                .nodes
                .iter()
                .find(|n| n.id == *node)
                .ok_or_else(|| format!("unknown node `{node}`"))?;
            let kv = self
                .runtime
                .kernel(&gnode.kernel)
                .ok_or_else(|| format!("unknown kernel `{}`", gnode.kernel))?;
            let out_port = kv
                .manifest()
                .outputs
                .iter()
                .find(|o| o.name == port)
                .ok_or_else(|| format!("node `{node}` has no output port `{port}`"))?;
            if out_port.ty.shape != entelechy_ir::Shape::Rows {
                return Err(format!(
                    "`{node}.{port}` has shape {} and has no cached domain yet; evaluate first before overriding",
                    out_port.ty.shape
                ));
            }
            let schema = out_port.ty.schema.clone();
            let mut stride = 0usize;
            let mut w = 0usize;
            while w < schema.scalars().len() {
                stride += 1;
                w += schema.scalars()[w].words();
            }
            let stride = stride.max(1);
            if values.is_empty() || !values.len().is_multiple_of(stride) {
                return Err(format!(
                    "`{node}.{port}` expects a non-empty multiple of {stride} value(s), got {}",
                    values.len()
                ));
            }
            let count = (values.len() / stride) as u32;
            (schema, entelechy_graph::Domain::Rows(count))
        };

        let raw_scalars = schema.scalars();
        let mut scalars = Vec::with_capacity(raw_scalars.len());
        let mut sw = 0usize;
        while sw < raw_scalars.len() {
            let s = raw_scalars[sw];
            scalars.push(s);
            sw += s.words();
        }
        let expected_vals = domain.count() * scalars.len();
        if values.len() != expected_vals {
            return Err(format!(
                "`{node}.{port}` expects {expected_vals} value(s) ({} x {}), got {}",
                domain.count(),
                scalars.len(),
                values.len()
            ));
        }

        let mut words = Vec::with_capacity(domain.count() * schema.value_words());
        for elem in 0..domain.count() {
            let base = elem * scalars.len();
            for (i, scalar) in scalars.iter().enumerate() {
                let v = values[base + i];
                match scalar {
                    entelechy_kernel::Scalar::Float => words.push((v as f32).to_bits()),
                    entelechy_kernel::Scalar::Int => words.push((v as i32) as u32),
                    entelechy_kernel::Scalar::Bool => words.push(u32::from(v != 0.0)),
                    entelechy_kernel::Scalar::Double => {
                        let bits = v.to_bits();
                        words.push(bits as u32);
                        words.push((bits >> 32) as u32);
                    }
                    entelechy_kernel::Scalar::Long => {
                        let bits = (v as i64) as u64;
                        words.push(bits as u32);
                        words.push((bits >> 32) as u32);
                    }
                }
            }
        }

        let word_count = words.len();
        let data = entelechy_kernel::FieldData::from_values(schema, domain, &words)
            .map_err(|e| e.to_string())?;
        let _ = self.world.evaluator.confirm(&mut self.runtime);
        let handle = self
            .runtime
            .host_mut()
            .adopt(data)
            .map_err(|e| e.to_string())?;
        let is_new_key = !self.world.port_overrides.contains_key(&key);
        if let Some(old) = self.world.port_overrides.insert(key, handle)
            && old != handle
        {
            let _ = self.runtime.host_mut().release(old);
        }
        if is_new_key {
            self.world.override_graph_cache = None;
        }
        self.world.override_epoch = self.world.override_epoch.wrapping_add(1);
        Ok(word_count)
    }

    /// Removes a transient port override for `(node, port)`, restoring the
    /// node's normal DAG evaluation on the next frame.
    pub fn clear_port_override(&mut self, node: &entelechy_graph::NodeId, port: &str) -> bool {
        let key = (node.clone(), port.to_owned());
        let Some(old) = self.world.port_overrides.remove(&key) else {
            return false;
        };
        let _ = self.world.evaluator.confirm(&mut self.runtime);
        let _ = self.runtime.host_mut().release(old);
        self.world.override_graph_cache = None;
        self.world.override_epoch = self.world.override_epoch.wrapping_add(1);
        true
    }

    /// Removes all active transient port overrides on the active world.
    pub fn clear_port_overrides(&mut self) -> bool {
        if self.world.port_overrides.is_empty() {
            return false;
        }
        let _ = self.world.evaluator.confirm(&mut self.runtime);
        let removed = std::mem::take(&mut self.world.port_overrides);
        let host = self.runtime.host_mut();
        for (_, h) in removed {
            let _ = host.release(h);
        }
        self.world.override_graph_cache = None;
        self.world.override_epoch = self.world.override_epoch.wrapping_add(1);
        true
    }

    /// Applies any active transient port overrides onto `graph` via synthetic
    /// external bindings, reusing the cached `Arc<Graph>` across value-only
    /// updates so the evaluator never replans or recompiles pipelines.
    pub(super) fn apply_port_overrides(
        &mut self,
        graph: Arc<Graph>,
    ) -> (Arc<Graph>, Option<BTreeMap<String, Handle>>) {
        if self.world.port_overrides.is_empty() {
            return (graph, None);
        }
        let keys: Vec<(entelechy_graph::NodeId, String)> =
            self.world.port_overrides.keys().cloned().collect();
        let overridden_graph = match &self.world.override_graph_cache {
            Some(cached)
                if cached
                    .base
                    .upgrade()
                    .is_some_and(|w| Arc::ptr_eq(&w, &graph))
                    && cached.keys == keys =>
            {
                Arc::clone(&cached.graph)
            }
            _ => {
                let mut g = (*graph).clone();
                for (n, p) in &keys {
                    let ext = format!("__override__::{n}::{p}");
                    if !g.externals.contains(&ext) {
                        g.externals.push(ext.clone());
                    }
                    for gnode in &mut g.nodes {
                        for binding in gnode.inputs.values_mut() {
                            if let entelechy_graph::Binding::Now(entelechy_graph::Source::Node {
                                node,
                                port,
                            }) = binding
                                && node == n
                                && port == p
                            {
                                *binding = entelechy_graph::Binding::Now(
                                    entelechy_graph::Source::External(ext.clone()),
                                );
                            }
                        }
                    }
                    for (_, out_src) in &mut g.outputs {
                        if let entelechy_graph::Source::Node { node, port } = out_src
                            && node == n
                            && port == p
                        {
                            *out_src = entelechy_graph::Source::External(ext.clone());
                        }
                    }
                }
                let built = Arc::new(g);
                self.world.override_graph_cache = Some(OverrideGraphCache {
                    base: Arc::downgrade(&graph),
                    keys,
                    graph: Arc::clone(&built),
                });
                built
            }
        };
        let mut merged = self.world.backing.handles().clone();
        for ((n, p), &h) in &self.world.port_overrides {
            merged.insert(format!("__override__::{n}::{p}"), h);
        }
        (overridden_graph, Some(merged))
    }

    /// Stores a snapshot in memory under `slot` for zero-IO Play/Edit rollback,
    /// bounded to [`MAX_SNAPSHOT_SLOTS`] entries with oldest-slot eviction.
    #[cfg(feature = "documents")]
    pub fn save_snapshot_slot(&mut self, slot: String) -> Result<(u64, u64), String> {
        let snap = self.snapshot()?;
        let pos = (snap.revision, snap.frame);
        self.snapshot_slot_order.retain(|existing| existing != &slot);
        while self.snapshot_slots.len() >= MAX_SNAPSHOT_SLOTS {
            let Some(oldest) = self.snapshot_slot_order.pop_front() else {
                break;
            };
            self.snapshot_slots.remove(&oldest);
        }
        self.snapshot_slot_order.push_back(slot.clone());
        self.snapshot_slots.insert(slot, snap);
        Ok(pos)
    }

    /// Removes one saved in-memory snapshot slot, releasing its retained state copy.
    #[cfg(feature = "documents")]
    pub fn clear_snapshot_slot(&mut self, slot: &str) -> bool {
        self.snapshot_slot_order.retain(|existing| existing != slot);
        self.snapshot_slots.remove(slot).is_some()
    }

    /// Removes all saved in-memory snapshot slots.
    #[cfg(feature = "documents")]
    pub fn clear_snapshot_slots(&mut self) {
        self.snapshot_slots.clear();
        self.snapshot_slot_order.clear();
    }

    /// Clones a previously saved in-memory snapshot slot.
    #[cfg(feature = "documents")]
    pub fn snapshot_slot(&self, slot: &str) -> Option<crate::Snapshot> {
        self.snapshot_slots.get(slot).cloned()
    }

    /// Adopts a native [`entelechy_kernel::Image`] directly into external input
    /// `name` without PNG encoding or disk IO.
    pub fn feed_input_image(
        &mut self,
        name: &str,
        image: entelechy_kernel::Image,
    ) -> Result<(), String> {
        let handle = self
            .runtime
            .host_mut()
            .adopt_image(image)
            .map_err(|e| e.to_string())?;
        self.hold_device_input(name, handle);
        Ok(())
    }

    /// Holds `handle` as the Field for external input `name`, releasing any
    /// previous Field held by `name`.
    fn hold_device_input(&mut self, name: &str, handle: Handle) {
        let host = self.runtime.host_mut();
        match &mut self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => docs.inputs.hold(host, name, handle),
            Backing::Bundled(b) => bundled::hold_in(&mut b.handles, host, name, handle),
        }
    }

    /// Seeds neutral defaults for unheld `= stage` (1x1 black pixel) and
    /// `= protocol` (`[0]` empty string) device inputs so Shell scenes check,
    /// replay, and run cleanly standalone without a mounted target world.
    pub(super) fn seed_shell_devices(&mut self) {
        let stage_inputs = self.fed_by_device(crate::devices::STAGE);
        for name in stage_inputs {
            if self.world.backing.handles().contains_key(&name) {
                continue;
            }
            if let Ok(img) = entelechy_kernel::Image::from_pixels(1, 1, vec![[0.0, 0.0, 0.0, 1.0]])
                && let Ok(handle) = self.runtime.host_mut().adopt_image(img)
            {
                self.hold_device_input(&name, handle);
            }
        }
        let proto_inputs = self.fed_by_device(crate::devices::PROTOCOL);
        for name in proto_inputs {
            if self.world.backing.handles().contains_key(&name) {
                continue;
            }
            if let Ok(data) = entelechy_kernel::FieldData::from_storage(
                entelechy_kernel::Schema::new(vec![entelechy_kernel::Scalar::Int]),
                entelechy_kernel::Domain::Rows(1),
                vec![0],
            ) && let Ok(handle) = self.runtime.host_mut().adopt(data)
            {
                self.hold_device_input(&name, handle);
            }
        }
    }

    /// Feeds `source`'s rendered picture `handle` into every `= stage` input of
    /// `self`. When both sessions share a device backend, adopts the resident
    /// device object zero-copy without GPU copy or Host readback; otherwise
    /// transfers Host pixel data. Returns `Ok(true)` when the input updated.
    pub fn feed_stage_image(
        &mut self,
        source: &mut Session,
        handle: Handle,
    ) -> Result<bool, String> {
        let names = self.fed_by_device(crate::devices::STAGE);
        if names.is_empty() {
            return Ok(false);
        }
        let same_device = self.runtime.has_device()
            && source.runtime.has_device()
            && self.runtime.backend_name() == source.runtime.backend_name();
        if same_device
            && let Some(shared) = source
                .runtime
                .host()
                .resident_shared(handle)
                .map_err(|e| e.to_string())?
        {
            let all_held = names
                .iter()
                .all(|n| self.world.backing.handles().contains_key(n));
            if all_held
                && self
                    .last_stage_dev
                    .as_ref()
                    .and_then(std::sync::Weak::upgrade)
                    .is_some_and(|prev| Arc::ptr_eq(&prev, &shared.device))
            {
                return Ok(false);
            }
            for name in &names {
                let adopted = self
                    .runtime
                    .host_mut()
                    .adopt_resident_shared(
                        shared.schema.clone(),
                        shared.domain,
                        shared.device_bytes,
                        Arc::clone(&shared.device),
                    )
                    .map_err(|e| e.to_string())?;
                self.hold_device_input(name, adopted);
            }
            self.last_stage_dev = Some(Arc::downgrade(&shared.device));
            return Ok(true);
        }
        let data = match source.runtime.host().data(handle) {
            Ok(data) => data.clone(),
            Err(_) => entelechy_kernel::FieldData::from_image(
                source.picture(handle).map_err(|e| e.to_string())?,
            ),
        };
        for name in &names {
            let adopted = self
                .runtime
                .host_mut()
                .adopt(data.clone())
                .map_err(|e| e.to_string())?;
            self.hold_device_input(name, adopted);
        }
        self.last_stage_dev = None;
        Ok(true)
    }

    /// Feeds `text` (a Creation Protocol JSON reply) into every `= protocol`
    /// input of `self` as a null-terminated `Rows<Int>` of Unicode codepoints.
    /// Returns `Ok(true)` when updated.
    pub fn feed_protocol_reply(&mut self, text: &str) -> Result<bool, String> {
        let names = self.fed_by_device(crate::devices::PROTOCOL);
        if names.is_empty() {
            return Ok(false);
        }
        let all_held = names
            .iter()
            .all(|n| self.world.backing.handles().contains_key(n));
        if all_held && self.last_protocol_reply.as_deref() == Some(text) {
            return Ok(false);
        }
        let mut words: Vec<u32> = text.chars().map(u32::from).collect();
        words.push(0);
        let schema = entelechy_kernel::Schema::new(vec![entelechy_kernel::Scalar::Int]);
        let domain = entelechy_kernel::Domain::Rows(words.len() as u32);
        for name in &names {
            let data =
                entelechy_kernel::FieldData::from_storage(schema.clone(), domain, words.clone())
                    .map_err(|e| e.to_string())?;
            let adopted = self
                .runtime
                .host_mut()
                .adopt(data)
                .map_err(|e| e.to_string())?;
            self.hold_device_input(name, adopted);
        }
        self.last_protocol_reply = Some(text.to_owned());
        Ok(true)
    }

    /// Reads the Shell's input and sub-viewport routing emitted `to stage` in
    /// `report`, if declared.
    pub fn stage_route_of(&mut self, report: &Report) -> Option<crate::ShellRoute> {
        let handle = self.presented(report, crate::devices::STAGE)?;
        let _ = self.runtime.materialize(handle);
        let data = self.runtime.host().data(handle).ok()?;
        let values = data.values();
        let at = |i: usize| values.get(i).copied().map(f32::from_bits).unwrap_or(0.0);
        let capture_pointer = at(0) > 0.5;
        let capture_keyboard = at(1) > 0.5;
        let viewport = if values.len() >= 6 {
            let vp = [at(2), at(3), at(4), at(5)];
            (vp.iter().all(|v| v.is_finite()) && vp[2] >= 1.0 && vp[3] >= 1.0).then_some(vp)
        } else {
            None
        };
        let cursor = if values.len() >= 7 {
            let raw = at(6);
            if raw.is_finite() {
                raw.round().clamp(0.0, 7.0) as u8
            } else {
                0
            }
        } else {
            0
        };
        Some(crate::ShellRoute {
            capture_pointer,
            capture_keyboard,
            viewport,
            cursor,
        })
    }

    /// Reads the Shell's Creation Protocol request text emitted `to protocol`
    /// in `report` (characters up to the first `0`), if declared as `Rows<Int>`.
    pub fn protocol_request_of(&mut self, report: &Report) -> Option<String> {
        match self.protocol_output_of(report)? {
            crate::ProtocolOutput::Text(text) => Some(text),
            crate::ProtocolOutput::Table { .. } => None,
        }
    }

    /// Reads whatever a Shell emitted `to protocol` in `report`: either legacy
    /// UTF-8 JSON text (`Rows<Int>`) or native structured request row(s)
    /// (`Rows<Struct>`) together with their compiled column names.
    pub fn protocol_output_of(&mut self, report: &Report) -> Option<crate::ProtocolOutput> {
        let output_name = self
            .world
            .backing
            .presented_output(crate::devices::PROTOCOL)?
            .to_owned();
        let handle = self.presented(report, crate::devices::PROTOCOL)?;
        self.runtime.materialize(handle).ok()?;
        let data = self.runtime.host().data(handle).ok()?.clone();
        if data.schema().scalars() == [entelechy_kernel::Scalar::Int] {
            let text: String = data
                .values()
                .iter()
                .take_while(|&&word| word != 0)
                .filter_map(|&word| char::from_u32(word))
                .collect();
            return Some(crate::ProtocolOutput::Text(text));
        }
        let graph = self.world.backing.graph()?;
        let src = graph
            .outputs
            .iter()
            .find(|(name, _)| name == &output_name)
            .map(|(_, src)| src)?;
        let names = match src {
            entelechy_graph::Source::Node { node, port } => {
                let gnode = graph.nodes.iter().find(|n| &n.id == node)?;
                let version = self.runtime.kernel(&gnode.kernel)?;
                let declared = version
                    .manifest()
                    .outputs
                    .iter()
                    .find(|p| &p.name == port)?;
                let native;
                let structs: &[entelechy_ir::StructDef] = match (version.module(), version.native())
                {
                    (Some(module), _) => &module.structs,
                    (None, Some(op)) => {
                        native = op.structs();
                        &native
                    }
                    (None, None) => &[],
                };
                entelechy_ir::number_names(declared.element(), structs)?
            }
            #[cfg(feature = "documents")]
            entelechy_graph::Source::External(inp) => {
                crate::observe::input_element_names(Some(graph), &self.runtime, handle, inp).ok()?
            }
            #[cfg(not(feature = "documents"))]
            entelechy_graph::Source::External(_) => return None,
        };
        if names.len() != data.schema().scalars().len() || names.iter().all(|n| n.is_empty()) {
            return None;
        }
        Some(crate::ProtocolOutput::Table { data, names })
    }

    /// Shared handle to the currently loaded graph, for identity checks.
    pub fn shared_graph(&self) -> Option<Arc<Graph>> {
        self.world.backing.shared_graph().cloned()
    }

    /// Whether at least one evaluation or warp tick has succeeded since the
    /// scene opened or state was last reset.
    pub fn has_evaluated(&self) -> bool {
        self.has_evaluated
    }

    /// Extracts an audio-exclusive DAG slice for independent real-time sound
    /// evaluation, respecting both session pins and any `extra_pinned` nodes
    /// (such as a live preview node).
    pub fn audio_slice(
        &self,
        extra_pinned: &[entelechy_graph::NodeId],
    ) -> Option<crate::audio_slice::AudioSlice> {
        let graph = self.world.backing.graph()?;
        let sound_output = self.sound_output_name()?;
        let mut pinned = self.pins.clone();
        pinned.extend(extra_pinned.iter().cloned());
        crate::audio_slice::AudioSlice::extract(graph, sound_output, &self.runtime, &pinned)
    }

    /// Enables or disables skipping the audio-private cone during
    /// [`Session::evaluate`] while an external real-time sound worker owns
    /// `slice`. Automatically disengages if the loaded graph changes.
    pub fn set_audio_offload(&mut self, slice: Option<&crate::audio_slice::AudioSlice>) {
        self.audio_offload = slice.and_then(|slice| {
            let current = self.world.backing.shared_graph()?.clone();
            Some((current, Arc::clone(&slice.main_graph)))
        });
        if self.audio_offload.is_none() {
            self.audio_boundary_fetches.clear();
            self.audio_boundary_cache.clear();
        }
        self.repin_at = None;
    }

    /// Whether [`Session::evaluate`] currently skips an offloaded audio cone
    /// for the active graph.
    pub fn is_audio_offloaded(&self) -> bool {
        matches!(
            (&self.audio_offload, self.world.backing.shared_graph()),
            (Some((for_graph, _)), Some(current)) if Arc::ptr_eq(for_graph, current)
        )
    }

    /// Whether `node` exists in the active scene graph but is currently skipped
    /// by the offloaded audio-worker `main_graph`.
    pub fn is_offloaded_node(&self, node: &entelechy_graph::NodeId) -> bool {
        matches!(
            (&self.audio_offload, self.world.backing.shared_graph()),
            (Some((for_graph, main_graph)), Some(current))
                if Arc::ptr_eq(for_graph, current)
                    && current.nodes.iter().any(|n| n.id == *node)
                    && !main_graph.nodes.iter().any(|n| n.id == *node)
        )
    }

    /// The nodes in the active scene graph currently skipped by the offloaded
    /// audio-worker `main_graph`.
    pub fn offloaded_nodes(&self) -> BTreeSet<entelechy_graph::NodeId> {
        let Some((for_graph, main_graph)) = &self.audio_offload else {
            return BTreeSet::new();
        };
        let Some(current) = self.world.backing.shared_graph() else {
            return BTreeSet::new();
        };
        if !Arc::ptr_eq(for_graph, current) {
            return BTreeSet::new();
        }
        let main_ids: BTreeSet<&entelechy_graph::NodeId> =
            main_graph.nodes.iter().map(|n| &n.id).collect();
        current
            .nodes
            .iter()
            .filter(|n| !main_ids.contains(&n.id))
            .map(|n| n.id.clone())
            .collect()
    }

    /// Collects the validated IR modules, generations, and sources for every
    /// Kernel referenced by `slice`.
    pub fn audio_modules(
        &self,
        slice: &crate::audio_slice::AudioSlice,
    ) -> Option<Vec<crate::audio_slice::AudioModule>> {
        let mut modules = Vec::with_capacity(slice.kernels.len());
        for id in &slice.kernels {
            let version = self.runtime.kernel(id)?;
            let module = version.module()?.clone();
            modules.push(crate::audio_slice::AudioModule {
                id: id.clone(),
                generation: version.generation(),
                module,
                source: version.source().to_owned(),
            });
        }
        Some(modules)
    }

    /// Captures a lightweight Host-memory snapshot of all boundary outputs
    /// from `main_graph`, changed scene externals, and graph parameters for
    /// `slice`. Returns `None` if any required boundary Field is missing,
    /// device-only, or exceeds [`crate::audio_slice::MAX_BOUNDARY_BYTES`].
    pub fn capture_audio_snapshot(
        &self,
        slice: &crate::audio_slice::AudioSlice,
        known_externals: &BTreeMap<String, Handle>,
    ) -> Option<crate::audio_slice::AudioSnapshot> {
        let host = self.runtime.host();
        let mut boundaries = Vec::with_capacity(slice.boundaries.len());
        let mut boundary_bytes = 0usize;
        for boundary in &slice.boundaries {
            let handle = self.cached(&boundary.node, &boundary.port)?;
            let data = host.data(handle).ok()?;
            boundary_bytes = boundary_bytes.saturating_add(data.values().len() * 4);
            if boundary_bytes > crate::audio_slice::MAX_BOUNDARY_BYTES {
                return None;
            }
            boundaries.push((boundary.external.clone(), data.clone()));
        }

        let handles = self.world.backing.handles();
        let mut changed_externals = Vec::new();
        let mut ext_bytes = 0usize;
        for name in &slice.externals {
            let Some(&handle) = handles.get(name) else {
                continue;
            };
            if known_externals.get(name) == Some(&handle) {
                continue;
            }
            let data = host.data(handle).ok()?;
            ext_bytes = ext_bytes.saturating_add(data.values().len() * 4);
            if ext_bytes > crate::audio_slice::MAX_EXTERNAL_BYTES {
                return None;
            }
            changed_externals.push((name.clone(), handle, data.clone()));
        }

        Some(crate::audio_slice::AudioSnapshot {
            boundaries,
            changed_externals,
            params: self.world.backing.params().clone(),
        })
    }

    /// Captures an [`crate::audio_slice::AudioSnapshot`] for a live sound
    /// worker, transparently pipelining device-resident boundary Fields (such
    /// as GPU-computed neural loss scalars) across frames via non-blocking
    /// [`entelechy_kernel::Fetch`] readbacks so GPU-only training loops keep
    /// the dedicated real-time sound worker alive without pipeline stalls.
    pub fn capture_audio_snapshot_live(
        &mut self,
        slice: &crate::audio_slice::AudioSlice,
        known_externals: &BTreeMap<String, Handle>,
        block_first: bool,
    ) -> Option<crate::audio_slice::AudioSnapshot> {
        let mut boundaries = Vec::with_capacity(slice.boundaries.len());
        let mut boundary_bytes = 0usize;
        for boundary in &slice.boundaries {
            let key = (boundary.node.clone(), boundary.port.clone());
            let handle = self.cached(&boundary.node, &boundary.port)?;
            let data = if let Ok(data) = self.runtime.host().data(handle) {
                self.audio_boundary_fetches.remove(&key);
                let cloned = data.clone();
                // Keep the latest Host value cached so if this producer
                // promotes onto the GPU on a later frame, the audio worker
                // transitions seamlessly into 1-frame overlapped async fetches
                // with zero stall and never drops out of dedicated audio mode.
                self.audio_boundary_cache.insert(key, cloned.clone());
                cloned
            } else {
                let bytes = {
                    let host = self.runtime.host();
                    let schema = host.schema(handle).ok()?;
                    let domain = host.domain(handle).ok()?;
                    schema.storage_words(domain.count()).saturating_mul(4)
                };
                if boundary_bytes.saturating_add(bytes) > crate::audio_slice::MAX_BOUNDARY_BYTES {
                    return None;
                }
                // Redeem the previous frame's overlapped async fetch (already
                // completed behind the frame in flight) before queuing this
                // frame's handle.
                if let Some((_, pending)) = self.audio_boundary_fetches.remove(&key)
                    && let Ok(landed) = pending.take()
                {
                    self.audio_boundary_cache.insert(key.clone(), landed);
                }
                if let Some(cached) = self.audio_boundary_cache.get(&key).cloned() {
                    if let Ok(next) = self.fetch(handle) {
                        self.audio_boundary_fetches.insert(key, (handle, next));
                    }
                    cached
                } else {
                    // First observation of a device-resident boundary (startup
                    // or hot-reload): seed once so subsequent frames stay
                    // 1-frame overlapped without stalling or dropping offload.
                    let _ = block_first;
                    let landed = self.fetch(handle).ok()?.take().ok()?;
                    self.audio_boundary_cache.insert(key, landed.clone());
                    landed
                }
            };
            boundary_bytes = boundary_bytes.saturating_add(data.values().len() * 4);
            if boundary_bytes > crate::audio_slice::MAX_BOUNDARY_BYTES {
                return None;
            }
            boundaries.push((boundary.external.clone(), data));
        }

        let handles = self.world.backing.handles();
        let host = self.runtime.host();
        let mut changed_externals = Vec::new();
        let mut ext_bytes = 0usize;
        for name in &slice.externals {
            let Some(&handle) = handles.get(name) else {
                continue;
            };
            if known_externals.get(name) == Some(&handle) {
                continue;
            }
            let data = host.data(handle).ok()?;
            ext_bytes = ext_bytes.saturating_add(data.values().len() * 4);
            if ext_bytes > crate::audio_slice::MAX_EXTERNAL_BYTES {
                return None;
            }
            changed_externals.push((name.clone(), handle, data.clone()));
        }

        Some(crate::audio_slice::AudioSnapshot {
            boundaries,
            changed_externals,
            params: self.world.backing.params().clone(),
        })
    }

    /// Builds a lightweight processor-only runtime (JIT where available,
    /// otherwise interpreter) for an offloaded real-time sound worker.
    pub fn audio_runtime(budget_words: usize) -> Result<Runtime, String> {
        let backend = Self::ordered_beside_gpu()
            .ok_or_else(|| "no processor backend available for real-time audio".to_owned())?;
        Ok(Runtime::with_backend(budget_words, backend))
    }

    /// A Field of pixels as an image, brought back from the device first.
    pub fn picture(&mut self, handle: Handle) -> Result<entelechy_kernel::Image, SessionError> {
        self.runtime
            .image(handle)
            .map_err(|e| SessionError::Observe(e.to_string()))
    }

    /// Resolves `target` (`node` or `node.port`, including placed subgraphs
    /// and repeated nodes) to the producing `(node, port)` in the loaded
    /// graph.
    pub fn resolve_port(&self, target: &str) -> Result<(entelechy_graph::NodeId, String), String> {
        let graph = self
            .graph()
            .ok_or_else(|| "no scene is loaded".to_owned())?;
        let whole = entelechy_graph::NodeId(target.to_owned().into());
        if let Some(found) = graph.producer(&whole, "result") {
            return Ok(found);
        }
        if let Some((node, port)) = entelechy_graph::split_port(target)
            && let Some(found) = graph.producer(&node, &port)
        {
            return Ok(found);
        }
        #[cfg(feature = "documents")]
        let hint = {
            let known: Vec<&str> = graph.nodes.iter().map(|n| n.id.0.as_str()).collect();
            let near = entelechy_language::nearest(target, known.iter().copied());
            entelechy_language::suggestion(near)
        };
        #[cfg(not(feature = "documents"))]
        let hint = String::new();
        Err(format!(
            "`{target}` is not a node or `node.port` of this scene{hint}"
        ))
    }

    /// Reads the first scalar number of element 0 of `handle` as `f64`.
    fn first_scalar(&mut self, handle: Handle, label: &str) -> Result<f64, String> {
        let data = self.field(handle).map_err(|e| format!("`{label}`: {e}"))?;
        if data.domain().count() == 0 {
            return Err(format!("`{label}` has 0 elements"));
        }
        let schema = data.schema();
        let per = schema.value_words().max(1);
        let words = data.values();
        let numbers = entelechy_kernel::Number::of_element(schema, &words[..per]);
        let Some(first) = numbers.first().copied() else {
            return Err(format!("`{label}` holds no scalar number"));
        };
        Ok(match first {
            entelechy_kernel::Number::Float(v) => f64::from(v),
            entelechy_kernel::Number::Double(v) => v,
            entelechy_kernel::Number::Int(v) => f64::from(v),
            entelechy_kernel::Number::Long(v) => v as f64,
            entelechy_kernel::Number::Bool(v) => f64::from(u8::from(v)),
        })
    }

    /// Steps causal `<~` state forward up to `steps` ticks separated by `dt`
    /// seconds without evaluating unasked viewport or audio outputs, stopping
    /// early when `until` becomes non-zero or non-finite, or once a clockless
    /// scene settles to a fixed point.
    #[allow(clippy::too_many_arguments)]
    pub fn step_state(
        &mut self,
        base_context: &Context,
        time_given: bool,
        steps: u64,
        dt: f64,
        nodes: &[entelechy_graph::NodeId],
        until: Option<&str>,
    ) -> Result<StepOutcome, StepError> {
        const MAX_STEPS: u64 = 100_000;
        if steps == 0 || steps > MAX_STEPS {
            return Err(StepError::Message(format!(
                "`steps` must be between 1 and {MAX_STEPS}, got {steps}"
            )));
        }
        if !dt.is_finite() || dt < 0.0 {
            return Err(StepError::Message(format!(
                "`dt` must be a non-negative finite number of seconds, got {dt}"
            )));
        }
        self.confirm().map_err(|error| StepError::Evaluate {
            step: 0,
            context: Box::new(self.last_context),
            error: Box::new(error),
        })?;
        self.one_frame_in_flight();

        let until_target = match until {
            Some(target) => Some((
                target,
                self.resolve_port(target).map_err(StepError::Message)?,
            )),
            None => None,
        };
        let mut requested_producers = Vec::with_capacity(nodes.len());
        for node in nodes {
            let (producer, _) = self
                .resolve_port(node.0.as_str())
                .map_err(StepError::Message)?;
            requested_producers.push(producer);
        }

        let mut temporary_pins = Vec::new();
        for candidate in requested_producers
            .iter()
            .chain(until_target.as_ref().map(|(_, (n, _))| n))
        {
            if !self.pins.contains(candidate) && !temporary_pins.contains(candidate) {
                temporary_pins.push(candidate.clone());
                self.pins.push(candidate.clone());
                self.repin_at = None;
            }
        }
        if self.is_audio_offloaded() {
            self.repin_at = None;
        }
        self.repin();

        let result = (|| -> Result<StepOutcome, StepError> {
            let mut demand: BTreeSet<entelechy_graph::NodeId> =
                requested_producers.into_iter().collect();
            if let Some((_, (ref node, _))) = until_target {
                demand.insert(node.clone());
            }
            demand.extend(self.fed_sources());
            demand.extend(self.written_sources());

            let start_time = if time_given {
                base_context.time
            } else if self.has_evaluated {
                self.last_context.time + dt
            } else {
                0.0
            };
            let clock_moves = dt != 0.0 && self.reads_clock_for(Some(&demand));
            let began = entelechy_kernel::clock::now();
            let mut active = 0u64;
            let mut last_report: Option<entelechy_graph::StateStep> = None;
            let mut final_time = start_time;
            let mut stopped = StepStop::Steps;
            let mut until_value = None;
            let mut ran_steps = 0u64;

            let mut held_input = entelechy_abi::InputState::default();
            held_input.pointer = base_context.input.pointer;
            held_input.sticks = base_context.input.sticks;
            held_input.pads = base_context.input.pads;
            for button in 0..entelechy_abi::BUTTONS {
                if base_context.input.button(button) {
                    held_input.set_button(button, true);
                }
            }
            for code in 0..256 {
                if base_context.input.key(code) {
                    held_input.set_key(code, true);
                }
            }

            for index in 0..steps {
                let mut step_context = *base_context;
                step_context.time = start_time + (index as f64) * dt;
                if index > 0 {
                    step_context.input = held_input;
                }
                self.before_tick(step_context.time, false);
                let graph = self.world.backing.shared_graph().cloned().ok_or_else(|| {
                    StepError::Evaluate {
                        step: index + 1,
                        context: Box::new(step_context),
                        error: Box::new(no_scene()),
                    }
                })?;
                let step = match self.world.evaluator.evaluate_state(
                    &graph,
                    &mut self.runtime,
                    self.world.backing.handles(),
                    &step_context,
                    self.world.backing.params(),
                    &demand,
                ) {
                    Ok(step) => step,
                    Err(error) => {
                        self.tally();
                        let error = self.with_refusal(error);
                        self.failing = Some(self.told(&error));
                        return Err(StepError::Evaluate {
                            step: index + 1,
                            context: Box::new(step_context),
                            error: Box::new(error),
                        });
                    }
                };
                self.last_context = step_context;
                self.after_tick_committed();
                final_time = step_context.time;
                ran_steps = index + 1;
                if !step.committed.is_empty() {
                    active += 1;
                }
                #[cfg(feature = "documents")]
                self.write_confirmed();
                self.write_bundled_confirmed();
                #[cfg(feature = "documents")]
                self.follow_rows();

                if let Some((label, (ref u_node, ref u_port))) = until_target {
                    let handle = self.world.evaluator.cached(u_node, u_port).ok_or_else(|| {
                        StepError::Message(format!(
                            "`{label}` produced no value on step {}",
                            index + 1
                        ))
                    })?;
                    let value = self
                        .first_scalar(handle, label)
                        .map_err(StepError::Message)?;
                    until_value = Some(value);
                    if !value.is_finite() {
                        stopped = StepStop::NonFinite;
                        last_report = Some(step);
                        break;
                    }
                    if value != 0.0 {
                        stopped = StepStop::Until;
                        last_report = Some(step);
                        break;
                    }
                }

                let settled_now = index > 0
                    && !clock_moves
                    && step.executed.is_empty()
                    && step.committed.is_empty()
                    && step.pending.is_empty()
                    && !self.has_running()
                    && !match &self.world.backing {
                        #[cfg(feature = "documents")]
                        Backing::Documents(docs) => docs.resized,
                        Backing::Bundled(_) => false,
                    };
                last_report = Some(step);
                if settled_now {
                    stopped = StepStop::Settled;
                    break;
                }
            }

            Ok(StepOutcome {
                steps: ran_steps,
                active,
                time: final_time,
                elapsed: entelechy_kernel::clock::since(began),
                stopped,
                until_value,
                last: last_report.expect("steps >= 1"),
            })
        })();

        for pin in &temporary_pins {
            self.unpin(pin);
        }
        result
    }
}

/// Why a [`Session::step_state`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepStop {
    /// Ran all requested `steps`.
    Steps,
    /// The `until` target's first scalar became non-zero.
    Until,
    /// The `until` target's first scalar became `NaN` or infinite.
    NonFinite,
    /// Reached a fixed point where no state, async run, or clock-reading
    /// node can change further.
    Settled,
}

impl StepStop {
    /// Wire name returned by a multi-step `evaluate`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Steps => "steps",
            Self::Until => "until",
            Self::NonFinite => "nonfinite",
            Self::Settled => "settled",
        }
    }
}

/// Outcome of stepping causal state across many ticks ([`Session::step_state`]).
#[derive(Clone, Debug)]
pub struct StepOutcome {
    /// How many ticks ran.
    pub steps: u64,
    /// How many ticks advanced at least one `<~` state port.
    pub active: u64,
    /// Causal time of the final tick that ran, in seconds.
    pub time: f64,
    /// Wall-clock duration spent stepping.
    pub elapsed: std::time::Duration,
    /// Why stepping stopped.
    pub stopped: StepStop,
    /// Value of `until`'s first scalar on the stopping tick, when `until`
    /// was given.
    pub until_value: Option<f64>,
    /// Summary of the final tick that ran.
    pub last: entelechy_graph::StateStep,
}

/// Why a [`Session::step_state`] could not complete.
#[derive(Debug)]
pub enum StepError {
    /// Invalid target, step count, or probe read failure.
    Message(String),
    /// Graph evaluation failed on `step` (1-based) under `context`.
    Evaluate {
        /// 1-based tick index that faulted.
        step: u64,
        /// Context of the faulting tick.
        context: Box<Context>,
        /// Underlying evaluation error.
        error: Box<EvaluateError>,
    },
}

struct FinishUsedKey {
    graph: Arc<Graph>,
    revision: u64,
    routes_few: bool,
    small_budget: u64,
    prepares_in_turns: bool,
    fusion: bool,
    shown_while_building: bool,
    in_flight: bool,
    window: [u32; 2],
    scale: u32,
    pins: Vec<entelechy_graph::NodeId>,
    handles: BTreeMap<String, Handle>,
    params: BTreeMap<String, Value>,
}

enum FinishWork {
    Main(Arc<entelechy_kernel::KernelVersion>),
    Ordered(Arc<entelechy_kernel::KernelVersion>),
}

struct InFlightGuard(Arc<AtomicUsize>);

impl InFlightGuard {
    fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn finish_each<T: Sync>(items: &[T], f: impl Fn(&T) + Sync) {
    #[cfg(feature = "documents")]
    {
        entelechy_documents::spread::map(items, f);
    }
    #[cfg(not(feature = "documents"))]
    for item in items {
        f(item);
    }
}

fn shown_kernels<'a>(
    graph: &Graph,
    devices: impl Iterator<Item = (&'a str, &'a str)>,
) -> BTreeSet<KernelId> {
    let mut presented: BTreeSet<String> = graph
        .outputs
        .iter()
        .take(1)
        .map(|(name, _)| name.clone())
        .collect();
    presented.extend(
        devices
            .filter(|(_, device)| crate::devices::every_frame(device))
            .map(|(output, _)| output.to_owned()),
    );
    let shown = graph.shown_only(&presented);
    let mut kernels: BTreeMap<&KernelId, bool> = BTreeMap::new();
    for node in &graph.nodes {
        *kernels.entry(&node.kernel).or_insert(true) &= shown.contains(&node.id);
    }
    kernels
        .into_iter()
        .filter(|(_, only)| *only)
        .map(|(id, _)| id.clone())
        .collect()
}

/// Kernel reference seen by [`graph_needs_compute_gpu`]: either a published
/// runtime [`entelechy_kernel::KernelVersion`] or a pre-publish bundled module
/// / native op.
pub(super) enum GateKernel<'a> {
    Native(entelechy_kernel::NativeOp),
    Borrowed(&'a entelechy_ir::Validated),
    Version(Arc<entelechy_kernel::KernelVersion>),
}

impl GateKernel<'_> {
    fn native(&self) -> Option<entelechy_kernel::NativeOp> {
        match self {
            Self::Native(op) => Some(*op),
            Self::Borrowed(_) => None,
            Self::Version(v) => v.native(),
        }
    }

    fn module(&self) -> Option<&entelechy_ir::Validated> {
        match self {
            Self::Native(_) => None,
            Self::Borrowed(m) => Some(m),
            Self::Version(v) => v.module(),
        }
    }
}

/// Conservative reference viewport (`960 x 540`) used when estimating the
/// domain of `window()`-sized shaders before a window opens.
const GATE_REF_WINDOW: [f32; 2] = [960.0, 540.0];
const GATE_FALLBACK_GRID_ELEMENTS: u64 = 960 * 540;
const GATE_FALLBACK_ROWS_ELEMENTS: u64 = 4_096;
/// Summed per-element work threshold across distinct large-domain parallel
/// kernels before classifying a multi-pass scene as requiring a compute GPU.
const GATE_SUM_TYPICAL_LIMIT: u64 = 20_000;
/// Summed total element-operations across those same large-domain parallel
/// kernels, preventing small serial/control kernels from triggering the gate.
const GATE_SUM_PARALLEL_WORK_LIMIT: u64 = 64_000_000;
/// Single-kernel per-element work threshold for large-domain parallel shaders.
const GATE_SINGLE_TYPICAL_LIMIT: u64 = 6_000;

struct GateEnv<'a> {
    graph: &'a Graph,
    domains: BTreeMap<entelechy_graph::NodeId, entelechy_abi::Domain>,
    handles: &'a BTreeMap<String, Handle>,
    host: &'a entelechy_kernel::Host,
    overrides: &'a BTreeMap<String, Value>,
}

impl GateEnv<'_> {
    fn source_domain(
        &self,
        source: &entelechy_graph::Source,
        depth: usize,
    ) -> Option<entelechy_abi::Domain> {
        if depth > 16 {
            return None;
        }
        match source {
            entelechy_graph::Source::Node { node, .. } => self.domains.get(node).copied(),
            entelechy_graph::Source::External(name) => {
                if let Some(&handle) = self.handles.get(name) {
                    self.host.domain(handle).ok()
                } else if let Some((_, fb)) = self.graph.fallbacks.iter().find(|(n, _)| n == name) {
                    self.source_domain(fb, depth + 1)
                } else {
                    None
                }
            }
        }
    }

    fn binding_domain(&self, binding: &entelechy_graph::Binding) -> Option<entelechy_abi::Domain> {
        match binding {
            entelechy_graph::Binding::Now(source) => self.source_domain(source, 0),
            entelechy_graph::Binding::Previous {
                initial, source, ..
            } => self
                .source_domain(initial, 0)
                .or_else(|| self.source_domain(source, 0)),
        }
    }

    fn resolve_spec(
        &self,
        spec: &entelechy_graph::DomainSpec,
        node: &entelechy_graph::Node,
        manifest: Option<&entelechy_ir::Manifest>,
    ) -> Option<entelechy_abi::Domain> {
        match spec {
            entelechy_graph::DomainSpec::Literal(domain) => Some(*domain),
            entelechy_graph::DomainSpec::Expr(expr) => {
                let port = |name: &str| node.inputs.get(name).and_then(|b| self.binding_domain(b));
                let graph_param = |name: &str| {
                    self.overrides.get(name).cloned().or_else(|| {
                        self.graph
                            .params
                            .iter()
                            .find(|p| p.name == name)
                            .map(|p| p.default.clone())
                    })
                };
                let param = |name: &str| match node.params.get(name) {
                    Some(entelechy_graph::ParamValue::Literal(v)) => Some(v.clone()),
                    Some(entelechy_graph::ParamValue::Graph(g)) => graph_param(g),
                    None => graph_param(name).or_else(|| {
                        manifest.and_then(|m| {
                            m.params
                                .iter()
                                .find(|p| p.name == name)
                                .map(|p| p.default.clone())
                        })
                    }),
                };
                let context = |name: &str| match name {
                    "window" => Some(Value::Vec2(GATE_REF_WINDOW)),
                    "scale" => Some(Value::Float(1.0)),
                    _ => None,
                };
                let element = |_: &str, _: u32| None;
                if let Ok(resolved) = expr.resolve(&port, &param, &context, &element) {
                    return Some(resolved);
                }
                // Fall back to the static upper clamp of an indirect rows expression
                // when the runtime `value(...)` count is unknown before Frame 1.
                expr.indirect_rows_spec()
                    .and_then(|indirect| indirect.max_expr)
                    .and_then(|max_expr| max_expr.resolve(&port, &param, &context, &element).ok())
            }
        }
    }
}

fn gate_fallback_elements(shape: Option<entelechy_abi::Shape>) -> u64 {
    match shape {
        Some(entelechy_abi::Shape::Grid) => GATE_FALLBACK_GRID_ELEMENTS,
        Some(entelechy_abi::Shape::Rows) => GATE_FALLBACK_ROWS_ELEMENTS,
        Some(entelechy_abi::Shape::Volume) => 64 * 64 * 64,
        None => 1,
    }
}

/// Single-owner compute-GPU gate shared by live document sessions and bundled
/// `.entc` sessions: classifies whether the reached subgraph needs a compute
/// GPU (`wgpu`) based on hardware ray tracing, `Volume` fields, `Group`
/// workgroups, large multi-pass native rasterization, or heavy parallel shader
/// work scaled by each node's resolved domain extent.
pub(super) fn graph_needs_compute_gpu<'a>(
    graph: &Graph,
    pins: &[entelechy_graph::NodeId],
    handles: &BTreeMap<String, Handle>,
    host: &entelechy_kernel::Host,
    overrides: &BTreeMap<String, Value>,
    resolve: impl Fn(&KernelId) -> Option<GateKernel<'a>>,
) -> bool {
    let output_seeds = graph.outputs.iter().filter_map(|(_, source)| match source {
        entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
        entelechy_graph::Source::External(_) => None,
    });
    let fallback_seeds = graph
        .fallbacks
        .iter()
        .filter(|(name, _)| !handles.contains_key(name))
        .filter_map(|(_, source)| match source {
            entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
            entelechy_graph::Source::External(_) => None,
        });
    let reached = graph.read_through(
        pins.iter()
            .cloned()
            .chain(output_seeds)
            .chain(fallback_seeds),
    );
    let order = graph
        .order()
        .unwrap_or_else(|_| (0..graph.nodes.len()).collect());

    let mut env = GateEnv {
        graph,
        domains: BTreeMap::new(),
        handles,
        host,
        overrides,
    };
    let mut parallel_kernels: BTreeMap<KernelId, (u64, u64)> = BTreeMap::new();
    let mut has_native_raster = false;
    let mut has_non_map = false;

    for at in order {
        let node = &graph.nodes[at];
        if !reached.contains(&node.id) {
            continue;
        }
        let Some(kernel) = resolve(&node.kernel) else {
            continue;
        };
        if let Some(op) = kernel.native() {
            if matches!(
                op,
                entelechy_kernel::NativeOp::Trace | entelechy_kernel::NativeOp::TraceInstances
            ) {
                return true;
            }
            has_native_raster = true;
            let native_domain = node
                .domain
                .as_ref()
                .and_then(|spec| env.resolve_spec(spec, node, None))
                .or_else(|| {
                    ["canvas", "surface"]
                        .into_iter()
                        .find_map(|port| node.inputs.get(port))
                        .and_then(|b| env.binding_domain(b))
                });
            if let Some(d) = native_domain {
                env.domains.insert(node.id.clone(), d);
            }
            continue;
        }
        let Some(module) = kernel.module() else {
            continue;
        };
        let manifest = &module.manifest;
        if matches!(manifest.mode, entelechy_ir::Mode::Group { .. }) {
            return true;
        }
        if !matches!(
            manifest.mode,
            entelechy_ir::Mode::Map | entelechy_ir::Mode::Scan
        ) {
            has_non_map = true;
        }
        if manifest
            .inputs
            .iter()
            .chain(&manifest.outputs)
            .any(|port| port.shape() == entelechy_abi::Shape::Volume)
        {
            return true;
        }

        let first_input_domain = manifest
            .inputs
            .first()
            .and_then(|p| node.inputs.get(&p.name))
            .or_else(|| node.inputs.values().next())
            .and_then(|b| env.binding_domain(b));

        let output_domain = match manifest.mode {
            entelechy_ir::Mode::Reduce => Some(entelechy_abi::Domain::Rows(1)),
            entelechy_ir::Mode::Scatter { base, .. } => node
                .domain
                .as_ref()
                .and_then(|spec| env.resolve_spec(spec, node, Some(manifest)))
                .or_else(|| {
                    manifest
                        .inputs
                        .get(base as usize)
                        .and_then(|p| node.inputs.get(&p.name))
                        .and_then(|b| env.binding_domain(b))
                }),
            _ => node
                .domain
                .as_ref()
                .and_then(|spec| env.resolve_spec(spec, node, Some(manifest)))
                .or(first_input_domain),
        };
        if let Some(d) = output_domain {
            env.domains.insert(node.id.clone(), d);
        }

        let run_elements = match manifest.mode {
            entelechy_ir::Mode::Reduce | entelechy_ir::Mode::Scatter { .. } => first_input_domain
                .map(|d| d.count() as u64)
                .unwrap_or_else(|| {
                    gate_fallback_elements(manifest.inputs.first().map(|p| p.shape()))
                }),
            _ => output_domain.map(|d| d.count() as u64).unwrap_or_else(|| {
                gate_fallback_elements(
                    manifest
                        .outputs
                        .first()
                        .or_else(|| manifest.inputs.first())
                        .map(|p| p.shape()),
                )
            }),
        };

        let typ = module.typical_work();
        let node_work = run_elements.saturating_mul(typ);
        if run_elements > entelechy_kernel::FEW_ELEMENTS
            && typ > GATE_SINGLE_TYPICAL_LIMIT
            && node_work > entelechy_kernel::HOST_BOUND_WORK
        {
            return true;
        }
        let entry = parallel_kernels
            .entry(manifest.id.clone())
            .or_insert((typ, 0u64));
        entry.1 = entry.1.max(run_elements);
    }

    let mut sum_typical = 0u64;
    let mut sum_parallel_work = 0u64;
    for (typ, max_elements) in parallel_kernels.values().copied() {
        let work = max_elements.saturating_mul(typ);
        if max_elements > entelechy_kernel::FEW_ELEMENTS && work > entelechy_kernel::DEFAULT_SMALL {
            sum_typical = sum_typical.saturating_add(typ);
            sum_parallel_work = sum_parallel_work.saturating_add(work);
        }
    }
    (sum_typical > GATE_SUM_TYPICAL_LIMIT && sum_parallel_work > GATE_SUM_PARALLEL_WORK_LIMIT)
        || (has_native_raster && (reached.len() > 24 || has_non_map))
}
