//! The session: its runtime, evaluator and backing scene (either live
//! source documents or a compiled [`crate::bundle::Bundle`]).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
#[cfg(feature = "documents")]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

#[cfg(feature = "documents")]
use entelechy_documents::{Event, inputs, kernels, scene, writes};
use entelechy_graph::{EvaluateError, Evaluator, Graph, Report};
use entelechy_kernel::{Context, Handle, KernelId, Runtime, Value};

use crate::SessionError;

mod audio;
mod backends;
#[cfg(feature = "documents")]
mod bake;
mod bundled;
#[cfg(feature = "documents")]
mod compose;
mod evaluate;
mod finish;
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
mod step;
#[cfg(feature = "documents")]
mod time;

pub(super) use backends::BEST;
pub(super) use finish::{FinishUsedKey, GateKernel, TURN, graph_needs_compute_gpu};
pub use step::{StepError, StepOutcome, StepStop};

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
        }
    }

    /// Releases every Host handle retained by this parked world's backing
    /// inputs and warm evaluator cache.
    pub(crate) fn release_handles(mut self, runtime: &mut Runtime) {
        for handle in self.backing.handles().values().copied() {
            let _ = runtime.release(handle);
        }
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
    pub(super) used: BTreeMap<KernelId, entelechy_kernel::Generation>,
    /// The `few`-only and `small`-budget Kernels finished ahead on the ordered
    /// backend, by the version last seen ([`Session::finish_used`]).
    pub(super) used_ordered: BTreeMap<KernelId, entelechy_kernel::Generation>,
    /// Last inputs observed by [`Session::finish_used`]; when every field
    /// matches and no background finish thread is in flight, steady-state
    /// frames skip graph reachability, `runs_off_device`, and `shown_only`
    /// scans.
    pub(super) finish_used_key: Option<FinishUsedKey>,
    /// Active background `"entelechy-finish"` worker threads still building
    /// `shown_while_building` Kernels.
    pub(super) in_flight_finishes: Arc<AtomicUsize>,
    /// The headless window: size in pixels and scale factor.
    pub(super) window: Option<([f32; 2], f32)>,
    /// The names asked to stay materialized ([`Session::pin`]), resolved
    /// against the running graph before each evaluation.
    pub(super) pins: Vec<entelechy_graph::NodeId>,
    /// Last graph [`Session::repin`] applied pins for; invalidated on pin
    /// changes, scene overrides, audio-offload transitions, or graph swaps.
    pub(super) repin_at: Option<Arc<Graph>>,
    /// Each clocked frame's nodes' runs, until the device tells the frame.
    pub(super) node_clock: crate::clocked::NodeClock,
    /// The clipboard: the session's own, or the system's given.
    pub(super) board: crate::clipboard::Board,
    /// The Kernels an input `= progress` reads: the session's own, or
    /// another's given.
    pub(super) watched: crate::preparing::Watched,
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
    pub(super) shown_while_building: bool,
    /// The Kernels handed to threads of their own to be built there
    /// ([`Session::finish_used`]).
    pub(super) handed: BTreeSet<KernelId>,
    /// Kernels queued to finish in turns where no thread can start (a page),
    /// and how many at the front have already been warmed ahead.
    pub(super) finishing: VecDeque<Arc<entelechy_kernel::KernelVersion>>,
    /// `few`-only Kernels queued to finish on the ordered backend in turns
    /// without touching device pipelines or device progress.
    pub(super) finishing_ordered: VecDeque<Arc<entelechy_kernel::KernelVersion>>,
    pub(super) warmed: usize,
    /// Active audio-offload pair `(original_graph, main_graph)`: while
    /// `original_graph` matches the running scene's `Arc<Graph>`, frame
    /// evaluation runs `main_graph` and skips the audio-private cone owned by
    /// an external real-time sound worker.
    pub(super) audio_offload: Option<(Arc<Graph>, Arc<Graph>)>,
    /// One-frame-behind async GPU->Host fetches for device-resident audio
    /// boundary Fields (such as GPU-computed neural `loss`), avoiding
    /// synchronous pipeline stalls while keeping the 120 Hz SoundWorker live.
    pub(super) audio_boundary_fetches:
        BTreeMap<(entelechy_graph::NodeId, String), (Handle, entelechy_kernel::Fetch)>,
    /// Most recently landed Host copy of each device-resident audio boundary.
    pub(super) audio_boundary_cache:
        BTreeMap<(entelechy_graph::NodeId, String), entelechy_kernel::FieldData>,
    /// Monotonic counter incremented by [`Session::reset_state`] so an
    /// offloaded real-time sound worker resets its own state in lockstep.
    pub(super) state_epoch: u64,
    /// Committed frame counter for multiverse timelines (incremented on every
    /// successful evaluation or causal state step, reset on `reset_state`).
    pub(super) eval_frames: u64,
    /// Content-addressed multiverse DAG retaining zero-copy universe snapshots.
    pub(super) multiverse: crate::multiverse::Multiverse,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.multiverse_clear();
    }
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
    /// Candidate documents retained in memory after a refused `compose` until
    /// accepted, cleared, or replaced by another refusal.
    pub(super) compose_draft: Option<ComposeDraft>,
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

    pub(super) fn is_presented(&self, output: &str) -> bool {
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

    pub(super) fn presented_output(&self, device: &str) -> Option<&str> {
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

    /// Forgets committed state; `<~` bindings restart from their initial
    /// sources on the next evaluation.
    pub fn reset_state(&mut self) {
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

    /// Shared handle to the currently loaded graph, for identity checks.
    pub fn shared_graph(&self) -> Option<Arc<Graph>> {
        self.world.backing.shared_graph().cloned()
    }

    /// Whether at least one evaluation or warp tick has succeeded since the
    /// scene opened or state was last reset.
    pub fn has_evaluated(&self) -> bool {
        self.has_evaluated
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
}
