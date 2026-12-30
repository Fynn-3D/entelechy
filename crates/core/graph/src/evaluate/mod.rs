//! Cached, dirty-tracked evaluation of a graph, with state committed
//! between evaluations and pointwise chains fused.
//!
//! A frame runs what something reads ([`Graph::read_through`]): the
//! outputs, the state, the pinned nodes and what they read; a trial runs
//! every node.
//!
//! A node's outputs are reused while its Kernel generation, parameters,
//! domain, context and upstream results are unchanged. A node that runs
//! again and gives outputs equal word for word to its last keeps its
//! last, so what reads them is reused too, and state at a fixed point does
//! not advance: Fields in Host memory are compared there, and Fields on a
//! device on it when the node ran for its state alone. `<~` bindings read
//! the state committed by the previous successful evaluation; an
//! evaluation commits atomically at its end, and a failed one commits
//! nothing.
//!
//! Outputs made once, a settled node's read only by settled nodes, are let
//! go cold once their readers hold what they made of them: their key and
//! epoch stay, a frame passes them by while the key is unchanged, and a
//! reader that runs has them made again first.
//!
//! Fusion inlines a producer into its one consumer when its single output
//! is read only through `sample`, over the same domain, and it is not a
//! graph output, state source or pinned node. The group executes as one
//! Kernel and one cache unit; pin a node to observe it.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use entelechy_abi::{Capability, Context, Domain, FieldData, Handle, Invocation, Type, Value};
use entelechy_kernel::{
    ExecutionError, Generation, HostError, KernelId, KernelVersion, PrepareError, Run, Runtime,
    Ticket,
};

use crate::domain::VALUE_MAX_ELEMENTS;
use crate::{
    AsGraph, Awake, Binding, DomainExpr, DomainSpec, Graph, GraphError, Node, NodeId, ParamValue,
    Source,
};

mod bind;
mod compiled;
mod error;
mod frames;
mod layout;
mod ledger;
mod off_device;
mod plan;
mod recall;
mod report;
mod state;
mod store;

use bind::Bind;
pub use bind::{Bound, binding_fault, borrowed_domain, type_fault};
use compiled::{CompiledPlan, CompiledSource, GroupBind};
pub use error::EvaluateError;
use layout::{Frame, Layout, LayoutFor, MadeOnce};
use ledger::Room;
pub use off_device::OffDevice;
pub use plan::AheadGroup;
#[cfg(feature = "specialize")]
pub use plan::specialize_graph_for_bundle;
use plan::{graph_param, suggest};
pub use report::{
    Fusions, Held, Holding, Migrated, Placed, PlanEntry, Refused, Report, Reset, Reused, StateStep,
};
use store::{Rest, field_bytes, outputs_bytes, same_words};

/// Which nodes an evaluation runs.
#[derive(Clone, Copy)]
enum Demand<'a> {
    /// Every node: a trial, proving every node of a scene before it lands.
    Every,
    /// A frame: what something reads ([`Graph::read_through`]), with the
    /// nodes pinned to be read.
    Frame,
    /// State producers, `demand`, and what they read, skipping unasked
    /// graph outputs (`warp`).
    State(&'a BTreeSet<NodeId>),
    /// These, what they read, state producers and outputs never produced.
    For(&'a BTreeSet<NodeId>),
    /// Only what these read, for a trial reporting no output.
    Read(&'a BTreeSet<NodeId>),
    /// `target` and any uncached, cold, or explicitly-refreshed upstream
    /// nodes, for a pure non-committing read trial that preserves every
    /// already-cached upstream node (including committed state producers).
    Materialize {
        target: &'a NodeId,
        refresh: &'a BTreeSet<NodeId>,
    },
}

enum Evaluated {
    None,
    Frame(Box<Report>),
    State(StateStep),
}

/// The report of an evaluation that reports a full frame.
fn reported(outcome: Evaluated) -> Result<Report, EvaluateError> {
    match outcome {
        Evaluated::Frame(report) => Ok(*report),
        Evaluated::None | Evaluated::State(_) => Err(EvaluateError::Graph(GraphError::NoOutput)),
    }
}

/// The report of a headless causal state step ([`Evaluator::evaluate_state`]).
fn state_reported(outcome: Evaluated) -> Result<StateStep, EvaluateError> {
    match outcome {
        Evaluated::State(report) => Ok(report),
        Evaluated::None | Evaluated::Frame(_) => Err(EvaluateError::Graph(GraphError::NoOutput)),
    }
}

/// A state port an evaluation changed before its nodes ran, with what was
/// committed, kept until the commit so a failure can put it back.
struct Replaced {
    key: (NodeId, String),
    /// What was committed there; `None` when a restore installed the port.
    previous: Option<Handle>,
}

#[derive(Clone, Debug, PartialEq)]
enum InputKey {
    External(Handle),
    Node(NodeId, usize, u64),
    /// A committed value or an initial value, identified by handle.
    State(Handle),
}

#[derive(Clone, Debug, PartialEq)]
struct CacheKey {
    generation: Generation,
    params: Vec<Value>,
    inputs: Vec<InputKey>,
    domain: Domain,
    /// Present only for Kernels that read the clock: the time's whole
    /// bits with the rate's.
    time: Option<u64>,
    /// Present only for Kernels that read input.
    input: Option<u64>,
}

impl CacheKey {
    /// Whether this key differs from `last` in the state it reads alone:
    /// the node runs again for nothing but committed state.
    fn moved_by_state_alone(&self, last: &CacheKey) -> bool {
        self.generation == last.generation
            && self.params == last.params
            && self.domain == last.domain
            && self.time == last.time
            && self.input == last.input
            && self.inputs.len() == last.inputs.len()
            && self.inputs.iter().zip(&last.inputs).all(|(now, was)| {
                now == was || matches!((now, was), (InputKey::State(_), InputKey::State(_)))
            })
    }
}

#[derive(Clone, Debug)]
struct Cached {
    key: CacheKey,
    outputs: Vec<Handle>,
    output_names: Arc<Vec<String>>,
    epoch: u64,
}

/// What a fused version is made of: the nodes inlined into it, at their
/// generations, and the producers whose extent it reads from params.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Members {
    parts: Vec<(NodeId, Generation)>,
    counted: Vec<NodeId>,
    links: Vec<Link>,
}

/// One fusion in a group: the producer inlined, the pairs of the
/// consumer's input it fed and the producer's output that fed it, and the
/// stencil halo radius (`0` for pointwise / indexed, `1..=2` for tiled stencil).
type Link = (NodeId, Vec<(u32, u32)>, u32);

/// A fused version kept while its constituents are unchanged.
struct Fused {
    members: Members,
    version: Arc<KernelVersion>,
}

/// A fused version the runtime is still preparing; until it arrives the
/// group's nodes execute separately.
struct Pending {
    members: Members,
    ticket: Ticket,
}

/// An `async` node's run off the frame, with the cache key it lands under.
struct Running {
    run: Run,
    key: CacheKey,
    output_names: Arc<Vec<String>>,
}

impl Evaluator {
    /// The epoch of `id`'s outputs, cached or let go cold.
    fn output_epoch(&self, id: &NodeId) -> Option<u64> {
        self.ledger
            .entry(id)
            .map(|cached| cached.epoch)
            .or_else(|| self.ledger.cold(id).map(|cold| cold.epoch))
    }
}

/// What a frame of the graph left that the next may lean on: its plan's
/// layout, the ledger as the frame left it, the parameters and Fields it was
/// given, and which groups' entries are as their keys were found. A group
/// that does not move ([`Layout::moving`]) and none of whose reads changed
/// is passed by unbound while all of it holds: its key is made of its
/// Kernel's version, its parameters, the Fields and outputs it reads and
/// the extent they give it, none of which has changed.
struct Quiet {
    layout: Arc<Layout>,
    ledger: u64,
    params: BTreeMap<String, Value>,
    externals: BTreeMap<String, Handle>,
    steady: Vec<bool>,
}

/// What a frame reads, with the pins and the nodes asleep it was found
/// under.
struct FrameReach {
    pins: BTreeSet<NodeId>,
    asleep: BTreeSet<NodeId>,
    read: Arc<BTreeSet<NodeId>>,
}

/// What a headless state step reads, with the demanded nodes and asleep
/// nodes it was found under.
struct StateReach {
    demand: BTreeSet<NodeId>,
    asleep: BTreeSet<NodeId>,
    read: Arc<BTreeSet<NodeId>>,
}

/// What a frame evaluates: the graph, its plan, and what it is given.
struct Scene<'a> {
    graph: &'a Graph,
    groups: &'a [Group],
    external_handles: Vec<Option<Handle>>,
    context: &'a Context,
    params: &'a BTreeMap<String, Value>,
    overridden_params: Vec<Option<&'a Value>>,
}

/// The names of what a group's Kernel outputs.
fn output_names(group: &Group) -> Arc<Vec<String>> {
    Arc::clone(group.names.get_or_init(|| {
        Arc::new(
            group
                .version
                .manifest()
                .outputs
                .iter()
                .map(|port| port.name.clone())
                .collect(),
        )
    }))
}

/// One executing unit: a node, a node with producers inlined, or a run
/// of the same node placed several times over its own output.
#[derive(Clone)]
struct Group {
    node: Node,
    version: Arc<KernelVersion>,
    parts: Vec<(NodeId, Generation)>,
    absorbed: Vec<NodeId>,
    /// The producers no longer stored for it, whose count or size it reads
    /// from params instead.
    counted: Vec<NodeId>,
    /// The producers it alone reads that run on their own, and why.
    apart: Vec<(NodeId, String)>,
    /// Each producer inlined and the ports it fed, in the order fused.
    links: Vec<Link>,
    /// How many times the Kernel runs, each feeding `chain` from the one
    /// before: 1, or N for `times = N` over the node's own output.
    repeat: u32,
    /// The `carry port <- output` pair a repeated run feeds itself by.
    chain: Option<(usize, usize)>,
    /// While the plan is made, the fused module of the producers inlined
    /// so far; prepared once the group is known to execute.
    fused: Option<Arc<entelechy_ir::Validated>>,
    /// Its outputs' names, found when first asked, once the plan is made.
    names: std::sync::OnceLock<Arc<Vec<String>>>,
}

impl Group {
    /// The manifest of what the group computes: its fused module's, else
    /// its version's.
    fn manifest(&self) -> &entelechy_kernel::Manifest {
        self.fused
            .as_ref()
            .map_or_else(|| self.version.manifest(), |module| &module.manifest)
    }

    /// The IR of what the group computes, when it has one.
    fn module(&self) -> Option<&entelechy_ir::Validated> {
        self.fused.as_deref().or_else(|| self.version.module())
    }

    /// What its fused version is made of.
    fn members(&self) -> Members {
        Members {
            parts: self.parts.clone(),
            counted: self.counted.clone(),
            links: self.links.clone(),
        }
    }
}

/// Evaluates graphs and owns the cached node outputs and committed state.
#[derive(Default)]
pub struct Evaluator {
    /// Cached outputs, committed state and their release counts.
    ledger: ledger::Ledger,
    epoch: u64,
    fusion: bool,
    pinned: BTreeSet<NodeId>,
    fused: BTreeMap<NodeId, Fused>,
    /// Literal-selector specialized Kernel versions shared across nodes with
    /// matching `(KernelId, Generation, fixed selector params)`.
    #[cfg(feature = "specialize")]
    specialized: BTreeMap<plan::SpecKey, Arc<KernelVersion>>,
    /// Literal-selector specialization attempts that did not shrink enough to
    /// justify a dedicated pipeline, remembered per generation.
    #[cfg(feature = "specialize")]
    specialized_declined: BTreeSet<plan::SpecKey>,
    /// Groups fusion declined, by consumer, at their generations, with
    /// why; retried when one changes.
    declined: BTreeMap<NodeId, (Members, String)>,
    /// Groups a backend refused fused, kept until a report carries them.
    refused: Vec<Refused>,
    pending: BTreeMap<NodeId, Pending>,
    /// The last graph planned and its order. A plan is kept for this
    /// graph only: a changed graph forgets it.
    shape: Option<(Arc<Graph>, Arc<Vec<usize>>)>,
    /// The last plan and what it was made from, besides the graph.
    last_plan: Option<(plan::PlanKey, Arc<Vec<Group>>)>,
    /// The last plan and its inputs besides the graph ([`plan::PlanInputs`]).
    planned_from: Option<(plan::PlanInputs, Arc<Vec<Group>>)>,
    /// The ports holding state in the graph in `shape`, with the nodes and
    /// ports they hold.
    state_ports: Option<Vec<((NodeId, String), String)>>,
    /// The ports holding state in the graph in `shape`, in binding order.
    state_keys: Option<Vec<(NodeId, String)>>,
    /// Indices of nodes in the graph in `shape` that declare `awake` conditions.
    awake_nodes: Option<Vec<usize>>,
    /// The state reads of the last plan reconciled.
    state_reads: Option<(Arc<Vec<Group>>, Arc<state::StateReads>)>,
    /// What a frame of the graph in `shape` reads, and the pins and the
    /// nodes asleep it was found under.
    frame_needed: Option<FrameReach>,
    /// What a headless state step of the graph in `shape` reads, kept so
    /// repeated `warp` ticks share one [`Layout`] and [`Quiet`] state.
    state_needed: Option<StateReach>,
    /// Graph output names read directly in Host memory by the caller (e.g.
    /// `to protocol`, `to stage`, `to clipboard`, `to sound`): their modest
    /// pure host-input producers prefer the ordered (CPU/JIT) backend to avoid
    /// a synchronous GPU flush and download.
    host_outputs: BTreeSet<String>,
    /// The layout of the last plan run, with the plan and the reach it
    /// was found for.
    layout: Option<LayoutFor>,
    /// What the last frame left for the next to lean on.
    quiet: Option<Quiet>,
    /// Whether what left the graph in `shape` is let go: nodes leave only
    /// with a changed graph, and a pin, a restore or a reset may leave
    /// something to let go.
    pruned: bool,
    running: BTreeMap<NodeId, Running>,
    /// State an evaluation replaced before its nodes ran (a migration, a
    /// restart), held until the commit or put back on failure.
    replaced: Vec<Replaced>,
    /// Whether the running evaluation is a restore's trial, which commits
    /// nothing ([`Evaluator::restore`]).
    trial: bool,
    /// Nodes running for their state alone whose Fields on a device were
    /// found changed; see [`Rest`].
    rest: crate::hash::QuickMap<NodeId, Rest>,
    /// Runs remembered frame by frame; see [`recall`].
    recalled: recall::Recalled,
    /// Whether a frame commits without waiting for its device; see
    /// [`frames`].
    overlap: bool,
    /// The frame committed and not yet confirmed.
    unconfirmed: Option<frames::Unconfirmed>,
    /// Frames answered as committed and taken back since last asked; see
    /// [`Evaluator::take_taken_back`].
    taken_back: u64,
    /// The outputs a caller reads once their frame is confirmed; see
    /// [`Evaluator::await_outputs`].
    awaited: Vec<String>,
    /// Those outputs as the frame last confirmed left them.
    confirmed: Vec<(String, Handle)>,
    /// Small nodes this evaluation found unchanged; see
    /// [`Evaluator::weigh_alike`].
    alike: Vec<NodeId>,
    /// Moving-input state nodes found unchanged on the previous evaluation,
    /// checked on the next evaluation to see whether any `<~` reader was
    /// actually spared ([`Evaluator::weigh_alike`]).
    alike_state: Vec<NodeId>,
    /// The plan last asked which of its nodes' outputs are made once, and
    /// those nodes with their readers ([`made_once`]).
    made_once: Option<(Arc<Vec<Group>>, Vec<MadeOnce>)>,
    /// How many frames in a row each node's outputs came out new.
    changing: crate::hash::QuickMap<NodeId, u32>,
    /// Executing nodes whose last run was routed off the main device.
    routed: crate::hash::QuickSet<NodeId>,
    /// The last shared graph that read a fallback, the externals it was
    /// given none for, and the graph with their fallbacks written in
    /// ([`Evaluator::with_fallbacks`]).
    fallen: Option<Fallen>,
    /// Reusable cache of prepared VJP, adder, and helper Kernels shared by
    /// in-graph `grad` nodes and [`crate::adjoint::differentiate_graph`].
    adjoint_cache: crate::adjoint::AdjointCache,
    /// Last expanded graph for a graph containing `.esn` `grad` nodes,
    /// invalidated automatically when the graph identity or any watched
    /// upstream Kernel generation changes.
    expanded_adjoint: Option<ExpandedAdjointCache>,
    /// Whether the most recent committed evaluation was a headless state step
    /// ([`Evaluator::evaluate_state`]) that skipped stateless outputs and
    /// non-state nodes. Cleared by any full frame evaluation, reset, or
    /// state replacement.
    deferred_after_state: bool,
}

struct ExpandedAdjointCache {
    source: Option<Arc<Graph>>,
    expanded: crate::adjoint::ExpandedAdjoints,
}

/// A shared graph, the names of the externals whose fallbacks are in use,
/// and the graph with them written in.
type Fallen = (Arc<Graph>, Vec<String>, Arc<Graph>);

/// The frames in a row a node's outputs must come out new for a frame to
/// let them go cold once their last reader has run. The next frame makes
/// them anew whatever it finds, so holding them from frame to frame keeps
/// memory nothing reads again; let go as soon as read, their memory serves
/// what runs after them. A node whose outputs come out the same on some
/// frames keeps them, for they spare what reads them then (and a frame
/// at the same time as the last runs nothing).
const CHILL_STREAK: u32 = 8;

/// The frames between two that keep a node's new outputs to compare the
/// next ones with ([`lets_go`]).
const CHILL_CHECK: u32 = 32;

/// Whether node `id`, whose outputs came out new `run` frames in a row,
/// lets them go cold once their last reader has run. Let go, the next
/// frame has nothing to compare its outputs with and finds them new, so
/// the run would never end: one frame in [`CHILL_CHECK`] keeps them, and
/// the next finds whether they settled. Outputs that settle are found so
/// within that many frames, and kept from then on. Which frame is the
/// node's own, so nodes that began changing together keep theirs on
/// different frames, and no frame holds them all at once.
fn lets_go(id: &NodeId, run: u32) -> bool {
    let own =
        id.0.bytes()
            .fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(u32::from(b)));
    run >= CHILL_STREAK && run.wrapping_add(own) % CHILL_CHECK != 0
}

impl fmt::Debug for Evaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Evaluator")
            .field("cached", &self.ledger.sizes().0)
            .field("committed", &self.ledger.sizes().1)
            .field("fusion", &self.fusion)
            .finish()
    }
}

impl Evaluator {
    /// An evaluator with an empty cache, no state, and fusion enabled.
    pub fn new() -> Self {
        Self {
            fusion: true,
            recalled: recall::Recalled::default(),
            ..Self::default()
        }
    }

    /// Enables or disables fusion for later evaluations.
    pub fn set_fusion(&mut self, enabled: bool) {
        self.fusion = enabled;
    }

    /// Whether fusion is enabled.
    pub fn fusion(&self) -> bool {
        self.fusion
    }

    /// Keeps a node materialized so its image can be observed. Pinning a
    /// node already pinned changes nothing, and asks for no sweep of the
    /// ledger: a session pins the same nodes before every frame.
    pub fn pin(&mut self, node: NodeId) {
        if self.pinned.insert(node) {
            self.pruned = false;
        }
    }

    /// The nodes kept materialized.
    pub fn pins(&self) -> &BTreeSet<NodeId> {
        &self.pinned
    }

    /// Declares graph output names read directly in Host memory by the caller
    /// (such as non-picture Host devices `to protocol`, `to stage`,
    /// `to clipboard`, `to sound`, or `to pointer_tip`). Modest pure
    /// host-input producers of these outputs execute on the ordered (CPU/JIT)
    /// backend when available, avoiding a mid-frame GPU drain and download.
    pub fn set_host_outputs(&mut self, outputs: BTreeSet<String>) {
        if self.host_outputs != outputs {
            self.host_outputs = outputs;
            self.layout = None;
        }
    }

    /// The node `node` runs fused into, when the plan has folded it into
    /// its reader: it then keeps no output of its own until pinned.
    pub fn fused_into(&self, node: &NodeId) -> Option<&NodeId> {
        self.fused
            .iter()
            .find(|(consumer, fused)| {
                *consumer != node && fused.members.parts.iter().any(|(part, _)| part == node)
            })
            .map(|(consumer, _)| consumer)
    }

    /// The nodes run fused into `consumer`, itself left out, in their
    /// order: a fault said of `consumer` may be any of theirs.
    pub fn fused_parts(&self, consumer: &NodeId) -> Vec<NodeId> {
        self.fused
            .iter()
            .filter(|(fused_into, _)| *fused_into == consumer)
            .flat_map(|(_, fused)| fused.members.parts.iter().map(|(part, _)| part))
            .filter(|part| *part != consumer)
            .cloned()
            .collect()
    }

    /// Lets fusion have `node` back.
    pub fn unpin(&mut self, node: &NodeId) {
        if self.pinned.remove(node) {
            self.pruned = false;
        }
    }

    /// Releases every cached image and all committed state.
    pub fn clear(&mut self, runtime: &mut Runtime) {
        self.pruned = false;
        self.deferred_after_state = false;
        // What only remembered runs hold goes first; the rest below.
        self.forget_runs(runtime);
        let mut released = BTreeSet::new();
        self.drop_in_flight(&mut released, runtime);
        let (cache, committed) = self.ledger.take_all();
        self.fused.clear();
        #[cfg(feature = "specialize")]
        {
            self.specialized.clear();
            self.specialized_declined.clear();
        }
        self.routed.clear();
        self.alike.clear();
        self.alike_state.clear();
        for (_, pending) in std::mem::take(&mut self.pending) {
            runtime.discard(pending.ticket);
        }
        for (_, running) in std::mem::take(&mut self.running) {
            runtime.discard_run(running.run);
        }
        for cached in cache.into_values() {
            for output in cached.outputs {
                if released.insert(output) {
                    release(runtime, output);
                }
            }
        }
        for handle in committed.into_values() {
            if released.insert(handle) {
                release(runtime, handle);
            }
        }
    }

    /// Releases every cached intermediate node output while preserving all
    /// committed `<~` state, compiled/fused plans, and pins.
    ///
    /// Used to place off-stage Multiverse workspaces into a low-VRAM dormant
    /// state while keeping instant zero-recompile resumption. Returns the
    /// number of unique Host/GPU Handles released.
    pub fn evict_outputs(&mut self, runtime: &mut Runtime) -> usize {
        self.pruned = false;
        self.alike.clear();
        self.alike_state.clear();
        self.adjoint_cache.clear();
        self.recover(runtime);
        let _ = self.confirm(runtime);
        self.forget_runs(runtime);
        let cache = self.ledger.take_cache();
        let mut released = BTreeSet::new();
        for cached in cache.into_values() {
            for output in cached.outputs {
                if !self.is_kept(output) && released.insert(output) {
                    release(runtime, output);
                }
            }
        }
        released.len()
    }

    /// Number of nodes currently holding cached output Fields in this evaluator.
    pub fn cached_output_nodes(&self) -> usize {
        self.ledger.sizes().0
    }

    /// Forgets committed state so `<~` bindings read their initial sources
    /// next evaluation. Cached outputs stay; runs off the frame are
    /// dropped, since they began from the forgotten state.
    pub fn reset_state(&mut self, runtime: &mut Runtime) {
        self.pruned = false;
        self.deferred_after_state = false;
        self.alike.clear();
        self.alike_state.clear();
        self.recover(runtime);
        // A frame in flight that failed leaves the state it began from,
        // which is forgotten here all the same.
        let _ = self.confirm(runtime);
        for (_, running) in std::mem::take(&mut self.running) {
            runtime.discard_run(running.run);
        }
        let ports: Vec<(NodeId, String)> = self
            .ledger
            .committed_ports()
            .map(|(key, _)| key.clone())
            .collect();
        for key in ports {
            self.forget_state(&key, runtime);
        }
    }

    /// Every Field the evaluator holds and for what: a node's cached
    /// output, a port's committed state, or the state the frame in flight
    /// replaced, held to be put back. A Field may be held more than once.
    pub fn holdings(&self) -> Vec<Holding> {
        let mut holdings = Vec::new();
        for node in self.ledger.cached_nodes() {
            if let Some(cached) = self.ledger.entry(node) {
                for (port, handle) in cached.output_names.iter().zip(&cached.outputs) {
                    holdings.push(Holding {
                        node: node.clone(),
                        port: port.clone(),
                        handle: *handle,
                        held: Held::Output,
                    });
                }
            }
        }
        for ((node, port), handle) in self.ledger.committed_ports() {
            holdings.push(Holding {
                node: node.clone(),
                port: port.clone(),
                handle,
                held: Held::State,
            });
        }
        for ((node, port), handle) in self.held_back_ports() {
            holdings.push(Holding {
                node,
                port,
                handle,
                held: Held::Back,
            });
        }
        holdings
    }

    /// The cached image for a node's output port, if it was evaluated and
    /// materialized. Absorbed nodes have none; pin them to observe them.
    pub fn cached(&self, node: &NodeId, port: &str) -> Option<Handle> {
        if let Some(cached) = self.ledger.entry(node) {
            let index = cached.output_names.iter().position(|name| name == port)?;
            return Some(cached.outputs[index]);
        }
        if let Some(entry) = &self.expanded_adjoint
            && let Some((aliased_node, aliased_port)) = entry
                .expanded
                .port_aliases
                .get(&(node.clone(), port.to_owned()))
        {
            let cached = self.ledger.entry(aliased_node)?;
            let index = cached
                .output_names
                .iter()
                .position(|name| name == aliased_port)?;
            return Some(cached.outputs[index]);
        }
        None
    }

    /// Mutable access to the evaluator's reusable VJP pipeline cache.
    pub fn adjoint_cache_mut(&mut self) -> &mut crate::adjoint::AdjointCache {
        &mut self.adjoint_cache
    }

    /// Resolves a `grad` node's `(node, port)` to its expanded concrete
    /// `(node, port)` when active.
    pub fn resolve_port_alias(&self, node: &NodeId, port: &str) -> Option<(NodeId, String)> {
        self.expanded_adjoint
            .as_ref()?
            .expanded
            .port_aliases
            .get(&(node.clone(), port.to_owned()))
            .cloned()
    }

    /// Expands any aliased `grad` node ids in `ids` to also include their
    /// concrete backing nodes in the active expanded graph.
    pub(super) fn expand_aliased_nodes(
        &self,
        ids: impl IntoIterator<Item = NodeId>,
    ) -> BTreeSet<NodeId> {
        let mut out: BTreeSet<NodeId> = ids.into_iter().collect();
        if let Some(entry) = &self.expanded_adjoint {
            let mut extra = Vec::new();
            for ((orig, _), (target, _)) in &entry.expanded.port_aliases {
                if out.contains(orig) {
                    extra.push(target.clone());
                }
            }
            out.extend(extra);
        }
        out
    }

    /// Effective pinned set over the active expanded graph (including concrete
    /// backing nodes of pinned `grad` nodes).
    pub(super) fn effective_pinned(&self) -> BTreeSet<NodeId> {
        self.expand_aliased_nodes(self.pinned.iter().cloned())
    }

    /// Whether `id` is directly pinned or backs a pinned `grad` node.
    pub(super) fn is_effectively_pinned(&self, id: &NodeId) -> bool {
        if self.pinned.contains(id) {
            return true;
        }
        self.expanded_adjoint.as_ref().is_some_and(|entry| {
            entry
                .expanded
                .port_aliases
                .iter()
                .any(|((orig, _), (target, _))| target == id && self.pinned.contains(orig))
        })
    }

    /// Expands any `.esn` `grad` nodes in `graph`, reusing the cached
    /// expansion while the shared graph pointer and watched upstream Kernel
    /// generations remain unchanged.
    pub fn expand_graph(
        &mut self,
        graph: &dyn AsGraph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
    ) -> Result<Option<Arc<Graph>>, EvaluateError> {
        self.with_adjoints(graph.graph(), graph.shared(), runtime, externals)
    }

    fn with_adjoints(
        &mut self,
        graph: &Graph,
        shared: Option<&Arc<Graph>>,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
    ) -> Result<Option<Arc<Graph>>, EvaluateError> {
        if !graph.has_adjoints() {
            self.expanded_adjoint = None;
            return Ok(None);
        }
        if let Some(cache) = &self.expanded_adjoint
            && let Some(s) = shared
            && cache
                .source
                .as_ref()
                .is_some_and(|from| Arc::ptr_eq(from, s))
            && cache.expanded.watched.iter().all(|(id, generation)| {
                runtime
                    .kernel(id)
                    .is_some_and(|v| v.generation() == *generation)
            })
        {
            return Ok(Some(Arc::clone(&cache.expanded.graph)));
        }
        let expanded =
            crate::adjoint::expand_adjoints(graph, runtime, &mut self.adjoint_cache, externals)
                .map_err(|err| EvaluateError::Adjoint {
                    node: graph
                        .adjoints
                        .keys()
                        .next()
                        .cloned()
                        .unwrap_or_else(|| NodeId::from("grad")),
                    message: err.to_string(),
                })?;
        let Some(expanded) = expanded else {
            self.expanded_adjoint = None;
            return Ok(None);
        };
        let out = Arc::clone(&expanded.graph);
        self.expanded_adjoint = Some(ExpandedAdjointCache {
            source: shared.cloned(),
            expanded,
        });
        Ok(Some(out))
    }

    /// Committed `<~` state handle for `(node, port)`, if any.
    pub(crate) fn committed_state(&self, node: &NodeId, port: &str) -> Option<Handle> {
        self.ledger.committed(&(node.clone(), port.to_owned()))
    }

    /// Whether `node`'s cached unfused outputs match the exact `version`,
    /// resolved `inv`, and unchanged upstream handles (none in `recomputed`).
    pub(crate) fn cache_matches_unfused(
        &self,
        node: &Node,
        version: &KernelVersion,
        inv: &Invocation,
        recomputed: &BTreeSet<Handle>,
    ) -> bool {
        if self.fused_into(&node.id).is_some() {
            return false;
        }
        let Some(cached) = self.ledger.entry(&node.id) else {
            return false;
        };
        let manifest = version.manifest();
        if cached.key.generation != version.generation()
            || cached.key.domain != inv.domain
            || cached.key.params != inv.params
            || cached.outputs.len() != manifest.outputs.len()
        {
            return false;
        }
        let reads_clock = manifest.requires.contains(Capability::TimeRead);
        let time = reads_clock.then_some(
            inv.context.time.to_bits()
                ^ u64::from(inv.context.rate.to_bits()).rotate_left(7)
                ^ u64::from(inv.context.queued).rotate_left(39),
        );
        let input = manifest
            .requires
            .contains(Capability::InputRead)
            .then_some(inv.context.input_fingerprint());
        if cached.key.time != time || cached.key.input != input {
            return false;
        }
        if cached.key.inputs.len() != inv.inputs.len() {
            return false;
        }
        for ((port, &handle), key) in manifest
            .inputs
            .iter()
            .zip(&inv.inputs)
            .zip(&cached.key.inputs)
        {
            if recomputed.contains(&handle) {
                return false;
            }
            match (node.inputs.get(&port.name), key) {
                (Some(Binding::Now(Source::External(_))), InputKey::External(h))
                | (Some(Binding::Previous { .. }), InputKey::State(h)) => {
                    if *h != handle {
                        return false;
                    }
                }
                (
                    Some(Binding::Now(Source::Node {
                        node: up,
                        port: up_port,
                    })),
                    InputKey::Node(k_node, k_out, k_epoch),
                ) => {
                    if k_node != up {
                        return false;
                    }
                    let Some(up_cached) = self.ledger.entry(up) else {
                        return false;
                    };
                    if up_cached.epoch != *k_epoch
                        || up_cached.output_names.get(*k_out).map(String::as_str)
                            != Some(up_port.as_str())
                        || up_cached.outputs.get(*k_out).copied() != Some(handle)
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    /// What would execute for `graph` now under `context` (its window and
    /// scale size what reads them), in evaluation order. Prepares fused
    /// versions; executes nothing.
    pub fn plan_summary(
        &mut self,
        graph: &impl AsGraph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        overrides: &BTreeMap<String, Value>,
        context: &Context,
    ) -> Result<Vec<PlanEntry>, EvaluateError> {
        let expanded = self.with_adjoints(graph.graph(), graph.shared(), runtime, externals)?;
        let (graph, shared) = match &expanded {
            Some(exp) => (exp.as_ref(), Some(exp)),
            None => (graph.graph(), graph.shared()),
        };
        let order = self.order_of(graph, shared)?;
        let groups = self.plan(graph, &order, runtime, externals, overrides, context, None)?;
        Ok(groups
            .iter()
            .map(|group| PlanEntry {
                node: group.node.id.clone(),
                kernel: group.version.id().clone(),
                absorbed: group.absorbed.clone(),
                counted: group.counted.clone(),
                apart: group.apart.clone(),
                inputs: group.node.inputs.clone(),
                domain: group.node.domain.as_ref().and_then(DomainSpec::literal),
            })
            .collect())
    }

    /// Evaluates `graph` under `context`, executing only nodes whose inputs
    /// changed, then commits state. `params` overrides graph parameters by
    /// name; unlisted ones use their defaults.
    pub fn evaluate(
        &mut self,
        graph: &impl AsGraph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        context: &Context,
        params: &BTreeMap<String, Value>,
    ) -> Result<Report, EvaluateError> {
        self.recover(runtime);
        if !self.overlap {
            self.confirm(runtime)?;
        }
        self.evaluate_with(graph, runtime, externals, context, params, Demand::Frame)
            .and_then(reported)
    }

    /// A trial of only what `readers` read: the nodes they read through
    /// `<-`, and the initial sources of their `<~` reads, not the readers
    /// themselves. Nothing is committed and no output is reported; the
    /// results stay cached for reading.
    pub fn evaluate_trial_reading(
        &mut self,
        graph: &impl AsGraph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        context: &Context,
        params: &BTreeMap<String, Value>,
        readers: &BTreeSet<NodeId>,
    ) -> Result<(), EvaluateError> {
        self.recover(runtime);
        self.confirm(runtime)?;
        self.trial = true;
        let tried = self
            .evaluate_with(
                graph,
                runtime,
                externals,
                context,
                params,
                Demand::Read(readers),
            )
            .map(|_| ());
        self.trial = false;
        tried
    }

    /// Evaluates only what `demand` needs: the demanded nodes, what they
    /// read through `<-`, every `<~` source, and any output never
    /// produced. Everything else keeps its last value.
    pub fn evaluate_for(
        &mut self,
        graph: &impl AsGraph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        context: &Context,
        params: &BTreeMap<String, Value>,
        demand: &BTreeSet<NodeId>,
    ) -> Result<Report, EvaluateError> {
        self.recover(runtime);
        self.confirm(runtime)?;
        self.evaluate_with(
            graph,
            runtime,
            externals,
            context,
            params,
            Demand::For(demand),
        )
        .and_then(reported)
    }

    /// Evaluates one headless causal state step: every `<~` state producer,
    /// `demand`, and what they read while awake, skipping unasked graph
    /// outputs (`picture`, `sound`).
    pub fn evaluate_state(
        &mut self,
        graph: &impl AsGraph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        context: &Context,
        params: &BTreeMap<String, Value>,
        demand: &BTreeSet<NodeId>,
    ) -> Result<StateStep, EvaluateError> {
        self.recover(runtime);
        self.confirm(runtime)?;
        self.evaluate_with(
            graph,
            runtime,
            externals,
            context,
            params,
            Demand::State(demand),
        )
        .and_then(state_reported)
    }

    /// Whether `node`'s outputs were let go cold: its key and epoch kept,
    /// its Fields made again when read ([`Evaluator::warm_for_reading`]).
    pub fn is_cold(&self, node: &NodeId) -> bool {
        self.ledger.cold(node).is_some()
    }

    /// The nodes whose outputs were let go cold.
    pub fn cold_nodes(&self) -> Vec<NodeId> {
        self.ledger.cold_nodes().cloned().collect()
    }

    /// Makes again what `node` produces when its outputs were let go cold for
    /// reading: a pure non-committing trial of it and any uncached or cold
    /// inputs.
    pub fn warm_for_reading(
        &mut self,
        graph: &Graph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        context: &Context,
        params: &BTreeMap<String, Value>,
        node: &NodeId,
    ) -> Result<(), EvaluateError> {
        if !self.is_cold(node) {
            return Ok(());
        }
        let refresh = BTreeSet::new();
        self.materialize_for_reading(graph, runtime, externals, context, params, node, &refresh)
    }

    /// Whether the most recent committed evaluation was a headless state step
    /// ([`Evaluator::evaluate_state`]) that deferred stateless outputs and
    /// non-state nodes.
    pub fn outputs_deferred(&self) -> bool {
        self.deferred_after_state
    }

    /// Materializes `node`'s outputs on demand after a headless state step
    /// ([`Evaluator::evaluate_state`]) without advancing committed `<~` state:
    /// runs `node` and any uncached, cold, or non-state upstream nodes when
    /// `node` is reachable on a normal frame (an output, pinned, or read by
    /// one). Returns `Ok(())` without running anything if `node` is unread or
    /// already fresh inside the committed state cone.
    #[allow(clippy::too_many_arguments)]
    pub fn materialize_deferred_for_reading(
        &mut self,
        graph: &impl AsGraph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        context: &Context,
        params: &BTreeMap<String, Value>,
        node: &NodeId,
    ) -> Result<(), EvaluateError> {
        self.recover(runtime);
        self.confirm(runtime)?;
        let substituted = self.with_fallbacks(graph, externals);
        let base_shared = match &substituted {
            Some(substituted) => Some(substituted),
            None => graph.shared(),
        };
        let base_graph = substituted.as_deref().unwrap_or(graph.graph());
        let expanded_adjoints = self.with_adjoints(base_graph, base_shared, runtime, externals)?;
        let effective = expanded_adjoints.as_deref().unwrap_or(base_graph);

        let targets = self.expand_aliased_nodes(std::iter::once(node.clone()));
        let eff_pins = self.effective_pinned();
        let frame_reach = effective.read_awake(eff_pins.iter().cloned(), &BTreeSet::new());
        if !targets.iter().any(|id| frame_reach.contains(id)) {
            return Ok(());
        }
        let state_cone = effective.read_state_awake(std::iter::empty(), &BTreeSet::new());
        if targets.iter().all(|id| {
            state_cone.contains(id) && self.ledger.entry(id).is_some() && !self.is_cold(id)
        }) {
            return Ok(());
        }
        let refresh: BTreeSet<NodeId> = effective
            .nodes
            .iter()
            .map(|n| &n.id)
            .filter(|id| !state_cone.contains(*id))
            .cloned()
            .collect();
        self.trial = true;
        let warmed = self
            .evaluate_with(
                graph,
                runtime,
                externals,
                context,
                params,
                Demand::Materialize {
                    target: node,
                    refresh: &refresh,
                },
            )
            .map(|_| ());
        self.trial = false;
        warmed
    }

    /// Materializes `node`'s outputs on demand under `context` (for example
    /// when a node was let go cold or skipped by an offloaded audio slice):
    /// runs a pure non-committing trial of `node` and any uncached, cold, or
    /// `refresh` upstream nodes without re-evaluating already-cached upstream
    /// nodes.
    #[allow(clippy::too_many_arguments)]
    pub fn materialize_for_reading(
        &mut self,
        graph: &Graph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        context: &Context,
        params: &BTreeMap<String, Value>,
        node: &NodeId,
        refresh: &BTreeSet<NodeId>,
    ) -> Result<(), EvaluateError> {
        self.recover(runtime);
        self.confirm(runtime)?;
        self.trial = true;
        let warmed = self
            .evaluate_with(
                graph,
                runtime,
                externals,
                context,
                params,
                Demand::Materialize {
                    target: node,
                    refresh,
                },
            )
            .map(|_| ());
        self.trial = false;
        warmed
    }

    /// The unfused invocation `node` would execute with now, resolved as
    /// an evaluation resolves it; valid after an evaluation produced
    /// what the node reads.
    #[allow(clippy::too_many_arguments)]
    pub fn invocation(
        &self,
        graph: &Graph,
        node: &Node,
        version: &Arc<KernelVersion>,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        context: &Context,
        params: &BTreeMap<String, Value>,
    ) -> Result<Invocation, EvaluateError> {
        match self.bind(graph, node, version, runtime, externals, context, params)? {
            Bind::Ready(invocation) => Ok(invocation),
            Bind::Cold(cold) => Err(EvaluateError::UnknownOutput {
                node: cold[0].clone(),
                port: "result".to_owned(),
                near: None,
            }),
        }
    }

    /// The nodes an evaluation under `demand` must run: see
    /// [`Evaluator::evaluate_for`] and [`Evaluator::evaluate_trial_reading`];
    /// `None` every node.
    fn needed(
        &mut self,
        graph: &Graph,
        demand: Demand<'_>,
        asleep: &BTreeSet<NodeId>,
    ) -> Option<Arc<BTreeSet<NodeId>>> {
        let demand = match demand {
            Demand::Every => return None,
            // A frame reads what the graph's outputs, state and pins reach
            // through what is awake: found once for the graph in `shape`,
            // its pins and the nodes asleep.
            Demand::Frame => {
                let eff_pins = self.effective_pinned();
                if let Some(known) = &self.frame_needed
                    && known.pins == eff_pins
                    && known.asleep == *asleep
                {
                    return Some(Arc::clone(&known.read));
                }
                let read = Arc::new(graph.read_awake(eff_pins.iter().cloned(), asleep));
                self.frame_needed = Some(FrameReach {
                    pins: eff_pins,
                    asleep: asleep.clone(),
                    read: Arc::clone(&read),
                });
                return Some(read);
            }
            Demand::State(demand) => {
                let eff_demand = self.expand_aliased_nodes(demand.iter().cloned());
                if let Some(known) = &self.state_needed
                    && known.demand == eff_demand
                    && known.asleep == *asleep
                {
                    return Some(Arc::clone(&known.read));
                }
                let read = Arc::new(graph.read_state_awake(eff_demand.iter().cloned(), asleep));
                self.state_needed = Some(StateReach {
                    demand: eff_demand,
                    asleep: asleep.clone(),
                    read: Arc::clone(&read),
                });
                return Some(read);
            }
            Demand::For(demand) => self.expand_aliased_nodes(demand.iter().cloned()),
            Demand::Read(readers) => {
                let at = graph.index();
                let mut needed = BTreeSet::new();
                let mut frontier: Vec<NodeId> = self
                    .expand_aliased_nodes(readers.iter().cloned())
                    .into_iter()
                    .collect();
                while let Some(id) = frontier.pop() {
                    let Some(node) = at.get(&id).map(|at| &graph.nodes[*at]) else {
                        continue;
                    };
                    for binding in node.inputs.values() {
                        let read = match binding {
                            Binding::Now(source) => source,
                            Binding::Previous { initial, .. } => initial,
                        };
                        if let Source::Node { node: producer, .. } = read
                            && needed.insert(producer.clone())
                        {
                            frontier.push(producer.clone());
                        }
                    }
                }
                return Some(Arc::new(needed));
            }
            Demand::Materialize { target, refresh } => {
                let at = graph.index();
                let mut needed = self.expand_aliased_nodes(std::iter::once(target.clone()));
                let mut frontier: Vec<NodeId> = needed.iter().cloned().collect();
                while let Some(id) = frontier.pop() {
                    let Some(node) = at.get(&id).map(|at| &graph.nodes[*at]) else {
                        continue;
                    };
                    for binding in node.inputs.values() {
                        let read = match binding {
                            Binding::Now(source) => Some(source),
                            Binding::Previous {
                                source, initial, ..
                            } => {
                                let committed = match source {
                                    Source::Node { node, port } => self
                                        .ledger
                                        .committed(&(node.clone(), port.clone()))
                                        .is_some(),
                                    Source::External(_) => false,
                                };
                                (!committed).then_some(initial)
                            }
                        };
                        if let Some(Source::Node { node: producer, .. }) = read
                            && (self.ledger.entry(producer).is_none()
                                || self.is_cold(producer)
                                || refresh.contains(producer))
                            && needed.insert(producer.clone())
                        {
                            frontier.push(producer.clone());
                        }
                    }
                }
                return Some(Arc::new(needed));
            }
        };
        let at = graph.index();
        let mut needed: BTreeSet<NodeId> = demand;
        // State: its producer must run, and its initial source is read
        // until the first commit.
        for node in &graph.nodes {
            for binding in node.inputs.values() {
                if let Binding::Previous {
                    source, initial, ..
                } = binding
                {
                    for source in [source, initial] {
                        if let Source::Node { node, .. } = source {
                            needed.insert(node.clone());
                        }
                    }
                }
            }
        }
        for (_, source) in &graph.outputs {
            if let Source::Node { node, port } = source
                && self.cached(node, port).is_none()
            {
                needed.insert(node.clone());
            }
        }
        let mut frontier: Vec<NodeId> = needed.iter().cloned().collect();
        while let Some(id) = frontier.pop() {
            let Some(node) = at.get(&id).map(|at| &graph.nodes[*at]) else {
                continue;
            };
            for binding in node.inputs.values() {
                if let Binding::Now(Source::Node { node: producer, .. }) = binding
                    && needed.insert(producer.clone())
                {
                    frontier.push(producer.clone());
                }
            }
        }
        Some(Arc::new(needed))
    }

    /// The nodes asleep on this frame: those with an `awake` whose row the
    /// last frame left at 0, and with outputs of their own to give (one
    /// never run runs). A row is read where it is; one on a device is
    /// brought to the Host, a wait.
    fn asleep(
        &mut self,
        graph: &Graph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
    ) -> Result<BTreeSet<NodeId>, EvaluateError> {
        let indices = self.awake_nodes.get_or_insert_with(|| {
            graph
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(at, node)| (!node.awake.is_empty()).then_some(at))
                .collect()
        });
        if indices.is_empty() {
            return Ok(BTreeSet::new());
        }
        // Take temporarily so `self.row_is_zero` can borrow `&self`.
        let indices = self.awake_nodes.take().expect("initialized");
        let result = (|| -> Result<BTreeSet<NodeId>, EvaluateError> {
            let mut asleep = BTreeSet::new();
            // A row read once a frame, however many nodes read it.
            let mut rows: Vec<(&Awake, bool)> = Vec::new();
            for &at in &indices {
                let node = &graph.nodes[at];
                if self.ledger.entry(&node.id).is_none() {
                    continue;
                }
                for awake in &node.awake {
                    let zero = match rows.iter().find(|(read, _)| *read == awake) {
                        Some((_, zero)) => *zero,
                        None => {
                            let zero = self.row_is_zero(node, awake, runtime, externals)?;
                            rows.push((awake, zero));
                            zero
                        }
                    };
                    if zero {
                        asleep.insert(node.id.clone());
                        break;
                    }
                }
            }
            Ok(asleep)
        })();
        self.awake_nodes = Some(indices);
        result
    }

    /// Whether `awake`'s row, as the last frame left it, is 0; nothing yet
    /// made is not 0.
    fn row_is_zero(
        &self,
        node: &Node,
        awake: &Awake,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
    ) -> Result<bool, EvaluateError> {
        let handle = match &awake.source {
            Source::External(name) => externals.get(name).copied(),
            Source::Node { node, port } => self.cached(node, port),
        };
        let Some(handle) = handle else {
            return Ok(false);
        };
        let fail = |message: String| EvaluateError::Domain {
            node: node.id.clone(),
            message: format!(
                "`awake = value({}, {})`: {message}",
                awake.source, awake.row
            ),
        };
        let count = runtime.host().domain(handle)?.count();
        if count > VALUE_MAX_ELEMENTS {
            return Err(fail(format!(
                "a row is brought to the Host to be read, so it holds counts, not data; this one has {count} elements and the most is {VALUE_MAX_ELEMENTS}"
            )));
        }
        if awake.row as usize >= count {
            return Err(fail(format!("it has {count} element(s)")));
        }
        runtime
            .materialize(handle)
            .map_err(|e| fail(e.to_string()))?;
        Ok(runtime.host().element(handle, awake.row)?[0] == 0)
    }

    /// The graph with each unsupplied external that has a fallback read
    /// from it; `None` when nothing is substituted. For a shared graph it
    /// is made once and kept while the graph is the one before and the
    /// same externals are missing, so the frames after find the plan by
    /// the copy's identity instead of comparing a new copy whole.
    fn with_fallbacks(
        &mut self,
        graph: &dyn AsGraph,
        externals: &BTreeMap<String, Handle>,
    ) -> Option<Arc<Graph>> {
        let missing = |name: &&(String, Source)| !externals.contains_key(&name.0);
        if let Some((from, names, made)) = &self.fallen
            && graph
                .shared()
                .is_some_and(|shared| Arc::ptr_eq(shared, from))
            && from
                .fallbacks
                .iter()
                .filter(missing)
                .map(|(name, _)| name)
                .eq(names)
        {
            return Some(Arc::clone(made));
        }
        self.fallen = None;
        let names: Vec<String> = graph
            .graph()
            .fallbacks
            .iter()
            .filter(missing)
            .map(|(name, _)| name.clone())
            .collect();
        if names.is_empty() {
            return None;
        }
        let made = Arc::new(substitute_fallbacks(graph.graph(), &names));
        if let Some(shared) = graph.shared() {
            self.fallen = Some((Arc::clone(shared), names, Arc::clone(&made)));
        }
        Some(made)
    }

    /// Evaluates what `demand` asks; the report is [`Evaluated::None`] only
    /// for a [`Demand::Read`].
    fn evaluate_with(
        &mut self,
        graph: &dyn AsGraph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        context: &Context,
        params: &BTreeMap<String, Value>,
        demand: Demand<'_>,
    ) -> Result<Evaluated, EvaluateError> {
        // An external the caller supplies nothing for reads its fallback,
        // written into a copy of the graph only when one is in use.
        let substituted = self.with_fallbacks(graph, externals);
        // A graph with fallbacks written in is a new one, not the caller's.
        let base_shared = match &substituted {
            Some(substituted) => Some(substituted),
            None => graph.shared(),
        };
        let base_graph = substituted.as_deref().unwrap_or(graph.graph());
        let expanded_adjoints = self.with_adjoints(base_graph, base_shared, runtime, externals)?;
        let shared = expanded_adjoints.as_ref().or(base_shared);
        let graph = expanded_adjoints.as_deref().unwrap_or(base_graph);
        // What the parameters must hold, before anything runs.
        for requirement in &graph.requirements {
            requirement
                .check(
                    &|name| graph_param(graph, name, params),
                    &window_context(context),
                )
                .map_err(|error| EvaluateError::Requirement(error.message))?;
        }
        let order = self.order_of(graph, shared)?;
        self.recall_for(graph, runtime);
        if !self.pruned {
            self.prune(graph, runtime);
            self.pruned = true;
        }
        let landed = self.land(runtime)?;
        // Who sleeps on a frame or state step, by what the last left: none on a trial.
        let asleep = if matches!(demand, Demand::Frame | Demand::State(_)) && !self.trial {
            self.asleep(graph, runtime, externals)?
        } else {
            BTreeSet::new()
        };
        let needed = self.needed(graph, demand, &asleep);
        let groups = self.plan(
            graph,
            &order,
            runtime,
            externals,
            params,
            context,
            needed.as_deref(),
        )?;
        let (migrated, reset) = self.reconcile_state(&groups, runtime, context)?;
        // From here to the commit, a failure leaves state as it was: a
        // migration's replaced state is put back.
        let evaluated = (|| -> Result<Evaluated, EvaluateError> {
            let layout = self.layout_of(graph, &groups, needed.as_ref(), runtime);
            // Absorbed nodes release their cached outputs.
            let stale: Vec<NodeId> = layout
                .absorbed
                .iter()
                .filter(|id| self.ledger.entry(id).is_some())
                .cloned()
                .collect();
            for id in stale {
                self.drop_cache(&id, runtime);
            }
            // Where in the plan's names a group ran or was left running:
            // every other group it reached was reused.
            let mut absent: Vec<u32> = Vec::new();
            runtime.take_checks();
            runtime.begin_evaluation();
            let mut pending = Vec::new();
            // What is asked for by name is made, though let go cold.
            let asked = match demand {
                Demand::For(demand) | Demand::State(demand) => {
                    self.expand_aliased_nodes(demand.iter().cloned())
                }
                Demand::Materialize { target, .. } => {
                    self.expand_aliased_nodes(std::iter::once(target.clone()))
                }
                _ => BTreeSet::new(),
            };
            // A frame or state step leans on the last when nothing it was
            // made from moved but the clock and input: the same plan,
            // ledger, parameters and Fields. Then a group that does not
            // move, none of whose reads changed, keeps its entry unbound.
            let leans = matches!(demand, Demand::Frame | Demand::State(_))
                && !self.trial
                && !self.recalling();
            let last = if leans { self.quiet.take() } else { None };
            let ledger_now = self.ledger.version();
            let mut lean = last.as_ref().is_some_and(|last| {
                Arc::ptr_eq(&last.layout, &layout)
                    && last.ledger == ledger_now
                    && last.params == *params
                    && last.externals == *externals
            });
            let (mut steady, kept_quiet) = match last {
                Some(last) if lean => (last.steady, Some((last.params, last.externals))),
                _ => (vec![false; groups.len()], None),
            };
            // A group binds when it moves, was not left as its key was
            // found, or reads a group whose outputs changed on this frame.
            let mut dirty: Vec<bool> = if lean {
                (0..groups.len())
                    .map(|at| layout.moving[at] || !steady[at])
                    .collect()
            } else {
                vec![true; groups.len()]
            };
            let external_handles: Vec<Option<Handle>> = layout
                .compiled
                .external_names
                .iter()
                .map(|name| externals.get(name).copied())
                .collect();
            let overridden_params: Vec<Option<&Value>> = if params.is_empty() {
                vec![None; graph.params.len()]
            } else {
                graph.params.iter().map(|p| params.get(&p.name)).collect()
            };
            let mut frame = Frame::new(layout, asked);
            let mut bound_groups = 0usize;
            let scene = Scene {
                graph,
                groups: &groups,
                external_handles,
                context,
                params,
                overridden_params,
            };
            // What every-frame outputs a frame lets go as their last reader
            // has run ([`Layout::chill_after`]): a frame that commits only.
            let chills = !self.trial && matches!(demand, Demand::Every | Demand::Frame);
            // A node's run of new outputs ends unless it runs and makes new
            // ones again on this frame: the runs as the last frame left
            // them are taken, and a node that does puts its own back, one
            // longer. What is left of them when the frame is done ended.
            let mut streaks = if chills {
                std::mem::take(&mut self.changing)
            } else {
                crate::hash::QuickMap::default()
            };
            for (at, group) in groups.iter().enumerate() {
                if chills && at > 0 {
                    for id in &frame.layout.chill_after[at - 1] {
                        if self.changing.get(id).is_some_and(|run| lets_go(id, *run)) {
                            self.chill(id, runtime);
                        }
                    }
                }
                // Passed by before anything of it is looked up: on a frame
                // that leans, most groups are.
                if lean && !dirty[at] {
                    continue;
                }
                let node = &group.node;
                if !frame.layout.runs(at) {
                    continue;
                }
                // Asleep: its readers take what it last gave.
                if !asleep.is_empty() && asleep.contains(&node.id) {
                    continue;
                }
                frame.waiting_for(Some(&node.id), runtime.device_waited());
                let before = self.output_epoch(&node.id);
                bound_groups += 1;
                let mut bound = self.bind_group(at, &frame.layout, &scene, runtime)?;
                // A domain read from outputs let go cold waits for them.
                while let GroupBind::Unkeyed(cold) = &bound {
                    // What is made again may take a new epoch: the rest of
                    // the frame binds every group.
                    lean = false;
                    for producer in cold.clone() {
                        self.warm(&producer, at, &scene, &mut frame, runtime)?;
                    }
                    bound = self.bind_group(at, &frame.layout, &scene, runtime)?;
                }
                let key = match &bound {
                    GroupBind::Ready { key, .. } | GroupBind::Keyed(key, _) => key,
                    GroupBind::Unkeyed(_) => unreachable!("waited for above"),
                };
                if self
                    .ledger
                    .entry(&node.id)
                    .is_some_and(|cached| cached.key == *key)
                {
                    steady[at] = true;
                    continue;
                }
                // Let go cold under the same key: passed by unrun, unless
                // held, which is made again.
                let cold_epoch = self
                    .ledger
                    .cold(&node.id)
                    .filter(|cold| cold.key == *key)
                    .map(|cold| cold.epoch);
                if cold_epoch.is_some() && !frame.holds(&node.id) {
                    steady[at] = true;
                    continue;
                }
                // What this frame of the remembered run left under the
                // same key: its outputs, or the epoch to run again under.
                let rerun = match (!node.is_async)
                    .then(|| self.recall(&node.id, key, runtime))
                    .flatten()
                {
                    Some(recall::Offer::Taken) => {
                        frame.layout.touch_readers(at, &mut dirty);
                        continue;
                    }
                    Some(recall::Offer::Rerun(epoch)) => Some(epoch),
                    None => cold_epoch,
                };
                // What it reads let go cold is made again before it runs.
                let (invocation, key, indirect) = match bound {
                    GroupBind::Ready {
                        handles,
                        key,
                        indirect,
                    } => (
                        Invocation {
                            inputs: handles,
                            params: key.params.clone(),
                            domain: key.domain,
                            context: *context,
                        },
                        key,
                        indirect,
                    ),
                    _ => {
                        lean = false;
                        self.ready(at, at, &scene, &mut frame, runtime)?
                    }
                };
                // A restore's trial runs every node on the frame, leaving
                // no run in flight.
                if node.is_async && !self.trial && self.ledger.entry(&node.id).is_some() {
                    // One run at a time; the frame carries the last output.
                    if !self.running.contains_key(&node.id) {
                        let output_names = output_names(group);
                        let run = runtime.execute_later(&group.version, &invocation).map_err(
                            |error| EvaluateError::Execution {
                                node: node.id.clone(),
                                error,
                            },
                        )?;
                        self.running.insert(
                            node.id.clone(),
                            Running {
                                run,
                                key,
                                output_names,
                            },
                        );
                    }
                    frame.layout.touch_readers(at, &mut dirty);
                    absent.push(frame.layout.place[at]);
                    pending.push(node.id.clone());
                    continue;
                }
                self.execute_group(
                    at,
                    at,
                    invocation,
                    key,
                    indirect,
                    rerun,
                    &[],
                    &scene,
                    &mut frame,
                    runtime,
                )?;
                // Outputs equal to the last, word for word, keep its epoch:
                // what reads them finds nothing changed.
                let new = self.output_epoch(&node.id) != before;
                if new {
                    frame.changed[at] = true;
                    frame.layout.touch_readers(at, &mut dirty);
                }
                if chills && new {
                    let streak = streaks.remove(&node.id).unwrap_or(0);
                    self.changing
                        .insert(node.id.clone(), streak.saturating_add(1));
                }
                absent.push(frame.layout.place[at]);
                steady[at] = true;
            }
            if chills && let Some(last) = frame.layout.chill_after.last() {
                for id in last {
                    if self.changing.get(id).is_some_and(|run| lets_go(id, *run)) {
                        self.chill(id, runtime);
                    }
                }
            }
            frame.waiting_for(None, runtime.device_waited());
            let Frame {
                executed,
                ran,
                timings,
                waits,
                clocked,
                checks,
                placements,
                let_go,
                layout,
                asked,
                ..
            } = frame;
            let reused = Reused::new(Arc::clone(&layout.names), absent);
            let fused = Fusions(Arc::clone(&layout.fused));
            let held: std::borrow::Cow<'_, BTreeSet<NodeId>> = if asked.is_empty() {
                std::borrow::Cow::Borrowed(&layout.held)
            } else {
                std::borrow::Cow::Owned(layout.held.iter().chain(&asked).cloned().collect())
            };
            if matches!(demand, Demand::Read(_) | Demand::Materialize { .. }) {
                self.alike.clear();
                self.wait_for_checks(checks, runtime)?;
                return Ok(Evaluated::None);
            }
            self.weigh_alike(&layout, &ran);
            let state_only = matches!(demand, Demand::State(_));
            let mut outputs = Vec::with_capacity(layout.compiled.outputs.len());
            for (name, source) in &layout.compiled.outputs {
                let found = match source {
                    CompiledSource::External {
                        slot,
                        name: external,
                    } => match scene.external_handles[*slot] {
                        Some(handle) => Some(handle),
                        None if state_only => None,
                        None => {
                            return Err(EvaluateError::MissingExternal {
                                node: NodeId(format!("output {name}").into()),
                                name: external.clone(),
                            });
                        }
                    },
                    CompiledSource::Node {
                        producer,
                        port,
                        known,
                    } => {
                        let cached = self.ledger.entry(producer).and_then(|cached| match known {
                            Some((names, slot, _)) if Arc::ptr_eq(&cached.output_names, names) => {
                                Some(cached.outputs[*slot])
                            }
                            _ => cached
                                .output_names
                                .iter()
                                .position(|n| n == port)
                                .map(|idx| cached.outputs[idx]),
                        });
                        match cached {
                            Some(handle) => Some(handle),
                            None if state_only => None,
                            None => {
                                let near = self.ledger.entry(producer).and_then(|cached| {
                                    entelechy_abi::names::nearest(
                                        port,
                                        cached.output_names.iter().map(String::as_str),
                                    )
                                    .map(str::to_owned)
                                });
                                return Err(EvaluateError::UnknownOutput {
                                    node: producer.clone(),
                                    port: port.clone(),
                                    near,
                                });
                            }
                        }
                    }
                };
                if let Some(handle) = found {
                    outputs.push((name.clone(), handle));
                }
            }
            let first_output = if state_only {
                None
            } else {
                Some(
                    outputs
                        .first()
                        .map(|(_, handle)| *handle)
                        .ok_or(EvaluateError::Graph(GraphError::NoOutput))?,
                )
            };
            // A trial commits nothing, and is not remembered. Overlapping,
            // the frame commits now and its device is waited for once the
            // next frame's work has gone to it.
            let committed = if self.trial {
                self.wait_for_checks(checks, runtime)?;
                Vec::new()
            } else if self.overlap && matches!(demand, Demand::Every | Demand::Frame) {
                let awaited = self.awaited_of(graph, &outputs);
                let committed =
                    self.commit_in_flight(graph, runtime, checks, executed.clone(), awaited)?;
                self.remember_frame(executed.iter().chain(reused.iter()), runtime);
                self.chill_made_once(&groups, &held, runtime);
                committed
            } else {
                self.wait_for_checks(checks, runtime)?;
                let committed = self.commit(graph, runtime)?;
                let awaited = self.awaited_of(graph, &outputs);
                self.confirm_outputs(awaited, runtime);
                self.remember_frame(executed.iter().chain(reused.iter()), runtime);
                self.chill_made_once(&groups, &held, runtime);
                committed
            };
            if leans {
                let (saved_params, saved_externals) =
                    kept_quiet.unwrap_or_else(|| (params.clone(), externals.clone()));
                self.quiet = Some(Quiet {
                    layout: Arc::clone(&layout),
                    ledger: self.ledger.version(),
                    params: saved_params,
                    externals: saved_externals,
                    steady,
                });
            }
            let Some(output) = first_output else {
                self.refused.clear();
                return Ok(Evaluated::State(StateStep {
                    executed,
                    reused,
                    committed,
                    pending,
                    let_go,
                }));
            };
            Ok(Evaluated::Frame(Box::new(Report {
                output,
                executed,
                timings,
                waits,
                clocked,
                placements,
                reused,
                bound: bound_groups,
                committed,
                outputs,
                fused,
                migrated,
                reset,
                pending,
                landed,
                refused: std::mem::take(&mut self.refused),
                let_go,
            })))
        })();
        match evaluated {
            Ok(report) => {
                if !self.trial {
                    match demand {
                        Demand::State(_) => self.deferred_after_state = true,
                        Demand::Every | Demand::Frame | Demand::For(_) => {
                            self.deferred_after_state = false;
                        }
                        Demand::Read(_) | Demand::Materialize { .. } => {}
                    }
                }
                self.release_replaced(runtime);
                Ok(report)
            }
            Err(error) => {
                self.restore_replaced(runtime);
                Err(error)
            }
        }
    }

    /// Binds the group at `at` ready to run: each producer it reads let go
    /// cold is made again first ([`Evaluator::warm`]), for a reader whose
    /// turn is `turn`.
    fn ready(
        &mut self,
        at: usize,
        turn: usize,
        scene: &Scene<'_>,
        frame: &mut Frame,
        runtime: &mut Runtime,
    ) -> Result<
        (
            Invocation,
            CacheKey,
            Option<entelechy_kernel::IndirectCount>,
        ),
        EvaluateError,
    > {
        let group = &scene.groups[at];
        // Each round makes at least one producer again; a producer let go
        // again at once, for want of room, ends it.
        for _ in 0..=group.node.inputs.len() {
            match self.bind_group(at, &frame.layout, scene, runtime)? {
                GroupBind::Ready {
                    handles,
                    key,
                    indirect,
                } => {
                    return Ok((
                        Invocation {
                            inputs: handles,
                            params: key.params.clone(),
                            domain: key.domain,
                            context: *scene.context,
                        },
                        key,
                        indirect,
                    ));
                }
                GroupBind::Keyed(_, cold) | GroupBind::Unkeyed(cold) => {
                    for producer in cold {
                        self.warm(&producer, turn, scene, frame, runtime)?;
                    }
                }
            }
        }
        Err(EvaluateError::NoRoomToMakeAgain(group.node.id.clone()))
    }

    /// Makes again a producer let go cold, for a reader that runs at
    /// `turn`: its own producers let go cold first. Made under the key it
    /// was let go under, on a backend that repeats exactly, it keeps its
    /// epoch, and what else reads it stays as it was.
    fn warm(
        &mut self,
        id: &NodeId,
        turn: usize,
        scene: &Scene<'_>,
        frame: &mut Frame,
        runtime: &mut Runtime,
    ) -> Result<(), EvaluateError> {
        if self.ledger.entry(id).is_some() {
            return Ok(());
        }
        let missing = || EvaluateError::UnknownOutput {
            node: id.clone(),
            port: "result".to_owned(),
            near: None,
        };
        let cold = self.ledger.cold(id).cloned().ok_or_else(missing)?;
        let at = *frame.layout.runs_at.get(id).ok_or_else(missing)?;
        let (invocation, key, indirect) = self.ready(at, turn, scene, frame, runtime)?;
        let rerun = (cold.key == key).then_some(cold.epoch);
        // What it reads stays while it runs.
        let reads: Vec<NodeId> = scene.groups[at]
            .node
            .inputs
            .values()
            .filter_map(|binding| match binding {
                Binding::Now(Source::Node { node, .. }) => Some(node.clone()),
                _ => None,
            })
            .collect();
        self.execute_group(
            at, turn, invocation, key, indirect, rerun, &reads, scene, frame, runtime,
        )
    }

    /// Runs the group at `at` with `invocation`, on the frame at `turn`
    /// (its own place, or the reader's it is made again for), and caches
    /// what it gives: under `rerun`'s epoch when made again under the key
    /// that epoch was made under, on a backend that repeats exactly.
    /// Short of room in the Host, remembered runs and the outputs the
    /// frame is done with are let go and it runs again, `keep` staying.
    #[allow(clippy::too_many_arguments)]
    fn execute_group(
        &mut self,
        at: usize,
        turn: usize,
        invocation: Invocation,
        key: CacheKey,
        indirect: Option<entelechy_kernel::IndirectCount>,
        rerun: Option<u64>,
        keep: &[NodeId],
        scene: &Scene<'_>,
        frame: &mut Frame,
        runtime: &mut Runtime,
    ) -> Result<(), EvaluateError> {
        let group = &scene.groups[at];
        let node = &group.node;
        // A first run, or one with nothing cached, is on the frame and
        // drops any run in flight.
        if let Some(running) = self.running.remove(&node.id) {
            runtime.discard_run(running.run);
        }
        runtime.take_moved();
        let started = entelechy_kernel::clock::now();
        let first_run = runtime.clock_mark();
        let run = |runtime: &mut Runtime| match (group.chain, indirect) {
            (Some(chain), _) => {
                runtime.execute_repeated(&group.version, &invocation, group.repeat, chain)
            }
            (None, Some(ic)) => {
                if let Some(res) = runtime.execute_indirect_scatter(&group.version, &invocation, ic)
                {
                    res
                } else {
                    // Backend declined indirect dispatch at runtime: fall back
                    // by materializing the count once on the Host.
                    let mut fallback = invocation.clone();
                    let h = fallback.inputs[ic.slot];
                    runtime.materialize(h)?;
                    let raw = runtime
                        .host()
                        .element(h, ic.index)
                        .map_err(|e| ExecutionError::Device(e.to_string()))?[0]
                        as i32;
                    let val = i64::from(raw) * i64::from(ic.scale) + i64::from(ic.offset);
                    let lo = if ic.min_val > 0 {
                        val.max(i64::from(ic.min_val))
                    } else {
                        val
                    };
                    let clamped = if ic.max_val > 0 {
                        lo.min(i64::from(ic.max_val))
                    } else {
                        lo
                    };
                    let n = u32::try_from(clamped)
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| {
                            ExecutionError::Device(
                                "indirect domain resolved to a non-positive row count".into(),
                            )
                        })?;
                    fallback.domain = Domain::Rows(n);
                    runtime.execute(&group.version, &fallback)
                }
            }
            (None, None) => {
                if frame.layout.prefer_host[at] {
                    runtime.execute_for_host(&group.version, &invocation)
                } else {
                    runtime.execute(&group.version, &invocation)
                }
            }
        };
        let repeat = if group.chain.is_some() {
            u64::from(group.repeat.max(1))
        } else {
            1
        };
        let mut seen_inputs: Vec<Handle> = Vec::with_capacity(invocation.inputs.len());
        let mut read_bytes = 0u64;
        for &input in &invocation.inputs {
            if !seen_inputs.contains(&input) {
                seen_inputs.push(input);
                if let Some(bytes) = field_bytes(runtime.host(), input) {
                    read_bytes = read_bytes.saturating_add(bytes);
                }
            }
        }
        let read_bytes = read_bytes.saturating_mul(repeat);
        // When a forward-turn scatter is the sole final consumer of a dynamic,
        // non-held producer's base Field, authorize the device backend to move
        // that buffer in place instead of copying the entire target.
        let consumable_base: Option<(NodeId, Handle)> = if !self.trial
            && !self.recalling()
            && group.chain.is_none()
            && !node.is_async
            && runtime.has_device()
            && frame.layout.runs_at.get(&node.id) == Some(&turn)
            && let entelechy_ir::Mode::Scatter { base, .. } = group.version.manifest().mode
            && let Some(base_port) = group.version.manifest().inputs.get(base as usize)
            && let Some(&base_handle) = invocation.inputs.get(base as usize)
            && let Some(Binding::Now(Source::Node { node: producer, .. })) =
                node.inputs.get(&base_port.name)
            && let Some(&p_at) = frame.layout.runs_at.get(producer)
            && frame.layout.dynamic[p_at]
            && frame.ran[p_at]
            && frame.layout.last_read.get(producer) == Some(&turn)
            && frame.layout.host_outputs[p_at].is_empty()
            && !frame.holds(producer)
            && !keep.contains(producer)
            && !self.is_kept(base_handle)
            && self.ledger.cached_handle_count(base_handle) == 1
            && runtime.host().is_unique(base_handle).unwrap_or(false)
            && invocation
                .inputs
                .iter()
                .filter(|&&h| h == base_handle)
                .count()
                == 1
        {
            Some((producer.clone(), base_handle))
        } else {
            None
        };
        // A run the Host has no room for runs again once remembered runs
        // and the outputs this frame has done with are let go; they are
        // made again when a later frame asks.
        runtime.set_consumable(consumable_base.as_ref().map(|(_, h)| *h));
        let mut ran = run(runtime);
        let mut consumed = runtime.take_consumed_base();
        runtime.set_consumable(None);
        if !consumed
            && let Err(ref error) = ran
            && short_of_room(error)
        {
            let mut held = frame.held();
            held.extend(keep.iter().cloned());
            let made = self.forget_runs_for_room(runtime)
                + self.make_room_counted(
                    &mut frame.let_go,
                    Room {
                        at: turn,
                        running: &node.id,
                        runs_at: &frame.layout.runs_at,
                        last_read: &frame.layout.last_read,
                        readers: &frame.layout.readers,
                        held: &held,
                    },
                    frame.executed.iter(),
                    runtime,
                );
            if made > 0 {
                let still_live = consumable_base
                    .as_ref()
                    .filter(|(p, _)| self.ledger.entry(p).is_some())
                    .map(|(_, h)| *h);
                runtime.set_consumable(still_live);
                ran = run(runtime);
                consumed = runtime.take_consumed_base();
                runtime.set_consumable(None);
            }
        }
        if consumed && let Some((ref producer, _)) = consumable_base {
            self.chill(producer, runtime);
        }
        let outputs = ran.map_err(|error| EvaluateError::Execution {
            node: node.id.clone(),
            error,
        })?;
        // What the device says it took, when it measures; the call's own
        // time otherwise.
        let took = runtime
            .last_measured()
            .unwrap_or_else(|| entelechy_kernel::clock::since(started));
        frame.timings.push((node.id.clone(), took));
        frame
            .clocked
            .push((node.id.clone(), first_run..runtime.clock_mark()));
        frame.checks.push((node.id.clone(), runtime.take_checks()));
        // Where it ran, which a run's size may decide.
        let placement = runtime
            .last_placement()
            .cloned()
            .unwrap_or_else(|| runtime.placement(&group.version));
        let on_main = placement.routed.is_none();
        if placement
            .routed
            .as_ref()
            .is_some_and(entelechy_kernel::Routed::prefers_prefetch)
        {
            self.routed.insert(node.id.clone());
        } else {
            self.routed.remove(&node.id);
        }
        let moved = runtime.take_moved();
        let written_bytes = outputs
            .iter()
            .filter_map(|&h| field_bytes(runtime.host(), h))
            .fold(0u64, u64::saturating_add)
            .saturating_mul(repeat);
        let elements = match group.version.manifest().mode {
            entelechy_ir::Mode::Reduce | entelechy_ir::Mode::Prefix { .. } => invocation
                .inputs
                .first()
                .and_then(|input| runtime.host().domain(*input).ok())
                .map_or(0, |domain| domain.count() as u64),
            _ => invocation.domain.count() as u64,
        };
        let held_on_device = runtime.last_held_on_device();
        frame.placements.push(Placed {
            node: node.id.clone(),
            backend: placement.backend,
            routed: placement.routed,
            uploaded: moved.uploaded,
            downloaded: moved.downloaded,
            read_bytes,
            written_bytes,
            elements,
            held_on_device,
        });
        // A run made again under a remembered key is the run remembered
        // only on a backend that repeats exactly; else its readers find a
        // new epoch and run.
        let output_names = output_names(group);
        let worth_device_compare = frame.layout.graph_outputs.contains(&node.id)
            || frame.layout.state_readers.contains_key(&node.id)
            || frame.layout.readers_at[at].iter().any(|&r_at| {
                !frame.layout.moving[r_at]
                    && !frame.layout.light_sync_reader[r_at]
                    && !frame.layout.now_producers_at[r_at]
                        .iter()
                        .any(|&p| p != at && frame.changed[p])
            });
        match rerun.filter(|_| runtime.last_repeats_exactly()) {
            Some(epoch) => self.store_as(&node.id, key, outputs, output_names, epoch, runtime),
            None => self.store(
                &node.id,
                key,
                outputs,
                output_names,
                worth_device_compare,
                runtime,
            ),
        }
        if on_main && !self.trial && runtime.has_device() {
            // Static Frame-0 producers that feed a dynamic `<= FEW_ELEMENTS`
            // node materialize their modest uncompressed output once on Frame 1
            // so downstream control/state chains start in Host memory rather
            // than entering a `<~` GPU self-loop.
            if runtime.routes_few()
                && !frame.layout.dynamic[at]
                && !frame.layout.static_few_outputs[at].is_empty()
                && let Some(cached) = self.ledger.entry(&node.id)
            {
                let cap = runtime.static_promote_cap();
                let mut to_materialize: Vec<Handle> = Vec::new();
                for &slot in &frame.layout.static_few_outputs[at] {
                    if let Some(&handle) = cached.outputs.get(slot)
                        && !to_materialize.contains(&handle)
                        && runtime.host().data(handle).is_err()
                        && !runtime.host().is_block_compressed(handle)
                        && runtime
                            .host()
                            .field_bytes(handle)
                            .is_ok_and(|bytes| bytes.device <= cap)
                    {
                        to_materialize.push(handle);
                    }
                }
                for handle in to_materialize {
                    let _ = runtime.materialize(handle);
                }
            }
            const SMALL_STATE_PREFETCH: u64 = 4096;
            let host_slots = &frame.layout.host_outputs[at];
            let state_prefetch_slots = &frame.layout.state_few_prefetch[at];
            let readers = &frame.layout.slot_readers[at];
            if (!host_slots.is_empty() || !state_prefetch_slots.is_empty() || !readers.is_empty())
                && let Some(cached) = self.ledger.entry(&node.id)
            {
                let mut to_prefetch: Vec<Handle> = Vec::new();
                for &slot in host_slots {
                    if let Some(&handle) = cached.outputs.get(slot)
                        && !to_prefetch.contains(&handle)
                    {
                        to_prefetch.push(handle);
                    }
                }
                for &slot in state_prefetch_slots {
                    if let Some(&handle) = cached.outputs.get(slot)
                        && !to_prefetch.contains(&handle)
                        && runtime.host().data(handle).is_err()
                        && !runtime.host().is_block_compressed(handle)
                        && runtime
                            .host()
                            .field_bytes(handle)
                            .is_ok_and(|bytes| bytes.device <= SMALL_STATE_PREFETCH)
                    {
                        to_prefetch.push(handle);
                    }
                }
                for (slot, reader) in readers {
                    if self.routed.contains(reader)
                        && let Some(&handle) = cached.outputs.get(*slot)
                        && !to_prefetch.contains(&handle)
                    {
                        to_prefetch.push(handle);
                    }
                }
                for handle in to_prefetch {
                    runtime.prefetch(handle);
                }
            }
        }
        frame.executed.push(node.id.clone());
        frame.ran[at] = true;
        Ok(())
    }

    /// Takes every landed run into the cache; a failed run fails the
    /// evaluation.
    fn land(&mut self, runtime: &mut Runtime) -> Result<Vec<NodeId>, EvaluateError> {
        if self.running.is_empty() {
            return Ok(Vec::new());
        }
        let mut landed = Vec::new();
        let ids: Vec<NodeId> = self.running.keys().cloned().collect();
        for id in ids {
            let Some(outcome) = runtime.poll_run(self.running[&id].run) else {
                continue;
            };
            let running = self.running.remove(&id).expect("listed");
            self.take_landed(&id, running, outcome, runtime)?;
            landed.push(id);
        }
        Ok(landed)
    }

    /// Waits for every run off the frame, takes each into the cache, and
    /// returns the nodes that landed.
    pub fn settle(&mut self, runtime: &mut Runtime) -> Result<Vec<NodeId>, EvaluateError> {
        let mut landed = Vec::new();
        while let Some(id) = self.running.keys().next().cloned() {
            let running = self.running.remove(&id).expect("listed");
            let outcome = runtime.wait_run(running.run);
            self.take_landed(&id, running, outcome, runtime)?;
            landed.push(id);
        }
        Ok(landed)
    }

    /// Whether any node's run is still going.
    pub fn has_running(&self) -> bool {
        !self.running.is_empty()
    }

    /// Whether any fused group is still preparing off the frame.
    pub fn has_pending_fusions(&self) -> bool {
        !self.pending.is_empty()
    }

    fn take_landed(
        &mut self,
        id: &NodeId,
        running: Running,
        outcome: Result<Vec<Handle>, ExecutionError>,
        runtime: &mut Runtime,
    ) -> Result<(), EvaluateError> {
        let outputs = outcome.map_err(|error| EvaluateError::Execution {
            node: id.clone(),
            error,
        })?;
        self.store(
            id,
            running.key,
            outputs,
            running.output_names,
            true,
            runtime,
        );
        Ok(())
    }
}

pub(super) fn release(runtime: &mut Runtime, handle: Handle) {
    // The evaluator owns these handles; a failure means the interface
    // already released one, so the error is ignored.
    let _ = runtime.release(handle);
}

/// The context a domain expression reads: the window's size, while one
/// is open, and its scale.
fn window_context(context: &Context) -> impl Fn(&str) -> Option<Value> + '_ {
    move |name: &str| match name {
        "window" if context.has_window() => Some(Value::Vec2(context.window)),
        "scale" => Some(Value::Float(context.scale)),
        _ => None,
    }
}

/// The graph with each of the externals `missing` names read from its
/// fallback.
fn substitute_fallbacks(graph: &Graph, missing: &[String]) -> Graph {
    let missing: BTreeMap<&str, &Source> = graph
        .fallbacks
        .iter()
        .filter(|(name, _)| missing.contains(name))
        .map(|(name, source)| (name.as_str(), source))
        .collect();
    let swap = |source: &mut Source| {
        if let Source::External(name) = source
            && let Some(fallback) = missing.get(name.as_str())
        {
            *source = (*fallback).clone();
        }
    };
    let mut graph = graph.clone();
    for node in &mut graph.nodes {
        for binding in node.inputs.values_mut() {
            match binding {
                Binding::Now(source) => swap(source),
                Binding::Previous { initial, .. } => swap(initial),
            }
        }
    }
    for (_, source) in &mut graph.outputs {
        swap(source);
    }
    graph
}

/// Whether a run failed for want of room in the Host, which letting go of
/// what the frame is done with may give it.
fn short_of_room(error: &entelechy_kernel::ExecutionError) -> bool {
    matches!(
        error,
        entelechy_kernel::ExecutionError::OverRoom { .. }
            | entelechy_kernel::ExecutionError::Abi(entelechy_abi::AbiError::Host(
                entelechy_abi::HostError::BudgetExceeded { .. }
            ))
    )
}
