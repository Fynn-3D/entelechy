//! Content-addressed Multiverse Runtime over a live [`Session`].
//!
//! Each [`UniverseNode`] is an immutable, content-addressed snapshot of a
//! running world:
//! - its published Kernel laws (`Arc<KernelVersion>`, keyed by `KernelId` and
//!   content-addressed by semantic [`IrHash`])
//! - its graph parameter overrides (`BTreeMap<String, Value>`)
//! - its committed `<~` state ports (`BTreeMap<(NodeId, String), Handle>`),
//!   retained via Host reference counting with **zero Field copies and zero
//!   GPU→CPU downloads**
//! - its frame counter and [`Context`]
//! - its deterministic SHA-256 [`IrHash`] (`world_hash`)
//!
//! Branches are lightweight mutable pointers into this persistent DAG, with
//! `HEAD` tracking the active branch or detached node. Switching universes
//! swaps only changed Kernel versions (`Runtime::reinstate`), parameter
//! overrides, and committed `<~` handles (`Evaluator::install_committed_handles`),
//! keeping static GPU-resident node caches and compiled pipelines warm.
//! Dropping a branch runs mark-and-sweep GC over unreachable nodes and releases
//! their retained Host/GPU references immediately.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
#[cfg(feature = "documents")]
use std::path::Path;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;

#[cfg(feature = "documents")]
use entelechy_documents::store::Store;
use entelechy_graph::{Binding, DomainSpec, Graph, NodeId, ParamValue, Source};
use entelechy_ir::{IrHash, Sha256};
use entelechy_kernel::{
    Context, Generation, Handle, KernelId, KernelVersion, PreparedCacheStats, Value,
};

use crate::Session;
use crate::multiverse_stage::{MultiverseStage, StageConfig};
use crate::session::Backing;

/// Domain separator baked into every multiverse `world_hash` digest.
const WORLD_HASH_TAG: &[u8] = b"entelechy.world.v1\0";

/// Default root branch name created when a multiverse initializes.
pub const DEFAULT_BRANCH: &str = "main";

/// Monotonic immutable identifier of one node in a session's multiverse DAG
/// (`u0`, `u1`, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UniverseId(pub u64);

impl fmt::Display for UniverseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "u{}", self.0)
    }
}

impl FromStr for UniverseId {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let digits = s.strip_prefix('u').unwrap_or(s);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("`{s}` is not a valid universe id (expected `uN`)"));
        }
        digits
            .parse::<u64>()
            .map(Self)
            .map_err(|_| format!("`{s}` is out of range for a universe id"))
    }
}

/// One immutable node in the persistent multiverse DAG.
///
/// Owns one Host reference per entry in `states`, released automatically when
/// the node is garbage-collected or the owning [`Session`] drops.
pub struct UniverseNode {
    /// Unique monotonic id within this session's multiverse.
    pub id: UniverseId,
    /// Primary ancestor node (`None` for the root universe `u0`).
    pub parent: Option<UniverseId>,
    /// Secondary ancestor when this node was produced by merging another
    /// universe into this branch.
    pub merged_from: Option<UniverseId>,
    /// Optional human/AI label describing this universe checkpoint.
    pub label: Option<String>,
    /// Content-addressed SHA-256 digest of laws (`IrHash`), params, graph
    /// topology, committed state handles, frame, and clock.
    pub world_hash: IrHash,
    /// Committed frame counter at this universe state.
    pub frame: u64,
    /// Last evaluated context at this universe state.
    pub context: Context,
    /// Published non-native Kernel versions active in this universe.
    pub kernels: BTreeMap<KernelId, Arc<KernelVersion>>,
    /// Graph parameter overrides active in this universe.
    pub params: BTreeMap<String, Value>,
    /// Committed `<~` state handles retained via Host refcount (zero copies).
    pub states: BTreeMap<(NodeId, String), Handle>,
    /// Workspace key owning this node's document store, compiled [`Graph`], and
    /// warm [`entelechy_graph::Evaluator`] (`"main"` for the root scene, or a
    /// dedicated branch workspace for isolated forks and spawned worlds).
    pub workspace: String,
    /// Hash of the compiled `.esn` graph topology active at this node.
    pub graph_hash: Option<IrHash>,
    /// Scene root path for this universe, when document-backed.
    pub scene_root: Option<PathBuf>,
    /// Snapshot of written overlay documents (`path -> text`) when captured from
    /// an isolated CoW `Kept` branch, enabling full-topology merge and save.
    pub overlay_docs: Option<BTreeMap<PathBuf, Arc<String>>>,
}

/// Structural-sharing memory telemetry across every live node in the multiverse.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MultiverseSharing {
    /// Distinct Host/GPU Field handles retained across all universe nodes.
    pub unique_handles: usize,
    /// Total `(universe, state_port)` handle references across all nodes.
    pub total_handle_refs: usize,
    /// Distinct handles structurally shared by two or more universe nodes.
    pub shared_handles: usize,
    /// Total bytes if every universe owned private deep copies of its state.
    pub logical_bytes: u64,
    /// Actual physical Host + GPU bytes retained across all unique handles.
    pub physical_bytes: u64,
    /// Bytes saved via Copy-on-Write structural sharing (`logical - physical`).
    pub saved_bytes: u64,
    /// `logical_bytes / physical_bytes` (`1.0` when no state fields exist).
    pub sharing_ratio: f64,
}

/// Compact summary of one [`UniverseNode`].
#[derive(Clone, Debug, PartialEq)]
pub struct UniverseSummary {
    /// Node id (`u0`, `u1`, ...).
    pub id: UniverseId,
    /// Primary parent id.
    pub parent: Option<UniverseId>,
    /// Secondary parent id for merge commits.
    pub merged_from: Option<UniverseId>,
    /// Optional checkpoint label.
    pub label: Option<String>,
    /// Content-addressed world digest.
    pub world_hash: IrHash,
    /// Committed frame count.
    pub frame: u64,
    /// Session time in seconds.
    pub time: f64,
    /// Number of published non-native Kernels in this universe.
    pub kernel_count: usize,
    /// Number of graph parameter overrides in this universe.
    pub param_count: usize,
    /// Number of committed `<~` state ports retained by this universe.
    pub state_ports: usize,
    /// Branch names currently pointing at this node.
    pub branches: Vec<String>,
    /// Workspace key owning this universe's `.esn` topology and document store.
    pub workspace: String,
    /// Scene root display path, when document-backed.
    pub scene_root: Option<String>,
    /// Whether this universe runs over a private CoW overlay or independent
    /// project directory distinct from `"main"`.
    pub isolated: bool,
}

/// Overview of the active multiverse (`op: "universe", action: "status"`).
#[derive(Clone, Debug, PartialEq)]
pub struct MultiverseStatus {
    /// Active branch name, or `None` when on a detached `UniverseId`.
    pub head_branch: Option<String>,
    /// Active node id at `HEAD`.
    pub head_node: UniverseId,
    /// World hash of the `HEAD` node.
    pub head_world_hash: IrHash,
    /// Whether the live session has uncommitted ticks, param edits, or law
    /// changes beyond `head_node`.
    pub head_dirty: bool,
    /// Total immutable nodes currently retained in the DAG.
    pub node_count: usize,
    /// Every named branch and its tip summary.
    pub branches: BTreeMap<String, UniverseSummary>,
    /// CoW structural sharing telemetry across the entire DAG.
    pub sharing: MultiverseSharing,
    /// Semantic `IrHash` compiled pipeline cache telemetry from `Runtime`.
    pub prepared_cache: PreparedCacheStats,
}

/// Complete multiverse DAG listing (`op: "universe", action: "tree"`).
#[derive(Clone, Debug, PartialEq)]
pub struct MultiverseTree {
    /// Active branch name, if attached.
    pub head_branch: Option<String>,
    /// Active node id at `HEAD`.
    pub head_node: UniverseId,
    /// Whether live session state has moved past `head_node`.
    pub head_dirty: bool,
    /// Branch tips (`name -> UniverseId`).
    pub branches: BTreeMap<String, UniverseId>,
    /// Every live node in chronological `UniverseId` order.
    pub nodes: Vec<UniverseSummary>,
    /// CoW structural sharing telemetry across the entire DAG.
    pub sharing: MultiverseSharing,
}

/// One Kernel whose semantic IR changed between two universes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelDiff {
    /// Kernel id.
    pub id: KernelId,
    /// Semantic hash in `from`.
    pub from_hash: Option<IrHash>,
    /// Semantic hash in `to`.
    pub to_hash: Option<IrHash>,
    /// Runtime generation in `from`.
    pub from_generation: Generation,
    /// Runtime generation in `to`.
    pub to_generation: Generation,
}

/// One Kernel republished under a new generation while keeping the exact same
/// semantic [`IrHash`] (alpha-equivalent law).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelAlphaEquiv {
    /// Kernel id.
    pub id: KernelId,
    /// Shared semantic IR hash.
    pub hash: IrHash,
    /// Generation in `from`.
    pub from_generation: Generation,
    /// Generation in `to`.
    pub to_generation: Generation,
}

/// One committed `<~` state port whose Field handle diverged between two
/// universes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateDivergence {
    /// Port key (`node.port`).
    pub port: String,
    /// Handle in `from`.
    pub from_handle: Handle,
    /// Handle in `to`.
    pub to_handle: Handle,
    /// Physical bytes of `to_handle` (Host + device).
    pub to_bytes: u64,
}

/// Structural and semantic comparison between two universes.
#[derive(Clone, Debug, PartialEq)]
pub struct UniverseDiff {
    /// Baseline universe summary.
    pub from: UniverseSummary,
    /// Target universe summary.
    pub to: UniverseSummary,
    /// Whether `from.world_hash == to.world_hash`.
    pub same_world: bool,
    /// Kernels present only in `to`.
    pub kernels_added: Vec<(KernelId, Option<IrHash>)>,
    /// Kernels present only in `from`.
    pub kernels_removed: Vec<(KernelId, Option<IrHash>)>,
    /// Kernels present in both with different semantic [`IrHash`].
    pub kernels_changed: Vec<KernelDiff>,
    /// Kernels republished with different generation/source but identical
    /// semantic [`IrHash`].
    pub kernels_alpha_equivalent: Vec<KernelAlphaEquiv>,
    /// Kernels identical in both universes (same version).
    pub kernels_unchanged: usize,
    /// Parameter overrides present only in `to`.
    pub params_added: BTreeMap<String, Value>,
    /// Parameter overrides present only in `from`.
    pub params_removed: BTreeMap<String, Value>,
    /// Parameter overrides whose value changed: `(name, from, to)`.
    pub params_changed: Vec<(String, Value, Value)>,
    /// `<~` state ports pointing to the exact same CoW [`Handle`] (zero copy).
    pub states_shared: Vec<String>,
    /// `<~` state ports whose handles diverged.
    pub states_diverged: Vec<StateDivergence>,
    /// `<~` state ports present only in `to`.
    pub states_added: Vec<String>,
    /// `<~` state ports present only in `from`.
    pub states_removed: Vec<String>,
    /// Total bytes structurally shared via identical CoW handles between
    /// `from` and `to`.
    pub cow_shared_bytes: u64,
}

/// Result of advancing a universe branch by one or more frames.
#[derive(Clone, Debug, PartialEq)]
pub struct UniverseStepResult {
    /// Name of the branch that was stepped.
    pub branch: String,
    /// Newly committed universe node on `branch`.
    pub node: UniverseSummary,
    /// Number of frames evaluated.
    pub steps_ran: u64,
    /// Previous active branch restored after stepping a non-`HEAD` branch, if
    /// `checkout` was `false`.
    pub restored_head: Option<String>,
    /// Updated multiverse sharing telemetry.
    pub sharing: MultiverseSharing,
}

/// Result of dropping a branch and garbage-collecting unreachable nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct UniverseDropResult {
    /// Branch removed.
    pub dropped_branch: String,
    /// Unreachable nodes freed by mark-and-sweep GC.
    pub freed_nodes: usize,
    /// Retained Host handles released from freed nodes.
    pub released_handles: usize,
    /// Updated multiverse sharing telemetry.
    pub sharing: MultiverseSharing,
}

/// Parameters for spawning a new full-topology universe branch inside the
/// active [`Session`] (`op: "universe", action: "spawn"`).
#[derive(Clone, Debug, Default)]
pub struct UniverseSpawnRequest {
    /// New unique branch name (e.g. `"dig_voxel"`, `"rhythm"`).
    pub name: String,
    /// Optional path to an existing `.esn` scene file on disk.
    pub scene: Option<PathBuf>,
    /// Optional dedicated project directory to create or mount on disk.
    pub dir: Option<PathBuf>,
    /// Optional inline `.esn` scene text (pure RAM universe when `scene`/`dir` omitted).
    pub text: Option<String>,
    /// Optional sibling documents `(relative_path, text)` written into the branch store.
    pub documents: Vec<(PathBuf, String)>,
    /// When `true` with `scene`/`dir`, keeps disk read-only under a private CoW `Kept` overlay.
    pub overlay: bool,
    /// Whether to switch active `HEAD` to the spawned branch immediately.
    pub checkout: bool,
    /// Whether to mount the spawned branch onto the live Multiverse Stage grid.
    pub stage: bool,
    /// Optional human/AI label for the initial checkpoint node.
    pub label: Option<String>,
}

/// Result of materializing a universe branch's documents to disk
/// (`op: "universe", action: "save"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniverseSaveResult {
    /// Branch materialized.
    pub branch: String,
    /// Target directory written on disk.
    pub directory: PathBuf,
    /// Relative paths of every written `.esn`/`.ent`/`.replay` file.
    pub written: Vec<String>,
}

/// Private document backing + warm [`entelechy_graph::Evaluator`] for one
/// full-topology universe branch.
///
/// While this workspace is active on [`Session`], `backing` and `evaluator` are
/// `None` because they live directly in `Session.backing` and `Session.evaluator`
/// via O(1) swaps.
pub(crate) struct BranchWorkspace {
    backing: Option<Backing>,
    evaluator: Option<entelechy_graph::Evaluator>,
    #[cfg(feature = "documents")]
    overlay: Option<Arc<entelechy_documents::store::Kept>>,
    last_output: Option<Handle>,
    last_frame_ms: f64,
    last_error: Option<String>,
}

impl Default for BranchWorkspace {
    fn default() -> Self {
        Self {
            backing: None,
            evaluator: None,
            #[cfg(feature = "documents")]
            overlay: None,
            last_output: None,
            last_frame_ms: 0.0,
            last_error: None,
        }
    }
}

/// Persistent multiverse DAG stored inside [`Session`].
#[derive(Default)]
pub(crate) struct Multiverse {
    next_id: u64,
    nodes: BTreeMap<UniverseId, UniverseNode>,
    branches: BTreeMap<String, UniverseId>,
    head_branch: Option<String>,
    head_node: Option<UniverseId>,
    /// Workspace key currently installed into `Session.backing` and `Session.evaluator`.
    active_workspace: String,
    /// Registered workspaces keyed by workspace name (`"main"`, `"dig_sand"`, ...).
    workspaces: BTreeMap<String, BranchWorkspace>,
    /// Live Multiverse Stage split-screen state.
    pub(crate) stage: MultiverseStage,
}

impl Multiverse {
    pub(crate) fn is_active(&self) -> bool {
        !self.nodes.is_empty()
    }

    pub(crate) fn has_branch(&self, name: &str) -> bool {
        self.branches.contains_key(name)
    }

    pub(crate) fn current_head_branch(&self) -> Option<&str> {
        self.head_branch.as_deref()
    }

    pub(crate) fn branch_names(&self) -> Vec<String> {
        self.branches.keys().cloned().collect()
    }

    pub(crate) fn branch_tip_summary(&self, branch: &str) -> Option<(String, Option<String>)> {
        let id = self.branches.get(branch)?;
        let node = self.nodes.get(id)?;
        let root = node
            .scene_root
            .as_ref()
            .and_then(|p| {
                p.parent()
                    .and_then(|d| d.file_name())
                    .or_else(|| p.file_name())
            })
            .map(|s| s.to_string_lossy().into_owned());
        Some((node.world_hash.short(), root))
    }

    pub(crate) fn workspace_telemetry(&self, branch: &str) -> (f64, Option<String>) {
        let ws_key = self
            .branches
            .get(branch)
            .and_then(|id| self.nodes.get(id))
            .map(|n| n.workspace.as_str())
            .unwrap_or(branch);
        self.workspaces
            .get(ws_key)
            .map(|ws| (ws.last_frame_ms, ws.last_error.clone()))
            .unwrap_or((0.0, None))
    }

    pub(crate) fn record_workspace_telemetry(
        &mut self,
        branch: &str,
        frame_ms: f64,
        error: Option<String>,
    ) {
        let ws_key = self
            .branches
            .get(branch)
            .and_then(|id| self.nodes.get(id))
            .map(|n| n.workspace.clone())
            .unwrap_or_else(|| branch.to_owned());
        let ws = self.workspaces.entry(ws_key).or_default();
        ws.last_frame_ms = frame_ms;
        ws.last_error = error;
    }

    pub(crate) fn cached_tile_output(&self, branch: &str) -> Option<(Handle, f64, Option<String>)> {
        let ws_key = self
            .branches
            .get(branch)
            .and_then(|id| self.nodes.get(id))
            .map(|n| n.workspace.as_str())
            .unwrap_or(branch);
        let ws = self.workspaces.get(ws_key)?;
        ws.last_output
            .map(|h| (h, ws.last_frame_ms, ws.last_error.clone()))
    }

    /// Iterates `(owner_label, handle)` for every state handle retained by any
    /// universe node or cached stage tile, used by [`Session::memory_map`].
    pub(crate) fn held_handles(&self) -> Vec<(String, Handle)> {
        let mut out = Vec::new();
        for node in self.nodes.values() {
            for ((n, p), &h) in &node.states {
                out.push((format!("{}:{}.{}", node.id, n, p), h));
            }
        }
        for (ws_name, ws) in &self.workspaces {
            if let Some(h) = ws.last_output {
                out.push((format!("stage:{ws_name}"), h));
            }
        }
        out
    }

    pub(crate) fn head_info(&self) -> Option<(Option<&str>, UniverseId, IrHash, usize, usize)> {
        let head = self.head_node?;
        let node = self.nodes.get(&head)?;
        Some((
            self.head_branch.as_deref(),
            head,
            node.world_hash,
            self.branches.len(),
            self.nodes.len(),
        ))
    }

    fn alloc_id(&mut self) -> UniverseId {
        let id = UniverseId(self.next_id);
        self.next_id += 1;
        id
    }

    fn branches_at(&self, id: UniverseId) -> Vec<String> {
        self.branches
            .iter()
            .filter(|&(_, &tip)| tip == id)
            .map(|(name, _)| name.clone())
            .collect()
    }

    fn summary(&self, node: &UniverseNode) -> UniverseSummary {
        let isolated = node.workspace != DEFAULT_BRANCH;
        UniverseSummary {
            id: node.id,
            parent: node.parent,
            merged_from: node.merged_from,
            label: node.label.clone(),
            world_hash: node.world_hash,
            frame: node.frame,
            time: node.context.time,
            kernel_count: node.kernels.len(),
            param_count: node.params.len(),
            state_ports: node.states.len(),
            branches: self.branches_at(node.id),
            workspace: node.workspace.clone(),
            scene_root: node.scene_root.as_ref().map(|p| p.display().to_string()),
            isolated,
        }
    }

    fn resolve_target(&self, target: &str) -> Result<(Option<String>, UniverseId), String> {
        if let Some(&id) = self.branches.get(target) {
            return Ok((Some(target.to_owned()), id));
        }
        if let Ok(id) = target.parse::<UniverseId>()
            && self.nodes.contains_key(&id)
        {
            return Ok((None, id));
        }
        let known: Vec<&str> = self.branches.keys().map(String::as_str).collect();
        Err(format!(
            "unknown universe `{target}`; live branches are [{}]",
            known.join(", ")
        ))
    }

    /// Collects every node unreachable from any branch tip or `head_node` and
    /// removes them along with unreferenced workspaces, returning
    /// `(freed_nodes, handles_to_release, evaluators_to_clear)`.
    fn gc(&mut self) -> (usize, Vec<Handle>, Vec<entelechy_graph::Evaluator>) {
        let mut reachable = BTreeSet::new();
        let mut queue = VecDeque::new();
        for &tip in self.branches.values() {
            if reachable.insert(tip) {
                queue.push_back(tip);
            }
        }
        if let Some(head) = self.head_node
            && reachable.insert(head)
        {
            queue.push_back(head);
        }
        while let Some(id) = queue.pop_front() {
            if let Some(node) = self.nodes.get(&id) {
                for anc in [node.parent, node.merged_from].into_iter().flatten() {
                    if reachable.insert(anc) {
                        queue.push_back(anc);
                    }
                }
            }
        }
        let dead: Vec<UniverseId> = self
            .nodes
            .keys()
            .copied()
            .filter(|id| !reachable.contains(id))
            .collect();
        let mut to_release = Vec::new();
        for id in &dead {
            if let Some(node) = self.nodes.remove(id) {
                to_release.extend(node.states.into_values());
            }
        }
        let mut used_ws: BTreeSet<String> =
            self.nodes.values().map(|n| n.workspace.clone()).collect();
        if !self.active_workspace.is_empty() {
            used_ws.insert(self.active_workspace.clone());
        }
        let dead_ws: Vec<String> = self
            .workspaces
            .keys()
            .filter(|k| !used_ws.contains(*k))
            .cloned()
            .collect();
        let mut evaluators = Vec::new();
        for ws_key in dead_ws {
            if let Some(ws) = self.workspaces.remove(&ws_key) {
                if let Some(h) = ws.last_output {
                    to_release.push(h);
                }
                if let Some(ev) = ws.evaluator {
                    evaluators.push(ev);
                }
            }
        }
        (dead.len(), to_release, evaluators)
    }

    fn take_all_resources(&mut self) -> (Vec<Handle>, Vec<entelechy_graph::Evaluator>) {
        let nodes = std::mem::take(&mut self.nodes);
        let workspaces = std::mem::take(&mut self.workspaces);
        self.branches.clear();
        self.head_branch = None;
        self.head_node = None;
        self.active_workspace.clear();
        self.stage = MultiverseStage::default();
        self.next_id = 0;
        let mut handles: Vec<Handle> = nodes
            .into_values()
            .flat_map(|node| node.states.into_values())
            .collect();
        let mut evaluators = Vec::new();
        for ws in workspaces.into_values() {
            if let Some(h) = ws.last_output {
                handles.push(h);
            }
            if let Some(ev) = ws.evaluator {
                evaluators.push(ev);
            }
        }
        (handles, evaluators)
    }
}

impl Session {
    /// Whether this session has initialized a multiverse DAG.
    pub fn multiverse_active(&self) -> bool {
        self.multiverse.is_active()
    }

    /// Releases every Host/GPU handle retained by the multiverse DAG and resets
    /// it to empty. Called automatically when [`Session`] drops.
    pub fn multiverse_clear(&mut self) {
        let (handles, mut evaluators) = self.multiverse.take_all_resources();
        for ev in &mut evaluators {
            ev.clear(&mut self.runtime);
        }
        for handle in handles {
            let _ = self.runtime.release(handle);
        }
    }

    /// Retains `handle` as the cached primary picture output of `branch` for
    /// zero-readback Multiverse Stage presentation, releasing any prior handle.
    pub(crate) fn multiverse_cache_tile_output(&mut self, branch: &str, handle: Handle) {
        let ws_key = self
            .multiverse
            .branches
            .get(branch)
            .and_then(|id| self.multiverse.nodes.get(id))
            .map(|n| n.workspace.clone())
            .unwrap_or_else(|| branch.to_owned());
        if self
            .multiverse
            .workspaces
            .get(&ws_key)
            .and_then(|ws| ws.last_output)
            == Some(handle)
        {
            return;
        }
        if self.runtime.retain(handle).is_err() {
            return;
        }
        let old = {
            let ws = self.multiverse.workspaces.entry(ws_key).or_default();
            ws.last_output.replace(handle)
        };
        if let Some(prev) = old {
            let _ = self.runtime.release(prev);
        }
    }

    /// Invalidates the cached Multiverse Stage output of `branch` so even a
    /// `Frozen` background tile refreshes cleanly after an AI mutation.
    pub(crate) fn multiverse_invalidate_tile_output(&mut self, branch: &str) {
        let ws_key = self
            .multiverse
            .branches
            .get(branch)
            .and_then(|id| self.multiverse.nodes.get(id))
            .map(|n| n.workspace.clone())
            .unwrap_or_else(|| branch.to_owned());
        let old = self
            .multiverse
            .workspaces
            .get_mut(&ws_key)
            .and_then(|ws| ws.last_output.take());
        if let Some(prev) = old {
            let _ = self.runtime.release(prev);
        }
    }

    /// Returns multiverse overview, bootstrapping `u0` on `main` if not yet
    /// initialized. Does not auto-commit live uncommitted edits so status stays
    /// read-only once active.
    pub fn universe_status(&mut self) -> Result<MultiverseStatus, String> {
        self.ensure_multiverse()?;
        let head_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        let head_world_hash = self.multiverse.nodes[&head_node].world_hash;
        let head_dirty = self.is_live_dirty_against(head_node);
        let branches: BTreeMap<String, UniverseSummary> = self
            .multiverse
            .branches
            .iter()
            .map(|(name, &id)| {
                let summary = self.multiverse.summary(&self.multiverse.nodes[&id]);
                (name.clone(), summary)
            })
            .collect();
        Ok(MultiverseStatus {
            head_branch: self.multiverse.head_branch.clone(),
            head_node,
            head_world_hash,
            head_dirty,
            node_count: self.multiverse.nodes.len(),
            branches,
            sharing: self.compute_sharing(),
            prepared_cache: self.runtime.prepared_cache_stats(),
        })
    }

    /// Returns the complete multiverse DAG (`op: "universe", action: "tree"`).
    pub fn universe_tree(&mut self) -> Result<MultiverseTree, String> {
        self.ensure_multiverse()?;
        let head_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        let head_dirty = self.is_live_dirty_against(head_node);
        let nodes = self
            .multiverse
            .nodes
            .values()
            .map(|node| self.multiverse.summary(node))
            .collect();
        Ok(MultiverseTree {
            head_branch: self.multiverse.head_branch.clone(),
            head_node,
            head_dirty,
            branches: self.multiverse.branches.clone(),
            nodes,
            sharing: self.compute_sharing(),
        })
    }

    /// Commits the live session state onto the active branch (or detached HEAD)
    /// as a new immutable [`UniverseNode`] if anything changed, or updates the
    /// checkpoint if already clean. Zero Field copies and zero GPU downloads.
    pub fn universe_commit(&mut self, label: Option<String>) -> Result<UniverseSummary, String> {
        self.ensure_multiverse()?;
        let id = self.commit_live_head(label, false)?;
        Ok(self.multiverse.summary(&self.multiverse.nodes[&id]))
    }

    /// Forks a new named universe branch `name` from `from` (branch name or
    /// `uN`; defaults to current `HEAD`) with zero Field copies.
    ///
    /// When `params` or `label` is provided, creates a child [`UniverseNode`]
    /// inheriting all CoW GPU-resident state handles and laws with the new
    /// parameter overrides applied. Otherwise points `name` directly at the
    /// source node (zero extra node allocations).
    pub fn universe_fork(
        &mut self,
        name: &str,
        from: Option<&str>,
        label: Option<String>,
        params: Option<&BTreeMap<String, Value>>,
        checkout: bool,
    ) -> Result<UniverseSummary, String> {
        self.universe_fork_ext(name, from, label, params, checkout, false, false)
    }

    /// Forks a new named universe branch with optional private CoW document
    /// isolation (`isolate: true`, so subsequent `.esn`/`.ent` edits never
    /// touch disk or sibling branches) and optional Multiverse Stage mounting
    /// (`stage: true`).
    #[allow(clippy::too_many_arguments)]
    pub fn universe_fork_ext(
        &mut self,
        name: &str,
        from: Option<&str>,
        label: Option<String>,
        params: Option<&BTreeMap<String, Value>>,
        checkout: bool,
        isolate: bool,
        stage: bool,
    ) -> Result<UniverseSummary, String> {
        validate_branch_name(name)?;
        self.ensure_multiverse()?;
        if self.multiverse.branches.contains_key(name) {
            return Err(format!("branch `{name}` already exists"));
        }
        // Auto-commit any uncommitted live progress on HEAD before branching so
        // forking from HEAD captures what the caller sees right now.
        self.sync_head_if_dirty()?;

        let base_id = match from {
            Some(target) => self.multiverse.resolve_target(target)?.1,
            None => self
                .multiverse
                .head_node
                .ok_or_else(|| "multiverse has no active HEAD".to_owned())?,
        };

        let validated_overrides = match params {
            Some(overrides) if !overrides.is_empty() => {
                Some(self.validate_param_overrides(overrides)?)
            }
            _ => None,
        };

        let tip_id = if validated_overrides.is_some() || label.is_some() {
            let base = &self.multiverse.nodes[&base_id];
            let mut next_params = base.params.clone();
            if let Some(overrides) = validated_overrides {
                for (k, v) in overrides {
                    next_params.insert(k, v);
                }
            }
            let next_kernels = base.kernels.clone();
            let frame = base.frame;
            let context = base.context;
            let workspace = base.workspace.clone();
            let graph_hash = base.graph_hash;
            let scene_root = base.scene_root.clone();
            let overlay_docs = base.overlay_docs.clone();
            let base_states: Vec<((NodeId, String), Handle)> =
                base.states.iter().map(|(k, &h)| (k.clone(), h)).collect();

            // Retain every committed state handle zero-copy; roll back on error.
            let mut retained = Vec::with_capacity(base_states.len());
            let mut next_states = BTreeMap::new();
            for (key, handle) in base_states {
                if let Err(err) = self.runtime.retain(handle) {
                    for h in retained {
                        let _ = self.runtime.release(h);
                    }
                    return Err(format!("failed to retain state handle: {err}"));
                }
                retained.push(handle);
                next_states.insert(key, handle);
            }

            let world_hash =
                self.compute_world_hash(frame, context, &next_kernels, &next_params, &next_states);
            let new_id = self.multiverse.alloc_id();
            self.multiverse.nodes.insert(
                new_id,
                UniverseNode {
                    id: new_id,
                    parent: Some(base_id),
                    merged_from: None,
                    label,
                    world_hash,
                    frame,
                    context,
                    kernels: next_kernels,
                    params: next_params,
                    states: next_states,
                    workspace,
                    graph_hash,
                    scene_root,
                    overlay_docs,
                },
            );
            new_id
        } else {
            base_id
        };

        self.multiverse.branches.insert(name.to_owned(), tip_id);
        if isolate {
            self.isolate_branch_workspace(name)?;
        }
        let final_tip = self.multiverse.branches[name];
        if checkout {
            self.install_universe_node(final_tip)?;
            self.multiverse.head_branch = Some(name.to_owned());
            self.multiverse.head_node = Some(final_tip);
        }
        if stage {
            let _ = self.universe_stage(StageConfig {
                add: Some(name.to_owned()),
                ..StageConfig::default()
            });
        }
        Ok(self.multiverse.summary(&self.multiverse.nodes[&final_tip]))
    }

    /// Spawns a new full-topology universe branch (`op: "universe", action: "spawn"`)
    /// with its own `.esn` graph, document store (either an independent project
    /// directory on disk or a zero-disk RAM `Kept` overlay), and warm
    /// [`entelechy_graph::Evaluator`], sharing the active `Session`'s GPU device,
    /// Host memory, and `IrHash` pipeline cache.
    #[cfg(feature = "documents")]
    pub fn universe_spawn(&mut self, req: UniverseSpawnRequest) -> Result<UniverseSummary, String> {
        validate_branch_name(&req.name)?;
        self.ensure_multiverse()?;
        if self.multiverse.branches.contains_key(&req.name) {
            return Err(format!("branch `{}` already exists", req.name));
        }
        self.sync_head_if_dirty()?;

        let prev_branch = self.multiverse.head_branch.clone();
        let prev_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;

        // Collect package search directories from the active session or env so
        // spawned universes can immediately `use` all 20 standard `.entpkg` packages.
        let mut packages = match &self.backing {
            Backing::Documents(docs) => docs.scene.store().packages().to_vec(),
            Backing::Bundled(_) => Vec::new(),
        };
        if packages.is_empty() {
            packages = crate::environment_packages();
        }

        let (store, overlay, root): (
            Arc<dyn Store>,
            Option<Arc<entelechy_documents::store::Kept>>,
            PathBuf,
        ) = if let Some(scene_path) = &req.scene {
            let resolved = if scene_path.is_dir() {
                scene_path.join("scene.esn")
            } else {
                scene_path.clone()
            };
            let disk = Arc::new(entelechy_documents::store::Disk::with_packages(packages));
            let base: Arc<dyn Store> = disk;
            if req.overlay {
                let kept = Arc::new(entelechy_documents::store::Kept::new(base));
                let s: Arc<dyn Store> = kept.clone();
                (s, Some(kept), resolved)
            } else {
                (base, None, resolved)
            }
        } else if let Some(dir_path) = &req.dir {
            let root = dir_path.join("scene.esn");
            let disk = Arc::new(entelechy_documents::store::Disk::with_packages(packages));
            let base: Arc<dyn Store> = disk;
            if req.overlay {
                let kept = Arc::new(entelechy_documents::store::Kept::new(base));
                let s: Arc<dyn Store> = kept.clone();
                (s, Some(kept), root)
            } else {
                (base, None, root)
            }
        } else {
            let virtual_dir = std::env::temp_dir()
                .join("entelechy-universe")
                .join(format!(
                    "{}-{}",
                    std::process::id(),
                    req.name.replace('/', "_")
                ));
            let root = virtual_dir.join("scene.esn");
            let disk = Arc::new(entelechy_documents::store::Disk::with_packages(packages));
            let kept = Arc::new(entelechy_documents::store::Kept::new(disk));
            let s: Arc<dyn Store> = kept.clone();
            (s, Some(kept), root)
        };

        // Write optional sibling documents and root scene text into the new store.
        let home = root.parent().unwrap_or(Path::new("."));
        for (rel, text) in &req.documents {
            let target = if rel.is_absolute() {
                rel.clone()
            } else {
                home.join(rel)
            };
            store
                .write(&target, text.as_bytes())
                .map_err(|e| format!("{}: {e}", target.display()))?;
        }
        if let Some(scene_text) = &req.text {
            store
                .write(&root, scene_text.as_bytes())
                .map_err(|e| format!("{}: {e}", root.display()))?;
        } else if store.kind(&root).is_none() {
            const BLANK_UNIVERSE_SCENE: &str = "\
node void: kernel {\n\
    requires { field.write; }\n\
    output result: Image;\n\
    domain = vec2(64, 64);\n\
    compute { return vec4(0.03, 0.035, 0.045, 1.0); }\n\
}\n\
output result <- void.result;\n";
            store
                .write(&root, BLANK_UNIVERSE_SCENE.as_bytes())
                .map_err(|e| format!("{}: {e}", root.display()))?;
        }

        let new_backing = Self::make_docs_backing(store, &root, None);
        let ws_key = req.name.clone();
        self.multiverse.workspaces.insert(
            ws_key.clone(),
            BranchWorkspace {
                backing: Some(new_backing),
                evaluator: Some(entelechy_graph::Evaluator::new()),
                overlay,
                last_output: None,
                last_frame_ms: 0.0,
                last_error: None,
            },
        );

        // Swap into the new workspace, sync its scene & Kernels, and capture its root UniverseNode.
        let spawned = (|| -> Result<UniverseId, String> {
            self.switch_workspace_to(&ws_key)?;
            // Retire non-native Kernels from previous workspace before syncing the new world
            // so the spawned universe captures only its own Kernel laws cleanly.
            let clear_diff: Vec<(KernelId, Option<Arc<KernelVersion>>)> = self
                .runtime
                .kernels()
                .filter(|v| v.native().is_none())
                .map(|v| (v.id().clone(), None))
                .collect();
            if !clear_diff.is_empty() {
                self.runtime.reinstate(clear_diff);
            }
            self.eval_frames = 0;
            self.last_context = Context::default();
            self.has_evaluated = false;
            self.last_report = None;
            self.failing = None;
            let events = self.sync_settled();
            if self.graph().is_none() {
                let why = events
                    .iter()
                    .find_map(|e| match e {
                        crate::Event::SceneRejected(d) => Some(d.to_string()),
                        crate::Event::Rejected { path, error } => {
                            Some(format!("{}: {error}", path.display()))
                        }
                        _ => None,
                    })
                    .or_else(|| self.why_no_scene())
                    .unwrap_or_else(|| format!("spawned universe `{}` failed to load", req.name));
                return Err(why);
            }
            let label = req
                .label
                .clone()
                .or_else(|| Some(format!("spawn {}", req.name)));
            self.capture_live_as_node(None, None, label)
        })();

        match spawned {
            Ok(node_id) => {
                self.multiverse.branches.insert(req.name.clone(), node_id);
                if req.checkout {
                    self.multiverse.head_branch = Some(req.name.clone());
                    self.multiverse.head_node = Some(node_id);
                } else {
                    self.install_universe_node(prev_node)?;
                    self.multiverse.head_branch = prev_branch;
                    self.multiverse.head_node = Some(prev_node);
                }
                if req.stage {
                    let _ = self.universe_stage(StageConfig {
                        add: Some(req.name.clone()),
                        ..StageConfig::default()
                    });
                }
                Ok(self.multiverse.summary(&self.multiverse.nodes[&node_id]))
            }
            Err(err) => {
                // Roll back cleanly to previous HEAD and drop the failed workspace.
                let _ = self.install_universe_node(prev_node);
                self.multiverse.head_branch = prev_branch;
                self.multiverse.head_node = Some(prev_node);
                if let Some(mut ws) = self.multiverse.workspaces.remove(&ws_key) {
                    if let Some(mut ev) = ws.evaluator.take() {
                        ev.clear(&mut self.runtime);
                    }
                    if let Some(h) = ws.last_output.take() {
                        let _ = self.runtime.release(h);
                    }
                }
                Err(err)
            }
        }
    }

    /// Ensures `branch` owns its own isolated CoW `Kept` document workspace so
    /// subsequent `.esn`/`.ent` `compose` edits never mutate disk or sibling
    /// branches sharing `"main"`'s workspace.
    #[cfg(feature = "documents")]
    pub fn ensure_branch_isolated(&mut self, branch: &str) -> Result<(), String> {
        self.ensure_multiverse()?;
        if !self.multiverse.branches.contains_key(branch) {
            return Err(format!("unknown universe branch `{branch}`"));
        }
        let tip_id = self.multiverse.branches[branch];
        let ws_key = self.multiverse.nodes[&tip_id].workspace.clone();
        // Already isolated if its workspace is dedicated exclusively to `branch`.
        let shared_with_other = self
            .multiverse
            .branches
            .iter()
            .any(|(other_name, &other_tip)| {
                other_name != branch && self.multiverse.nodes[&other_tip].workspace == ws_key
            });
        if branch == DEFAULT_BRANCH {
            return Ok(());
        }
        if ws_key == branch && !shared_with_other {
            return Ok(());
        }
        self.isolate_branch_workspace(branch)
    }

    /// Ensures `branch` owns its own isolated workspace (no-op on bundled sessions).
    #[cfg(not(feature = "documents"))]
    pub fn ensure_branch_isolated(&mut self, _branch: &str) -> Result<(), String> {
        Ok(())
    }

    /// Executes `f(self)` scoped to universe branch `branch` without stealing
    /// the human's active `HEAD` branch (unless `branch` is already `HEAD`).
    ///
    /// When `isolate_for_compose` is `true`, automatically promotes a forked
    /// branch sharing another branch's workspace into its own CoW `Kept`
    /// document overlay before invoking `f`, ensuring concurrent multi-agent
    /// edits never clobber sibling universes or disk.
    pub fn with_universe<T>(
        &mut self,
        branch: &str,
        isolate_for_compose: bool,
        f: impl FnOnce(&mut Session) -> T,
    ) -> Result<T, String> {
        self.ensure_multiverse()?;
        if !self.multiverse.branches.contains_key(branch) {
            let known = self.multiverse.branch_names();
            return Err(format!(
                "unknown universe `{branch}`; live branches are [{}]",
                known.join(", ")
            ));
        }

        if isolate_for_compose {
            self.ensure_branch_isolated(branch)?;
        }

        let same_as_head = self.multiverse.head_branch.as_deref() == Some(branch);
        if same_as_head {
            let result = f(self);
            let _ = self.sync_head_if_dirty();
            self.multiverse_invalidate_tile_output(branch);
            return Ok(result);
        }

        self.sync_head_if_dirty()?;
        let prev_branch = self.multiverse.head_branch.clone();
        let prev_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        let target_tip = self.multiverse.branches[branch];

        self.install_universe_node(target_tip)?;
        self.multiverse.head_branch = Some(branch.to_owned());
        self.multiverse.head_node = Some(target_tip);

        let result = f(self);

        let _ = self.sync_head_if_dirty();
        self.multiverse_invalidate_tile_output(branch);

        // Restore previous HEAD cleanly.
        self.install_universe_node(prev_node)?;
        self.multiverse.head_branch = prev_branch;
        self.multiverse.head_node = Some(prev_node);
        Ok(result)
    }

    /// Materializes a universe branch's documents (including CoW overlay edits
    /// and in-memory `publish`ed Kernel sources) onto disk in `dir` (or the
    /// branch's own root directory when `dir` is `None`).
    #[cfg(feature = "documents")]
    pub fn universe_save(
        &mut self,
        target: Option<&str>,
        dir: Option<&Path>,
    ) -> Result<UniverseSaveResult, String> {
        self.ensure_multiverse()?;
        let branch = match target {
            Some(name) => name.to_owned(),
            None => self
                .multiverse
                .head_branch
                .clone()
                .ok_or_else(|| "detached HEAD: specify `target` branch to save".to_owned())?,
        };
        self.with_universe(&branch, false, |session| {
            let Backing::Documents(docs) = &session.backing else {
                return Err("cannot save documents from a bundled session".into());
            };
            let root = docs.scene.root().to_path_buf();
            let base_dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
            let dest_dir = dir
                .map(Path::to_path_buf)
                .unwrap_or_else(|| base_dir.clone());

            let mut to_write: BTreeMap<String, String> = BTreeMap::new();
            if let Ok(snap) = session.project_documents(true) {
                for doc in snap.documents {
                    to_write.insert(doc.relative, doc.text);
                }
            }
            if let Some(root_text) = docs.scene.text() {
                let rel = root
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "scene.esn".to_owned());
                to_write.entry(rel).or_insert_with(|| root_text.to_owned());
            }
            // Include any overlay files written into this branch's `Kept` store.
            let ws_key = session.multiverse.active_workspace.clone();
            if let Some(kept) = session
                .multiverse
                .workspaces
                .get(&ws_key)
                .and_then(|ws| ws.overlay.as_ref())
            {
                let canon_base = session
                    .store()
                    .canonical(&base_dir)
                    .unwrap_or_else(|_| base_dir.clone());
                for p in kept.written_paths() {
                    if let Ok(bytes) = kept.read(&p)
                        && let Ok(text) = String::from_utf8(bytes)
                    {
                        let rel = p
                            .strip_prefix(&canon_base)
                            .or_else(|_| p.strip_prefix(&base_dir))
                            .unwrap_or(&p)
                            .to_string_lossy()
                            .replace('\\', "/");
                        to_write.insert(rel, text);
                    }
                }
            }

            // Write atomically through `Disk` (creates parent directories and
            // performs crash-safe atomic renames through the Store boundary).
            let disk = entelechy_documents::store::Disk::default();
            let mut written = Vec::with_capacity(to_write.len());
            for (rel, text) in &to_write {
                let out_path = dest_dir.join(rel);
                disk.write(&out_path, text.as_bytes())
                    .map_err(|e| format!("{}: {e}", out_path.display()))?;
                written.push(rel.clone());
            }
            Ok(UniverseSaveResult {
                branch: branch.clone(),
                directory: dest_dir,
                written,
            })
        })?
    }

    #[cfg(feature = "documents")]
    fn isolate_branch_workspace(&mut self, branch: &str) -> Result<(), String> {
        let prev_branch = self.multiverse.head_branch.clone();
        let prev_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        let tip_id = self.multiverse.branches[branch];
        let src_ws_key = self.multiverse.nodes[&tip_id].workspace.clone();

        // Ensure source workspace is active so we can clone its Store, root, and overrides.
        let switched_for_read = self.multiverse.active_workspace != src_ws_key;
        if switched_for_read {
            self.switch_workspace_to(&src_ws_key)?;
        }

        let (base_store, root, library, overrides, params, accepted) = match &self.backing {
            Backing::Documents(docs) => (
                Arc::clone(docs.scene.store()),
                docs.scene.root().to_path_buf(),
                docs.scene.library().map(Path::to_path_buf),
                docs.scene.overrides().clone(),
                docs.scene.params().clone(),
                docs.accepted.clone(),
            ),
            Backing::Bundled(_) => {
                if switched_for_read {
                    let _ = self.install_universe_node(prev_node);
                }
                return Err("bundled sessions do not support isolated document workspaces".into());
            }
        };

        let kept = Arc::new(entelechy_documents::store::Kept::new(base_store));
        let store: Arc<dyn Store> = kept.clone();
        let mut new_backing = Self::make_docs_backing(store, &root, library.as_deref());
        if let Backing::Documents(docs) = &mut new_backing {
            docs.accepted = accepted;
            if !overrides.inputs.is_empty() || !overrides.outputs.is_empty() {
                let _ = docs.scene.place(overrides);
            }
            for (k, v) in params {
                let _ = docs.scene.set_param(&k, v);
            }
        }

        // Allocate a unique workspace key for this branch.
        let mut ws_key = branch.to_owned();
        if self.multiverse.workspaces.contains_key(&ws_key) {
            let mut n = 2usize;
            while self
                .multiverse
                .workspaces
                .contains_key(&format!("{branch}#{n}"))
            {
                n += 1;
            }
            ws_key = format!("{branch}#{n}");
        }

        self.multiverse.workspaces.insert(
            ws_key.clone(),
            BranchWorkspace {
                backing: Some(new_backing),
                evaluator: Some(entelechy_graph::Evaluator::new()),
                overlay: Some(kept),
                last_output: None,
                last_frame_ms: 0.0,
                last_error: None,
            },
        );

        // Install the branch's node state into the new isolated workspace and sync its Docs.
        let isolated_node = (|| -> Result<UniverseId, String> {
            self.switch_workspace_to(&ws_key)?;
            let _ = self.sync_settled();
            // Restore exact laws, params, and CoW `<~` handles from `tip_id`.
            let (kernels, node_params, states, frame, context) = {
                let n = &self.multiverse.nodes[&tip_id];
                (
                    n.kernels.clone(),
                    n.params.clone(),
                    n.states.clone(),
                    n.frame,
                    n.context,
                )
            };
            self.evaluator
                .install_committed_handles(&states, &mut self.runtime)
                .map_err(|e| e.to_string())?;
            let reinstate_diff: Vec<(KernelId, Option<Arc<KernelVersion>>)> = kernels
                .iter()
                .map(|(id, v)| (id.clone(), Some(Arc::clone(v))))
                .collect();
            if !reinstate_diff.is_empty() {
                self.runtime.reinstate(reinstate_diff);
            }
            self.replace_params_direct(&node_params)?;
            self.eval_frames = frame;
            self.last_context = context;
            self.has_evaluated = frame > 0 || !states.is_empty();
            self.capture_live_as_node(Some(tip_id), None, Some(format!("isolate {branch}")))
        })();

        match isolated_node {
            Ok(new_id) => {
                self.multiverse.branches.insert(branch.to_owned(), new_id);
                if prev_branch.as_deref() == Some(branch) {
                    self.multiverse.head_node = Some(new_id);
                } else {
                    self.install_universe_node(prev_node)?;
                    self.multiverse.head_branch = prev_branch;
                    self.multiverse.head_node = Some(prev_node);
                }
                Ok(())
            }
            Err(err) => {
                let _ = self.install_universe_node(prev_node);
                self.multiverse.head_branch = prev_branch;
                self.multiverse.head_node = Some(prev_node);
                if let Some(mut ws) = self.multiverse.workspaces.remove(&ws_key)
                    && let Some(mut ev) = ws.evaluator.take()
                {
                    ev.clear(&mut self.runtime);
                }
                Err(err)
            }
        }
    }

    #[cfg(not(feature = "documents"))]
    fn isolate_branch_workspace(&mut self, _branch: &str) -> Result<(), String> {
        Err("isolated document workspaces require the `documents` feature".into())
    }

    /// Switches the live session to `target` (branch name or `uN` node id) in
    /// O(|changed laws| + |params| + |`<~` ports|) with zero Field copies and
    /// zero GPU→CPU downloads.
    ///
    /// When `discard` is `false`, any uncommitted live progress on the current
    /// branch is saved first; when `discard` is `true`, uncommitted progress is
    /// discarded.
    pub fn universe_checkout(
        &mut self,
        target: &str,
        discard: bool,
    ) -> Result<UniverseSummary, String> {
        self.ensure_multiverse()?;
        if !discard {
            self.sync_head_if_dirty()?;
        }
        let (branch, target_id) = self.multiverse.resolve_target(target)?;
        self.install_universe_node(target_id)?;
        self.multiverse.head_branch = branch;
        self.multiverse.head_node = Some(target_id);
        Ok(self.multiverse.summary(&self.multiverse.nodes[&target_id]))
    }

    /// Advances `target` (branch name; defaults to current `HEAD` branch) by
    /// `steps` frames (`1..=1000`), commits the resulting state onto `target`
    /// with zero Field copies, and restores the previous `HEAD` unless `target`
    /// is already `HEAD` or `checkout` is `true`.
    #[allow(clippy::too_many_arguments)]
    pub fn universe_step(
        &mut self,
        target: Option<&str>,
        steps: u64,
        dt: Option<f64>,
        time: Option<f64>,
        params: Option<&BTreeMap<String, Value>>,
        label: Option<String>,
        checkout: bool,
    ) -> Result<UniverseStepResult, String> {
        if steps == 0 || steps > 1000 {
            return Err(format!("`steps` must be between 1 and 1000, got {steps}"));
        }
        let dt_val = dt.unwrap_or(1.0 / 60.0);
        if !dt_val.is_finite() {
            return Err("`dt` must be a finite number".into());
        }
        if let Some(t) = time
            && !t.is_finite()
        {
            return Err("`time` must be a finite number".into());
        }
        self.ensure_multiverse()?;
        self.sync_head_if_dirty()?;

        let prev_branch = self.multiverse.head_branch.clone();
        let prev_node = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;

        let target_branch = match target {
            Some(name) => {
                if !self.multiverse.branches.contains_key(name) {
                    return Err(format!(
                        "`step` requires a branch name; `{name}` is not a live branch"
                    ));
                }
                name.to_owned()
            }
            None => prev_branch.clone().ok_or_else(|| {
                "detached HEAD: pass a branch `target` or checkout a branch first".to_owned()
            })?,
        };
        let target_tip = self.multiverse.branches[&target_branch];
        let switching =
            prev_branch.as_deref() != Some(target_branch.as_str()) || prev_node != target_tip;

        let validated_overrides = match params {
            Some(overrides) if !overrides.is_empty() => {
                Some(self.validate_param_overrides(overrides)?)
            }
            _ => None,
        };

        if switching {
            self.install_universe_node(target_tip)?;
        }

        // Execute stepping; on any failure roll the live session back to `prev_node`.
        let stepped = (|| -> Result<UniverseId, String> {
            if let Some(overrides) = validated_overrides {
                for (k, v) in overrides {
                    self.apply_param_direct(&k, v)?;
                }
            }
            for idx in 0..steps {
                let mut ctx = self.last_context;
                if let Some(start_t) = time {
                    ctx.time = start_t + (idx as f64) * dt_val;
                } else if self.has_evaluated || idx > 0 {
                    ctx.time += dt_val;
                }
                self.evaluate(&ctx).map_err(|e| e.to_string())?;
            }
            // Capture the stepped state as a new child of `target_tip`.
            let new_id = self.capture_live_as_node(Some(target_tip), None, label)?;
            self.multiverse
                .branches
                .insert(target_branch.clone(), new_id);
            Ok(new_id)
        })();

        match stepped {
            Ok(new_id) => {
                let restored_head = if switching && !checkout {
                    self.install_universe_node(prev_node)?;
                    self.multiverse.head_branch = prev_branch.clone();
                    self.multiverse.head_node = Some(prev_node);
                    prev_branch
                } else {
                    self.multiverse.head_branch = Some(target_branch.clone());
                    self.multiverse.head_node = Some(new_id);
                    None
                };
                let summary = self.multiverse.summary(&self.multiverse.nodes[&new_id]);
                Ok(UniverseStepResult {
                    branch: target_branch,
                    node: summary,
                    steps_ran: steps,
                    restored_head,
                    sharing: self.compute_sharing(),
                })
            }
            Err(err) => {
                let _ = self.install_universe_node(prev_node);
                self.multiverse.head_branch = prev_branch;
                self.multiverse.head_node = Some(prev_node);
                Err(err)
            }
        }
    }

    /// Compares two universes (`from` and `to`), reporting semantic Kernel
    /// `IrHash` changes (including alpha-equivalent republishes), parameter
    /// differences, and exact CoW `<~` state port sharing.
    pub fn universe_diff(
        &mut self,
        from: Option<&str>,
        to: Option<&str>,
    ) -> Result<UniverseDiff, String> {
        self.ensure_multiverse()?;
        self.sync_head_if_dirty()?;

        let head_id = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        let to_id = match to {
            Some(target) => self.multiverse.resolve_target(target)?.1,
            None => head_id,
        };
        let from_id = match from {
            Some(target) => self.multiverse.resolve_target(target)?.1,
            None => self.multiverse.nodes[&to_id]
                .parent
                .or_else(|| self.multiverse.branches.get(DEFAULT_BRANCH).copied())
                .unwrap_or(to_id),
        };

        let a = &self.multiverse.nodes[&from_id];
        let b = &self.multiverse.nodes[&to_id];

        let mut kernels_added = Vec::new();
        let mut kernels_removed = Vec::new();
        let mut kernels_changed = Vec::new();
        let mut kernels_alpha_equivalent = Vec::new();
        let mut kernels_unchanged = 0usize;

        for (id, va) in &a.kernels {
            match b.kernels.get(id) {
                None => kernels_removed.push((id.clone(), va.semantic_hash())),
                Some(vb) => {
                    if Arc::ptr_eq(va, vb) || va.generation() == vb.generation() {
                        kernels_unchanged += 1;
                    } else if va.semantic_hash() == vb.semantic_hash()
                        && let Some(hash) = va.semantic_hash()
                    {
                        kernels_alpha_equivalent.push(KernelAlphaEquiv {
                            id: id.clone(),
                            hash,
                            from_generation: va.generation(),
                            to_generation: vb.generation(),
                        });
                    } else {
                        kernels_changed.push(KernelDiff {
                            id: id.clone(),
                            from_hash: va.semantic_hash(),
                            to_hash: vb.semantic_hash(),
                            from_generation: va.generation(),
                            to_generation: vb.generation(),
                        });
                    }
                }
            }
        }
        for (id, vb) in &b.kernels {
            if !a.kernels.contains_key(id) {
                kernels_added.push((id.clone(), vb.semantic_hash()));
            }
        }

        let mut params_added = BTreeMap::new();
        let mut params_removed = BTreeMap::new();
        let mut params_changed = Vec::new();
        for (k, va) in &a.params {
            match b.params.get(k) {
                None => {
                    params_removed.insert(k.clone(), va.clone());
                }
                Some(vb) if vb != va => {
                    params_changed.push((k.clone(), va.clone(), vb.clone()));
                }
                Some(_) => {}
            }
        }
        for (k, vb) in &b.params {
            if !a.params.contains_key(k) {
                params_added.insert(k.clone(), vb.clone());
            }
        }

        let host = self.runtime.host();
        let mut states_shared = Vec::new();
        let mut states_diverged = Vec::new();
        let mut states_added = Vec::new();
        let mut states_removed = Vec::new();
        let mut cow_shared_bytes = 0u64;

        for ((node, port), &ha) in &a.states {
            let label = format!("{node}.{port}");
            match b.states.get(&(node.clone(), port.clone())) {
                None => states_removed.push(label),
                Some(&hb) if ha == hb => {
                    states_shared.push(label);
                    if let Ok(bytes) = host.field_bytes(ha) {
                        cow_shared_bytes =
                            cow_shared_bytes.saturating_add(bytes.host + bytes.device);
                    }
                }
                Some(&hb) => {
                    let to_bytes = host
                        .field_bytes(hb)
                        .map_or(0, |bytes| bytes.host + bytes.device);
                    states_diverged.push(StateDivergence {
                        port: label,
                        from_handle: ha,
                        to_handle: hb,
                        to_bytes,
                    });
                }
            }
        }
        for (node, port) in b.states.keys() {
            if !a.states.contains_key(&(node.clone(), port.clone())) {
                states_added.push(format!("{node}.{port}"));
            }
        }

        Ok(UniverseDiff {
            from: self.multiverse.summary(a),
            to: self.multiverse.summary(b),
            same_world: a.world_hash == b.world_hash,
            kernels_added,
            kernels_removed,
            kernels_changed,
            kernels_alpha_equivalent,
            kernels_unchanged,
            params_added,
            params_removed,
            params_changed,
            states_shared,
            states_diverged,
            states_added,
            states_removed,
            cow_shared_bytes,
        })
    }

    /// Atomically merges `from` (branch name or `uN` node id) into `into`
    /// (branch name; defaults to active `HEAD` branch, or `"main"` if on
    /// another branch / detached), retaining `from`'s winning laws, params, and
    /// GPU-resident state handles with zero copies.
    pub fn universe_merge(
        &mut self,
        from: &str,
        into: Option<&str>,
        label: Option<String>,
        checkout: bool,
    ) -> Result<UniverseSummary, String> {
        self.ensure_multiverse()?;
        self.sync_head_if_dirty()?;

        let (_, from_id) = self.multiverse.resolve_target(from)?;
        let into_branch = match into {
            Some(name) => {
                if !self.multiverse.branches.contains_key(name) {
                    return Err(format!("target merge branch `{name}` does not exist"));
                }
                name.to_owned()
            }
            None => self
                .multiverse
                .head_branch
                .clone()
                .filter(|b| self.multiverse.branches.get(b) != Some(&from_id))
                .or_else(|| {
                    self.multiverse
                        .branches
                        .contains_key(DEFAULT_BRANCH)
                        .then(|| DEFAULT_BRANCH.to_owned())
                })
                .ok_or_else(|| "specify `into` branch for merge".to_owned())?,
        };
        let into_tip = self.multiverse.branches[&into_branch];
        if into_tip == from_id {
            return Ok(self.multiverse.summary(&self.multiverse.nodes[&into_tip]));
        }

        let src = &self.multiverse.nodes[&from_id];
        let src_workspace = src.workspace.clone();
        let src_graph_hash = src.graph_hash;
        let src_scene_root = src.scene_root.clone();
        let src_overlay_docs = src.overlay_docs.clone();
        let kernels = src.kernels.clone();
        let params = src.params.clone();
        let frame = src.frame;
        let context = src.context;
        let world_hash = src.world_hash;
        let src_states: Vec<((NodeId, String), Handle)> =
            src.states.iter().map(|(k, &h)| (k.clone(), h)).collect();

        let into_workspace = self.multiverse.nodes[&into_tip].workspace.clone();
        let into_scene_root = self.multiverse.nodes[&into_tip].scene_root.clone();
        let cross_workspace = src_workspace != into_workspace;

        let mut retained = Vec::with_capacity(src_states.len());
        let mut states = BTreeMap::new();
        for (key, handle) in src_states {
            if let Err(err) = self.runtime.retain(handle) {
                for h in retained {
                    let _ = self.runtime.release(h);
                }
                return Err(format!("failed to retain merged state handle: {err}"));
            }
            retained.push(handle);
            states.insert(key, handle);
        }

        // When merging an isolated full-topology branch into a target branch with
        // a different workspace, propagate any written overlay documents into the
        // target workspace and re-sync its compiled Graph cleanly.
        #[cfg(feature = "documents")]
        let (final_workspace, final_scene_root, final_graph_hash, final_overlay_docs) =
            if cross_workspace {
                if let Some(docs_map) = &src_overlay_docs
                    && !docs_map.is_empty()
                {
                    let prev_head_branch = self.multiverse.head_branch.clone();
                    let prev_head_node = self.multiverse.head_node;
                    self.switch_workspace_to(&into_workspace)?;
                    if let Backing::Documents(into_docs) = &self.backing {
                        let into_root = into_docs.scene.root().to_path_buf();
                        let into_dir = into_root.parent().unwrap_or(Path::new(".")).to_path_buf();
                        let src_dir = src_scene_root
                            .as_ref()
                            .and_then(|p| p.parent())
                            .map(Path::to_path_buf);
                        let store = Arc::clone(into_docs.scene.store());
                        for (src_path, text) in docs_map {
                            let dest = if let Some(ref sd) = src_dir
                                && let Ok(rel) = src_path.strip_prefix(sd)
                            {
                                into_dir.join(rel)
                            } else if let Some(name) = src_path.file_name() {
                                into_dir.join(name)
                            } else {
                                src_path.clone()
                            };
                            store
                                .write(&dest, text.as_bytes())
                                .map_err(|e| format!("{}: {e}", dest.display()))?;
                        }
                    }
                    let _ = self.sync_settled();
                    let next_graph_hash = self.current_graph_hash();
                    let next_overlay = self.capture_active_overlay_docs();
                    if !checkout
                        && prev_head_branch.as_deref() != Some(into_branch.as_str())
                        && let Some(prev_id) = prev_head_node
                    {
                        let _ = self.install_universe_node(prev_id);
                    }
                    (
                        into_workspace,
                        into_scene_root,
                        next_graph_hash,
                        next_overlay,
                    )
                } else {
                    (
                        src_workspace,
                        src_scene_root,
                        src_graph_hash,
                        src_overlay_docs,
                    )
                }
            } else {
                (
                    into_workspace,
                    into_scene_root,
                    src_graph_hash,
                    src_overlay_docs,
                )
            };

        #[cfg(not(feature = "documents"))]
        let (final_workspace, final_scene_root, final_graph_hash, final_overlay_docs) = {
            let _ = (cross_workspace, src_workspace, into_scene_root);
            (
                into_workspace,
                src_scene_root,
                src_graph_hash,
                src_overlay_docs,
            )
        };

        let merge_id = self.multiverse.alloc_id();
        self.multiverse.nodes.insert(
            merge_id,
            UniverseNode {
                id: merge_id,
                parent: Some(into_tip),
                merged_from: Some(from_id),
                label: label.or_else(|| Some(format!("merge {from} into {into_branch}"))),
                world_hash,
                frame,
                context,
                kernels,
                params,
                states,
                workspace: final_workspace,
                graph_hash: final_graph_hash,
                scene_root: final_scene_root,
                overlay_docs: final_overlay_docs,
            },
        );
        self.multiverse
            .branches
            .insert(into_branch.clone(), merge_id);
        self.multiverse_invalidate_tile_output(&into_branch);

        if checkout || self.multiverse.head_branch.as_deref() == Some(into_branch.as_str()) {
            self.install_universe_node(merge_id)?;
            self.multiverse.head_branch = Some(into_branch);
            self.multiverse.head_node = Some(merge_id);
        }
        Ok(self.multiverse.summary(&self.multiverse.nodes[&merge_id]))
    }

    /// Drops branch `branch` and immediately garbage-collects every
    /// [`UniverseNode`] and workspace no longer reachable from any remaining
    /// branch or `HEAD`, releasing their retained Host/GPU handles.
    pub fn universe_drop(&mut self, branch: &str) -> Result<UniverseDropResult, String> {
        self.ensure_multiverse()?;
        if !self.multiverse.branches.contains_key(branch) {
            return Err(format!("branch `{branch}` does not exist"));
        }
        if self.multiverse.head_branch.as_deref() == Some(branch) {
            return Err(format!(
                "cannot drop active branch `{branch}`; checkout another branch first"
            ));
        }
        if self.multiverse.branches.len() <= 1 {
            return Err("cannot drop the last remaining branch".into());
        }
        self.multiverse.stage.remove_branch(branch);
        self.multiverse.branches.remove(branch);
        let (freed_nodes, to_release, mut evaluators) = self.multiverse.gc();
        for ev in &mut evaluators {
            ev.clear(&mut self.runtime);
        }
        let released_handles = to_release.len();
        for handle in to_release {
            let _ = self.runtime.release(handle);
        }
        Ok(UniverseDropResult {
            dropped_branch: branch.to_owned(),
            freed_nodes,
            released_handles,
            sharing: self.compute_sharing(),
        })
    }

    /// Bootstraps the multiverse if needed, commits any dirty live HEAD state,
    /// and returns `(head_branch, head_node)` for hybrid multiverse solving.
    pub(crate) fn multiverse_ensure_and_sync(
        &mut self,
    ) -> Result<(Option<String>, UniverseId), String> {
        self.ensure_multiverse()?;
        let head_node = self.sync_head_if_dirty()?;
        Ok((self.multiverse.head_branch.clone(), head_node))
    }

    /// Resolves a branch name or `uN` universe id inside the active multiverse.
    pub(crate) fn multiverse_resolve_target(
        &self,
        target: &str,
    ) -> Result<(Option<String>, UniverseId), String> {
        self.multiverse.resolve_target(target)
    }

    /// Returns a clone of the parameter overrides stored on universe node `id`.
    pub(crate) fn multiverse_node_params(&self, id: UniverseId) -> Option<BTreeMap<String, Value>> {
        self.multiverse.nodes.get(&id).map(|n| n.params.clone())
    }

    /// Installs `id`'s laws, params, and committed `<~` handles into the live
    /// session zero-copy without moving `HEAD` pointers.
    pub(crate) fn multiverse_install_node(&mut self, id: UniverseId) -> Result<(), String> {
        self.install_universe_node(id)
    }

    /// Restores the live session and multiverse `HEAD` pointers back to
    /// `(branch, node)` cleanly.
    pub(crate) fn multiverse_restore_head(
        &mut self,
        branch: Option<String>,
        node: UniverseId,
    ) -> Result<(), String> {
        self.install_universe_node(node)?;
        self.multiverse.head_branch = branch;
        self.multiverse.head_node = Some(node);
        Ok(())
    }

    /// Returns the next unused `solve/N` branch prefix so repeated
    /// `keep_branches: true` solves never collide with earlier branches.
    pub(crate) fn multiverse_next_solve_prefix(&self) -> String {
        let mut run = 1u64;
        loop {
            let prefix = format!("solve/{run}/");
            if !self
                .multiverse
                .branches
                .keys()
                .any(|k| k.starts_with(&prefix))
            {
                return format!("solve/{run}");
            }
            run += 1;
        }
    }

    /// Current CoW structural-sharing telemetry across the multiverse DAG.
    pub(crate) fn multiverse_sharing(&self) -> MultiverseSharing {
        self.compute_sharing()
    }

    /// Creates an immutable zero-copy CoW child node of `base_id` with
    /// `overrides` overlaid on `base_id`'s parameters, optionally attaching
    /// branch name `branch_name` to the new node.
    pub(crate) fn multiverse_commit_solution_child(
        &mut self,
        base_id: UniverseId,
        branch_name: Option<&str>,
        label: String,
        overrides: &BTreeMap<String, Value>,
    ) -> Result<UniverseSummary, String> {
        if let Some(name) = branch_name {
            validate_branch_name(name)?;
            if self.multiverse.branches.contains_key(name) {
                return Err(format!("branch `{name}` already exists"));
            }
        }
        let validated = if overrides.is_empty() {
            BTreeMap::new()
        } else {
            self.validate_param_overrides(overrides)?
        };
        let base = self
            .multiverse
            .nodes
            .get(&base_id)
            .ok_or_else(|| format!("universe `{base_id}` does not exist"))?;
        let mut next_params = base.params.clone();
        for (k, v) in validated {
            next_params.insert(k, v);
        }
        let next_kernels = base.kernels.clone();
        let frame = base.frame;
        let context = base.context;
        let workspace = base.workspace.clone();
        let graph_hash = base.graph_hash;
        let scene_root = base.scene_root.clone();
        let overlay_docs = base.overlay_docs.clone();
        let base_states: Vec<((NodeId, String), Handle)> =
            base.states.iter().map(|(k, &h)| (k.clone(), h)).collect();

        let mut retained = Vec::with_capacity(base_states.len());
        let mut next_states = BTreeMap::new();
        for (key, handle) in base_states {
            if let Err(err) = self.runtime.retain(handle) {
                for h in retained {
                    let _ = self.runtime.release(h);
                }
                return Err(format!("failed to retain state handle: {err}"));
            }
            retained.push(handle);
            next_states.insert(key, handle);
        }

        let world_hash =
            self.compute_world_hash(frame, context, &next_kernels, &next_params, &next_states);
        let new_id = self.multiverse.alloc_id();
        self.multiverse.nodes.insert(
            new_id,
            UniverseNode {
                id: new_id,
                parent: Some(base_id),
                merged_from: None,
                label: Some(label),
                world_hash,
                frame,
                context,
                kernels: next_kernels,
                params: next_params,
                states: next_states,
                workspace,
                graph_hash,
                scene_root,
                overlay_docs,
            },
        );
        if let Some(name) = branch_name {
            self.multiverse.branches.insert(name.to_owned(), new_id);
        }
        Ok(self.multiverse.summary(&self.multiverse.nodes[&new_id]))
    }

    /// Bootstraps the multiverse DAG with root node `u0` on branch `"main"` if
    /// not yet active.
    pub(crate) fn ensure_multiverse(&mut self) -> Result<(), String> {
        if self.multiverse.is_active() {
            return Ok(());
        }
        if self.graph().is_none() {
            return Err("no scene is loaded".into());
        }
        self.multiverse.active_workspace = DEFAULT_BRANCH.to_owned();
        self.multiverse
            .workspaces
            .entry(DEFAULT_BRANCH.to_owned())
            .or_default();
        let root_id = self.capture_live_as_node(None, None, Some("root".to_owned()))?;
        self.multiverse
            .branches
            .insert(DEFAULT_BRANCH.to_owned(), root_id);
        self.multiverse.head_branch = Some(DEFAULT_BRANCH.to_owned());
        self.multiverse.head_node = Some(root_id);
        Ok(())
    }

    /// Commits live session state onto `HEAD` if live state diverged from
    /// `head_node`.
    fn sync_head_if_dirty(&mut self) -> Result<UniverseId, String> {
        let head_id = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        if !self.is_live_dirty_against(head_id) {
            return Ok(head_id);
        }
        self.commit_live_head(None, false)
    }

    fn commit_live_head(
        &mut self,
        label: Option<String>,
        force_new: bool,
    ) -> Result<UniverseId, String> {
        let head_id = self
            .multiverse
            .head_node
            .ok_or_else(|| "multiverse has no active HEAD".to_owned())?;
        if !force_new && label.is_none() && !self.is_live_dirty_against(head_id) {
            return Ok(head_id);
        }
        let new_id = self.capture_live_as_node(Some(head_id), None, label)?;
        if let Some(branch) = self.multiverse.head_branch.clone() {
            self.multiverse.branches.insert(branch, new_id);
        }
        self.multiverse.head_node = Some(new_id);
        Ok(new_id)
    }

    fn is_live_dirty_against(&self, id: UniverseId) -> bool {
        let Some(node) = self.multiverse.nodes.get(&id) else {
            return true;
        };
        if self.eval_frames != node.frame
            || self.last_context.time.to_bits() != node.context.time.to_bits()
            || self.params() != &node.params
            || self.multiverse.active_workspace != node.workspace
            || self.current_graph_hash() != node.graph_hash
        {
            return true;
        }
        // Check published non-native Kernels.
        let mut live_count = 0usize;
        for version in self.runtime.kernels() {
            if version.native().is_some() {
                continue;
            }
            live_count += 1;
            match node.kernels.get(version.id()) {
                Some(saved) if Arc::ptr_eq(saved, version) => {}
                _ => return true,
            }
        }
        if live_count != node.kernels.len() {
            return true;
        }
        // Check committed `<~` state handles.
        let live_states = self.evaluator.committed_states();
        if live_states.len() != node.states.len() {
            return true;
        }
        for (n, p, h) in live_states {
            if node.states.get(&(n, p)) != Some(&h) {
                return true;
            }
        }
        false
    }

    fn current_scene_root(&self) -> Option<PathBuf> {
        match &self.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => Some(docs.scene.root().to_path_buf()),
            Backing::Bundled(_) => None,
        }
    }

    fn current_graph_hash(&self) -> Option<IrHash> {
        self.graph().map(|g| {
            let mut h = Sha256::new();
            hash_graph_topology(&mut h, g);
            IrHash::from_bytes(h.finalize())
        })
    }

    #[cfg(feature = "documents")]
    fn capture_active_overlay_docs(&self) -> Option<BTreeMap<PathBuf, Arc<String>>> {
        let ws = self
            .multiverse
            .workspaces
            .get(&self.multiverse.active_workspace)?;
        let kept = ws.overlay.as_ref()?;
        let mut docs = BTreeMap::new();
        for p in kept.written_paths() {
            if let Ok(bytes) = kept.read(&p)
                && let Ok(text) = String::from_utf8(bytes)
            {
                docs.insert(p, Arc::new(text));
            }
        }
        Some(docs)
    }

    #[cfg(not(feature = "documents"))]
    fn capture_active_overlay_docs(&self) -> Option<BTreeMap<PathBuf, Arc<String>>> {
        None
    }

    /// Swaps `(self.backing, self.evaluator)` with the workspace named
    /// `target_ws` in O(1), keeping every inactive branch's compiled `Graph`
    /// and warm `Evaluator` caches intact.
    fn switch_workspace_to(&mut self, target_ws: &str) -> Result<(), String> {
        if self.multiverse.active_workspace == target_ws {
            return Ok(());
        }
        let next_ws = self
            .multiverse
            .workspaces
            .get_mut(target_ws)
            .ok_or_else(|| format!("universe workspace `{target_ws}` does not exist"))?;
        let next_backing = next_ws
            .backing
            .take()
            .ok_or_else(|| format!("workspace `{target_ws}` backing is not parked"))?;
        let next_evaluator = next_ws
            .evaluator
            .take()
            .ok_or_else(|| format!("workspace `{target_ws}` evaluator is not parked"))?;

        let prev_key =
            std::mem::replace(&mut self.multiverse.active_workspace, target_ws.to_owned());
        let prev_backing = std::mem::replace(&mut self.backing, next_backing);
        let prev_evaluator = std::mem::replace(&mut self.evaluator, next_evaluator);

        let prev_slot = self.multiverse.workspaces.entry(prev_key).or_default();
        prev_slot.backing = Some(prev_backing);
        prev_slot.evaluator = Some(prev_evaluator);

        // Reset transient graph-dependent session flags; pins & audio offload
        // reconcile cleanly against the newly active Graph.
        self.repin_at = None;
        self.clear_finish_used_key();
        self.set_audio_offload(None);
        Ok(())
    }

    fn capture_live_as_node(
        &mut self,
        parent: Option<UniverseId>,
        merged_from: Option<UniverseId>,
        label: Option<String>,
    ) -> Result<UniverseId, String> {
        let states = self
            .evaluator
            .capture_committed_handles(&mut self.runtime)
            .map_err(|e| e.to_string())?;
        let kernels: BTreeMap<KernelId, Arc<KernelVersion>> = self
            .runtime
            .kernels()
            .filter(|v| v.native().is_none())
            .map(|v| (v.id().clone(), Arc::clone(v)))
            .collect();
        let params = self.params().clone();
        let frame = self.eval_frames;
        let context = self.last_context;
        let workspace = if self.multiverse.active_workspace.is_empty() {
            DEFAULT_BRANCH.to_owned()
        } else {
            self.multiverse.active_workspace.clone()
        };
        let graph_hash = self.current_graph_hash();
        let scene_root = self.current_scene_root();
        let overlay_docs = self.capture_active_overlay_docs();
        let world_hash = self.compute_world_hash(frame, context, &kernels, &params, &states);
        let id = self.multiverse.alloc_id();
        self.multiverse.nodes.insert(
            id,
            UniverseNode {
                id,
                parent,
                merged_from,
                label,
                world_hash,
                frame,
                context,
                kernels,
                params,
                states,
                workspace,
                graph_hash,
                scene_root,
                overlay_docs,
            },
        );
        Ok(id)
    }

    fn install_universe_node(&mut self, id: UniverseId) -> Result<(), String> {
        let (target_workspace, target_kernels, target_params, target_states, frame, context) = {
            let node = self
                .multiverse
                .nodes
                .get(&id)
                .ok_or_else(|| format!("universe `{id}` does not exist"))?;
            (
                node.workspace.clone(),
                node.kernels.clone(),
                node.params.clone(),
                node.states.clone(),
                node.frame,
                node.context,
            )
        };

        // 0. Switch document workspace & warm Evaluator in O(1) if this node
        //    belongs to a different topology/directory workspace.
        if !target_workspace.is_empty() && self.multiverse.active_workspace != target_workspace {
            self.switch_workspace_to(&target_workspace)?;
        }

        // 1. Restore committed `<~` handles first (validates all handles atomically
        //    before mutating laws or params).
        self.evaluator
            .install_committed_handles(&target_states, &mut self.runtime)
            .map_err(|e| e.to_string())?;

        // 2. Reinstate only changed Kernel versions so shared laws never bump
        //    `runtime.revision()` or invalidate compiled plans.
        let mut reinstate_diff: Vec<(KernelId, Option<Arc<KernelVersion>>)> = Vec::new();
        for live in self.runtime.kernels() {
            if live.native().is_some() {
                continue;
            }
            if !target_kernels.contains_key(live.id()) {
                reinstate_diff.push((live.id().clone(), None));
            }
        }
        for (kid, wanted) in &target_kernels {
            let same = self
                .runtime
                .kernel(kid)
                .is_some_and(|live| Arc::ptr_eq(&live, wanted));
            if !same {
                reinstate_diff.push((kid.clone(), Some(Arc::clone(wanted))));
            }
        }
        if !reinstate_diff.is_empty() {
            self.runtime.reinstate(reinstate_diff);
        }

        // 3. Restore parameter overrides only if they differ.
        if self.params() != &target_params {
            self.replace_params_direct(&target_params)?;
        }

        self.eval_frames = frame;
        self.last_context = context;
        self.has_evaluated = frame > 0 || !target_states.is_empty();
        self.last_report = None;
        self.failing = None;
        self.state_epoch = self.state_epoch.wrapping_add(1);
        Ok(())
    }

    fn validate_param_overrides(
        &self,
        overrides: &BTreeMap<String, Value>,
    ) -> Result<BTreeMap<String, Value>, String> {
        let mut out = BTreeMap::new();
        let graph = self.graph();
        for (name, value) in overrides {
            let coerced = match graph.and_then(|g| g.params.iter().find(|p| &p.name == name)) {
                Some(param) => value.shaped_like(&param.default).ok_or_else(|| {
                    format!(
                        "param `{name}` is of type {}; `{value}` is not one",
                        param.ty
                    )
                })?,
                None => {
                    if let Some(g) = graph {
                        let known: Vec<&str> = g.params.iter().map(|p| p.name.as_str()).collect();
                        return Err(format!(
                            "unknown param `{name}`; declared params are [{}]",
                            known.join(", ")
                        ));
                    }
                    value.clone()
                }
            };
            out.insert(name.clone(), coerced);
        }
        Ok(out)
    }

    pub(super) fn apply_param_direct(&mut self, name: &str, value: Value) -> Result<(), String> {
        match &mut self.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(_) => {
                self.settle_lowering();
                self.backing.docs_mut().scene.set_param(name, value)?;
                Ok(())
            }
            Backing::Bundled(b) => {
                b.params.insert(name.to_owned(), value);
                Ok(())
            }
        }
    }

    pub(super) fn replace_params_direct(
        &mut self,
        params: &BTreeMap<String, Value>,
    ) -> Result<(), String> {
        match &mut self.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(_) => {
                self.settle_lowering();
                let docs = self.backing.docs_mut();
                docs.scene.clear_params();
                for (name, value) in params {
                    docs.scene.set_param(name, value.clone())?;
                }
                Ok(())
            }
            Backing::Bundled(b) => {
                b.params = params.clone();
                Ok(())
            }
        }
    }

    fn compute_sharing(&self) -> MultiverseSharing {
        let host = self.runtime.host();
        let mut counts: BTreeMap<Handle, usize> = BTreeMap::new();
        let mut total_handle_refs = 0usize;
        let mut logical_bytes = 0u64;

        for node in self.multiverse.nodes.values() {
            for &handle in node.states.values() {
                total_handle_refs += 1;
                *counts.entry(handle).or_default() += 1;
                if let Ok(bytes) = host.field_bytes(handle) {
                    logical_bytes = logical_bytes.saturating_add(bytes.host + bytes.device);
                }
            }
        }

        let unique_handles = counts.len();
        let shared_handles = counts.values().filter(|&&c| c >= 2).count();
        let mut physical_bytes = 0u64;
        for &handle in counts.keys() {
            if let Ok(bytes) = host.field_bytes(handle) {
                physical_bytes = physical_bytes.saturating_add(bytes.host + bytes.device);
            }
        }
        let saved_bytes = logical_bytes.saturating_sub(physical_bytes);
        let sharing_ratio = if physical_bytes > 0 {
            logical_bytes as f64 / physical_bytes as f64
        } else {
            1.0
        };
        MultiverseSharing {
            unique_handles,
            total_handle_refs,
            shared_handles,
            logical_bytes,
            physical_bytes,
            saved_bytes,
            sharing_ratio,
        }
    }

    fn compute_world_hash(
        &self,
        frame: u64,
        context: Context,
        kernels: &BTreeMap<KernelId, Arc<KernelVersion>>,
        params: &BTreeMap<String, Value>,
        states: &BTreeMap<(NodeId, String), Handle>,
    ) -> IrHash {
        let mut h = Sha256::new();
        h.update(WORLD_HASH_TAG);
        h.u64(frame);
        h.u64(context.time.to_bits());

        // 1. Semantic Kernel laws (by KernelId -> IrHash, independent of generation).
        h.u32(kernels.len() as u32);
        for (id, version) in kernels {
            hash_str(&mut h, id.name());
            h.u32(id.version());
            match version.semantic_hash() {
                Some(ir_hash) => {
                    h.u8(1);
                    h.update(ir_hash.as_bytes());
                }
                None => h.u8(0),
            }
        }

        // 2. Parameter overrides.
        h.u32(params.len() as u32);
        for (name, value) in params {
            hash_str(&mut h, name);
            hash_value(&mut h, value);
        }

        // 3. Active graph topology.
        match self.graph() {
            Some(graph) => {
                h.u8(1);
                hash_graph_topology(&mut h, graph);
            }
            None => h.u8(0),
        }

        // 4. Committed `<~` state handles (zero GPU download; CoW-identical handles
        //    produce identical digests in O(1)).
        let host = self.runtime.host();
        h.u32(states.len() as u32);
        for ((node, port), &handle) in states {
            hash_str(&mut h, node.0.as_str());
            hash_str(&mut h, port);
            if let Ok(domain) = host.domain(handle) {
                h.u8(1);
                hash_domain(&mut h, domain);
            } else {
                h.u8(0);
            }
            if let Ok(schema) = host.schema(handle) {
                h.u8(1);
                hash_str(&mut h, &schema.to_string());
            } else {
                h.u8(0);
            }
            if let Ok(ver) = host.version(handle) {
                h.u8(1);
                hash_str(&mut h, &ver.field().to_string());
                hash_str(&mut h, &format!("{ver:?}"));
            } else {
                h.u8(0);
            }
        }

        IrHash::from_bytes(h.finalize())
    }
}

fn validate_branch_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("branch name cannot be empty".into());
    }
    if name.len() > 64 {
        return Err(format!("branch name `{name}` exceeds 64 characters"));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'/' | b'.'))
    {
        return Err(format!(
            "branch name `{name}` may contain only ASCII letters, digits, `_`, `-`, `/`, and `.`"
        ));
    }
    if let Some(rest) = name.strip_prefix('u')
        && !rest.is_empty()
        && rest.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!(
            "branch name `{name}` is reserved for universe node ids (`uN`)"
        ));
    }
    Ok(())
}

fn hash_str(h: &mut Sha256, s: &str) {
    h.u32(s.len() as u32);
    h.update(s.as_bytes());
}

fn hash_domain(h: &mut Sha256, domain: entelechy_kernel::Domain) {
    match domain {
        entelechy_kernel::Domain::Rows(n) => {
            h.u8(0);
            h.u32(n);
        }
        entelechy_kernel::Domain::Grid(w, ht) => {
            h.u8(1);
            h.u32(w);
            h.u32(ht);
        }
        entelechy_kernel::Domain::Volume(w, ht, d) => {
            h.u8(2);
            h.u32(w);
            h.u32(ht);
            h.u32(d);
        }
    }
}

fn hash_source(h: &mut Sha256, source: &Source) {
    match source {
        Source::External(name) => {
            h.u8(0);
            hash_str(h, name);
        }
        Source::Node { node, port } => {
            h.u8(1);
            hash_str(h, node.0.as_str());
            hash_str(h, port);
        }
    }
}

fn hash_graph_topology(h: &mut Sha256, graph: &Graph) {
    h.u32(graph.nodes.len() as u32);
    for node in &graph.nodes {
        hash_str(h, node.id.0.as_str());
        hash_str(h, node.kernel.name());
        h.u32(node.kernel.version());
        h.u8(u8::from(node.is_async));
        h.u32(node.inputs.len() as u32);
        for (port, binding) in &node.inputs {
            hash_str(h, port);
            match binding {
                Binding::Now(src) => {
                    h.u8(0);
                    hash_source(h, src);
                }
                Binding::Previous {
                    source,
                    initial,
                    migration,
                } => {
                    h.u8(1);
                    hash_source(h, source);
                    hash_source(h, initial);
                    match migration {
                        None => h.u8(0),
                        Some(k) => {
                            h.u8(1);
                            hash_str(h, k.name());
                            h.u32(k.version());
                        }
                    }
                }
            }
        }
        h.u32(node.params.len() as u32);
        for (pname, pval) in &node.params {
            hash_str(h, pname);
            match pval {
                ParamValue::Literal(val) => {
                    h.u8(0);
                    hash_value(h, val);
                }
                ParamValue::Graph(gname) => {
                    h.u8(1);
                    hash_str(h, gname);
                }
            }
        }
        match &node.domain {
            None => h.u8(0),
            Some(DomainSpec::Literal(dom)) => {
                h.u8(1);
                hash_domain(h, *dom);
            }
            Some(DomainSpec::Expr(expr)) => {
                h.u8(2);
                hash_str(h, &expr.to_string());
            }
        }
    }
    h.u32(graph.outputs.len() as u32);
    for (name, src) in &graph.outputs {
        hash_str(h, name);
        hash_source(h, src);
    }
}

fn hash_value(h: &mut Sha256, value: &Value) {
    match value {
        Value::Float(v) => {
            h.u8(0);
            h.u32(v.to_bits());
        }
        Value::Int(v) => {
            h.u8(1);
            h.i32(*v);
        }
        Value::Bool(v) => {
            h.u8(2);
            h.u8(u8::from(*v));
        }
        Value::Vec2(v) => {
            h.u8(3);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::Vec3(v) => {
            h.u8(4);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::Vec4(v) => {
            h.u8(5);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::IVec2(v) => {
            h.u8(6);
            for x in v {
                h.i32(*x);
            }
        }
        Value::IVec3(v) => {
            h.u8(7);
            for x in v {
                h.i32(*x);
            }
        }
        Value::IVec4(v) => {
            h.u8(8);
            for x in v {
                h.i32(*x);
            }
        }
        Value::Mat2(v) => {
            h.u8(9);
            for x in v {
                h.u32(x.to_bits());
            }
        }
        Value::Mat3(v) => {
            h.u8(10);
            for x in v.iter() {
                h.u32(x.to_bits());
            }
        }
        Value::Mat4(v) => {
            h.u8(11);
            for x in v.iter() {
                h.u32(x.to_bits());
            }
        }
        Value::Double(v) => {
            h.u8(12);
            h.u64(v.to_bits());
        }
        Value::Long(v) => {
            h.u8(13);
            h.u64(*v as u64);
        }
        Value::DVec2(v) => {
            h.u8(14);
            for x in v {
                h.u64(x.to_bits());
            }
        }
        Value::DVec3(v) => {
            h.u8(15);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::DVec4(v) => {
            h.u8(16);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::LVec2(v) => {
            h.u8(17);
            for x in v {
                h.u64(*x as u64);
            }
        }
        Value::LVec3(v) => {
            h.u8(18);
            for x in v.iter() {
                h.u64(*x as u64);
            }
        }
        Value::DMat2(v) => {
            h.u8(19);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::DMat3(v) => {
            h.u8(20);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::DMat4(v) => {
            h.u8(21);
            for x in v.iter() {
                h.u64(x.to_bits());
            }
        }
        Value::Record(fields) => {
            h.u8(22);
            h.u32(fields.len() as u32);
            for field in fields {
                hash_value(h, field);
            }
        }
    }
}
