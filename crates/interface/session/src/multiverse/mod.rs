//! Content-addressed Multiverse Runtime over a live [`crate::Session`].
//!
//! Strictly separates:
//! - **Persistent DAG History** (`nodes`, `branches`): immutable,
//!   content-addressed [`UniverseNode`] snapshots created by explicit
//!   `commit`, `fork`, `spawn`, `step`, `merge`, and topology `compose`
//!   operations, sharing `<~` state Fields zero-copy via Host refcounts.
//! - **Ephemeral Live Runtime State** (`live_states`): per-branch running
//!   frame state updated in place during 60 FPS Multiverse Stage playback and
//!   scoped read/frame calls, immediately releasing superseded frame Handles
//!   so live multi-universe playback keeps DAG node count and GPU memory
//!   strictly `O(active branches)` forever.
//! - **Per-Branch Workspaces & Stage Telemetry** (`workspaces`, `tile_cache`,
//!   `stage`): isolated document stores, warm `Evaluator` caches, and
//!   split-screen focus/layout state.

mod dag;
mod diff;
mod live;
pub mod stage;
mod workspace;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;

use entelechy_graph::NodeId;
use entelechy_ir::IrHash;
use entelechy_kernel::{
    Context, Generation, Handle, KernelId, KernelVersion, PreparedCacheStats, Value,
};

use crate::session::Backing;

use stage::MultiverseStage;
pub use stage::{
    MAX_STAGE_TILES, StageBackground, StageConfig, StageFrame, StageStatus, StageTileFrame,
    StageTileSummary, stage_grid,
};

/// Domain separator baked into every multiverse `world_hash` digest.
pub(super) const WORLD_HASH_TAG: &[u8] = b"entelechy.world.v1\0";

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
/// the node is garbage-collected or the owning [`crate::Session`] drops.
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
    /// Workspace key owning this node's document store, compiled
    /// [`entelechy_graph::Graph`], and warm [`entelechy_graph::Evaluator`].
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
    /// Whether this universe's parked workspace currently has its intermediate
    /// node outputs evicted to conserve VRAM (preserving `<~` committed state
    /// and compiled pipelines for instant wake-up).
    pub dormant: bool,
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
/// active [`crate::Session`] (`op: "universe", action: "spawn"`).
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

/// Result of adopting `.ent` Kernels or scene-local data assets from a sibling
/// universe into the active `HEAD` branch (`op: "universe", action: "adopt"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniverseAdoptResult {
    /// Source branch adopted from.
    pub from_branch: String,
    /// Destination branch (`HEAD`) that received the copied files.
    pub into_branch: String,
    /// Relative workspace paths copied into `into_branch`.
    pub copied: Vec<String>,
}

/// Result of placing one or more universes into a low-VRAM dormant state
/// (`op: "universe", action: "sleep"`), evicting intermediate node outputs while
/// preserving committed `<~` state and compiled pipelines.
#[derive(Clone, Debug, PartialEq)]
pub struct UniverseSleepResult {
    /// Branches whose cached intermediate outputs or tile thumbnails were evicted.
    pub slept_branches: Vec<String>,
    /// Unique Host/GPU Handles released.
    pub released_handles: usize,
    /// Total Host + GPU bytes freed immediately.
    pub freed_bytes: u64,
    /// Updated multiverse structural-sharing telemetry.
    pub sharing: MultiverseSharing,
}

/// Private document backing + warm [`entelechy_graph::Evaluator`] for one
/// full-topology universe workspace.
///
/// While this workspace is active on [`crate::Session`], `backing` and
/// `evaluator` are `None` because they live directly in `Session.backing` and
/// `Session.evaluator` via O(1) swaps.
#[derive(Default)]
pub(crate) struct BranchWorkspace {
    pub(super) backing: Option<Backing>,
    pub(super) evaluator: Option<entelechy_graph::Evaluator>,
    #[cfg(feature = "documents")]
    pub(super) overlay: Option<Arc<entelechy_documents::store::Kept>>,
    pub(super) capsule_trust: Option<crate::capsule::CapsuleTrust>,
    pub(super) capsule_sources: Vec<(String, String)>,
    pub(super) forked_from: Option<[u8; 32]>,
}

/// Ephemeral live runtime state parked for a branch running on the 60 FPS
/// Multiverse Stage (strictly separated from the persistent DAG history).
///
/// Overwritten in place on every live tick, releasing the previous frame's
/// `<~` Field Handles immediately so multi-universe playback stays `O(branches)`
/// in both DAG node count and GPU memory.
pub(crate) struct LiveBranchState {
    pub(super) workspace: String,
    pub(super) kernels: BTreeMap<KernelId, Arc<KernelVersion>>,
    pub(super) params: BTreeMap<String, Value>,
    pub(super) states: BTreeMap<(NodeId, String), Handle>,
    pub(super) frame: u64,
    pub(super) context: Context,
    pub(super) graph_hash: Option<IrHash>,
    pub(super) scene_root: Option<PathBuf>,
    pub(super) overlay_docs: Option<BTreeMap<PathBuf, Arc<String>>>,
}

/// Per-branch stage tile output cache & last-frame telemetry (keyed by branch
/// name so even lightweight forks sharing one workspace keep independent tile
/// frames and telemetry).
#[derive(Default)]
pub(crate) struct TileCache {
    pub(super) last_output: Option<Handle>,
    pub(super) last_frame_ms: f64,
    pub(super) last_error: Option<String>,
}

/// Persistent multiverse DAG + ephemeral live runtime state stored inside
/// [`crate::Session`].
#[derive(Default)]
pub(crate) struct Multiverse {
    pub(super) next_id: u64,
    pub(super) nodes: BTreeMap<UniverseId, UniverseNode>,
    pub(super) branches: BTreeMap<String, UniverseId>,
    pub(super) head_branch: Option<String>,
    pub(super) head_node: Option<UniverseId>,
    /// Workspace key currently installed into `Session.backing` and `Session.evaluator`.
    pub(super) active_workspace: String,
    /// Registered workspaces keyed by workspace name (`"main"`, `"dig_sand"`, ...).
    pub(super) workspaces: BTreeMap<String, BranchWorkspace>,
    /// Ephemeral live runtime states for branches stepped at 60 FPS without
    /// appending history nodes to `nodes`.
    pub(super) live_states: BTreeMap<String, LiveBranchState>,
    /// Per-branch cached GPU output Handle and telemetry for the split-screen stage.
    pub(super) tile_cache: BTreeMap<String, TileCache>,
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

    pub(crate) fn tile_telemetry(&self, branch: &str) -> (f64, Option<String>) {
        self.tile_cache
            .get(branch)
            .map(|tc| (tc.last_frame_ms, tc.last_error.clone()))
            .unwrap_or((0.0, None))
    }

    pub(crate) fn record_tile_telemetry(
        &mut self,
        branch: &str,
        frame_ms: f64,
        error: Option<String>,
    ) {
        let entry = self.tile_cache.entry(branch.to_owned()).or_default();
        entry.last_frame_ms = frame_ms;
        entry.last_error = error;
    }

    pub(crate) fn cached_tile_output(&self, branch: &str) -> Option<(Handle, f64, Option<String>)> {
        let entry = self.tile_cache.get(branch)?;
        entry
            .last_output
            .map(|h| (h, entry.last_frame_ms, entry.last_error.clone()))
    }

    /// Iterates `(owner_label, handle)` for every state handle retained by any
    /// DAG node, ephemeral live branch state, cached stage tile, or parked
    /// inactive workspace (`Backing` inputs and `Evaluator` caches), used by
    /// [`crate::Session::memory_map`].
    pub(crate) fn held_handles(&self) -> Vec<(String, Handle)> {
        let mut out = Vec::new();
        for node in self.nodes.values() {
            for ((n, p), &h) in &node.states {
                out.push((format!("{}:{}.{}", node.id, n, p), h));
            }
        }
        for (branch, live) in &self.live_states {
            for ((n, p), &h) in &live.states {
                out.push((format!("live:{branch}:{n}.{p}"), h));
            }
        }
        for (ws_name, ws) in &self.workspaces {
            if let Some(backing) = &ws.backing {
                for (name, &h) in backing.handles() {
                    out.push((format!("ws:{ws_name}:input:{name}"), h));
                }
            }
            if let Some(ev) = &ws.evaluator {
                for holding in ev.holdings() {
                    out.push((
                        format!("ws:{ws_name}:{}.{}", holding.node, holding.port),
                        holding.handle,
                    ));
                }
            }
        }
        for (branch, tc) in &self.tile_cache {
            if let Some(h) = tc.last_output {
                out.push((format!("stage:{branch}"), h));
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

    pub(super) fn alloc_id(&mut self) -> UniverseId {
        let id = UniverseId(self.next_id);
        self.next_id += 1;
        id
    }

    pub(super) fn branches_at(&self, id: UniverseId) -> Vec<String> {
        self.branches
            .iter()
            .filter(|&(_, &tip)| tip == id)
            .map(|(name, _)| name.clone())
            .collect()
    }

    pub(crate) fn is_workspace_dormant(&self, ws_key: &str) -> bool {
        if self.active_workspace == ws_key {
            return false;
        }
        self.workspaces
            .get(ws_key)
            .and_then(|ws| ws.evaluator.as_ref())
            .is_some_and(|ev| ev.cached_output_nodes() == 0)
    }

    pub(crate) fn is_branch_dormant(&self, branch: &str) -> bool {
        let Some(ws_key) = self.branch_workspace_key(branch) else {
            return false;
        };
        self.is_workspace_dormant(ws_key)
            && self
                .tile_cache
                .get(branch)
                .is_none_or(|tc| tc.last_output.is_none())
    }

    pub(crate) fn branch_workspace_key(&self, branch: &str) -> Option<&str> {
        if let Some(live) = self.live_states.get(branch) {
            return Some(live.workspace.as_str());
        }
        let id = self.branches.get(branch)?;
        let node = self.nodes.get(id)?;
        Some(node.workspace.as_str())
    }

    pub(crate) fn dormant_branch_count(&self) -> usize {
        self.branches
            .keys()
            .filter(|b| self.is_branch_dormant(b))
            .count()
    }

    pub(super) fn summary(&self, node: &UniverseNode) -> UniverseSummary {
        let isolated = node.workspace != DEFAULT_BRANCH;
        let dormant = self.is_workspace_dormant(&node.workspace);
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
            dormant,
        }
    }

    pub(super) fn resolve_target(
        &self,
        target: &str,
    ) -> Result<(Option<String>, UniverseId), String> {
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
    pub(super) fn gc(&mut self) -> (usize, Vec<Handle>, Vec<entelechy_graph::Evaluator>) {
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
        // Release any ephemeral live states or tile caches whose branch no longer exists.
        let dead_live: Vec<String> = self
            .live_states
            .keys()
            .filter(|b| !self.branches.contains_key(*b))
            .cloned()
            .collect();
        for branch in dead_live {
            if let Some(live) = self.live_states.remove(&branch) {
                to_release.extend(live.states.into_values());
            }
        }
        let dead_tiles: Vec<String> = self
            .tile_cache
            .keys()
            .filter(|b| !self.branches.contains_key(*b))
            .cloned()
            .collect();
        for branch in dead_tiles {
            if let Some(tc) = self.tile_cache.remove(&branch)
                && let Some(h) = tc.last_output
            {
                to_release.push(h);
            }
        }
        let mut used_ws: BTreeSet<String> =
            self.nodes.values().map(|n| n.workspace.clone()).collect();
        for live in self.live_states.values() {
            used_ws.insert(live.workspace.clone());
        }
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
                if let Some(backing) = ws.backing {
                    to_release.extend(backing.handles().values().copied());
                }
                if let Some(ev) = ws.evaluator {
                    evaluators.push(ev);
                }
            }
        }
        (dead.len(), to_release, evaluators)
    }

    pub(super) fn take_all_resources(&mut self) -> (Vec<Handle>, Vec<entelechy_graph::Evaluator>) {
        let nodes = std::mem::take(&mut self.nodes);
        let workspaces = std::mem::take(&mut self.workspaces);
        let live_states = std::mem::take(&mut self.live_states);
        let tile_cache = std::mem::take(&mut self.tile_cache);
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
        for live in live_states.into_values() {
            handles.extend(live.states.into_values());
        }
        for tc in tile_cache.into_values() {
            if let Some(h) = tc.last_output {
                handles.push(h);
            }
        }
        let mut evaluators = Vec::new();
        for ws in workspaces.into_values() {
            if let Some(backing) = ws.backing {
                handles.extend(backing.handles().values().copied());
            }
            if let Some(ev) = ws.evaluator {
                evaluators.push(ev);
            }
        }
        (handles, evaluators)
    }
}
