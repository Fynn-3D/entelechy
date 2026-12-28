//! Native 4-mode visual Node Graph canvas (`nebula`, `ring`, `flow`, `seed`) and
//! Houdini-style node-to-parameter inspector queries for the Player Studio
//! Inspector.
//!
//! Layout algorithms (sunflower golden-angle spiral + spatial-grid cluster
//! force solver + differential spiral arm twist for `nebula`; concentric
//! topological rings for `ring`; barycenter-sorted left-to-right DAG flow for
//! `flow`; bottom-to-top Living Seed vertical network for `seed`) mirror
//! Entelechy's self-hosted `graphview` organ and Web Studio constellation view
//! while rendering directly into the Player's `hud::Panel` with a 3-tier pixel
//! cache (L0 Backdrop -> L1 Static Graph -> L2 24 Hz Dynamic Layer) and zero
//! external UI dependencies.

mod edit;
mod layout;
mod picker;
mod raster;
mod render;
mod sync;
#[cfg(test)]
mod tests;

pub use edit::{
    DraftBinding, DraftNode, GraphEditOutcome, NodeSpawnSpec, WireSpawnContext,
    field_types_compatible, normalize_field_type,
};
pub use picker::{ContextMenuAction, ContextMenuItem, GraphContextMenu, NodePicker, PickerClick};

/// Active marquee box-selection rectangle in canvas-local coordinates.
#[derive(Clone, Copy, Debug)]
pub struct BoxSelect {
    /// Drag start X in canvas-local physical pixels.
    pub start_cx: f32,
    /// Drag start Y in canvas-local physical pixels.
    pub start_cy: f32,
    /// Current pointer X in canvas-local physical pixels.
    pub cur_cx: f32,
    /// Current pointer Y in canvas-local physical pixels.
    pub cur_cy: f32,
    /// True when `Shift` was held to add to the existing selection.
    pub additive: bool,
}

/// Active `Ctrl+Right-Drag` knife-cut stroke crossing wires in canvas-local pixels.
#[derive(Clone, Debug)]
pub struct WireCut {
    /// Polyline points traced by the pointer in canvas-local coordinates.
    pub points: Vec<(f32, f32)>,
}

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Weak;
use std::time::Duration;

use entelechy_kernel::clock::{Moment, now as clock_now};

use entelechy_graph::Graph;
use entelechy_stage::{PreviewKind, hud};

use crate::theme::InspectorTheme;
use layout::subgraph_prefix;

/// Visual layout mode for the native Node Graph canvas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GraphLayoutMode {
    /// Spiral galaxy constellation (golden-angle seed + cluster force + arm twist).
    #[default]
    Nebula,
    /// Concentric topological rings around the galaxy origin.
    Ring,
    /// Barycenter-sorted left-to-right DAG dataflow with dot grid.
    Flow,
    /// Bottom-to-top Living Seed vertical DAG network (inputs/roots at bottom,
    /// outputs blooming upward, vertical S-curve ports).
    Seed,
}

impl GraphLayoutMode {
    /// All supported layout modes in toolbar display order.
    pub const ALL: [Self; 4] = [Self::Nebula, Self::Ring, Self::Flow, Self::Seed];

    /// Parses a command argument (`nebula`, `ring`, `flow`, `seed`, `up`, `rise`, ...).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "nebula" | "cosmos" | "galaxy" | "n" => Some(Self::Nebula),
            "ring" | "orbit" | "radial" | "o" => Some(Self::Ring),
            "flow" | "lr" | "river" | "dag" => Some(Self::Flow),
            "seed" | "rise" | "up" | "bt" | "vert" | "vertical" | "houdini" | "tree" => {
                Some(Self::Seed)
            }
            _ => None,
        }
    }

    /// Short lowercase display label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Nebula => "nebula",
            Self::Ring => "ring",
            Self::Flow => "flow",
            Self::Seed => "seed",
        }
    }
}

/// Static proof-carrying safety badge cached for a graph node's Kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProofBadge {
    /// Not yet proved in this session (or Kernel generation changed).
    #[default]
    Unchecked,
    /// Statically proven strictly finite and division-by-zero-free.
    Proved,
    /// Interval prover reported a potential bound, NaN, or division-by-zero risk.
    Caution,
}

/// Semantic category of a visible star/card in the Node Graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphNodeKind {
    /// External graph input (`in:*`).
    Input,
    /// Compute kernel node.
    Node,
    /// Collapsed dotted-prefix subgraph (`grp:*`).
    Subgraph,
    /// Named scene output (`out:*`).
    Output,
    /// Uncommitted canvas draft node awaiting required input wiring.
    Draft,
}

/// Direction of a node port socket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PortDirection {
    /// Consuming input socket.
    Input,
    /// Producing output socket.
    Output,
}

/// Metadata for one rendered input or output port on a [`GraphItem`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphPort {
    /// Port name as declared on the Kernel, subgraph, input, or output.
    pub name: String,
    /// Human-readable Field type (`Image`, `Grid<Float>`, `Rows<Vec3>`, ...).
    pub ty: String,
    /// Normalized type key used for compatibility checks and socket colors.
    pub norm_ty: String,
    /// Socket direction.
    pub direction: PortDirection,
    /// For input ports: whether a connection is currently attached.
    pub bound: bool,
    /// For input ports: whether the connection carries `<~` previous-frame state.
    pub is_state: bool,
    /// For input ports: compact source expression label when bound.
    pub source_label: Option<String>,
}

/// Canvas-local hit anchor for one rendered node port socket (`Flow` / `Seed`).
#[derive(Clone, Debug, PartialEq)]
pub struct GraphPortHit {
    /// Owning visible node id (`sim`, `in:tex`, `out:result`, or draft id).
    pub node_id: String,
    /// Port name.
    pub port: String,
    /// Declared Field type string.
    pub ty: String,
    /// Normalized Field type string.
    pub norm_ty: String,
    /// Socket direction.
    pub direction: PortDirection,
    /// True when the owning item is an uncommitted canvas draft node.
    pub is_draft: bool,
    /// True when this input socket currently has an incoming connection.
    pub bound: bool,
    /// True when this input socket carries `<~` committed state.
    pub is_state: bool,
    /// Canvas-local center X in physical pixels.
    pub cx: f32,
    /// Canvas-local center Y in physical pixels.
    pub cy: f32,
}

/// Canvas-local sampled curve used for zero-alloc edge hover, splice, and knife hit-testing.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphEdgeHit {
    /// Producing visible node id.
    pub from_node: String,
    /// Producing output port name.
    pub from_port: String,
    /// Consuming visible node id.
    pub to_node: String,
    /// Consuming input port name.
    pub to_port: String,
    /// True when the wire carries `<~` state.
    pub is_state: bool,
    /// True when either endpoint is an uncommitted canvas draft node.
    pub is_draft: bool,
    /// Precomputed canvas-local AABB `[min_x, min_y, max_x, max_y]` for O(1) rejection.
    pub aabb: [f32; 4],
    /// Fixed stack-allocated 10-point sampled polyline (zero per-edge heap allocation).
    pub pts: [(f32, f32); 10],
}

/// Active interactive wire drag session from a port socket.
#[derive(Clone, Debug)]
pub struct WireDrag {
    /// Visible node id where the wire drag started.
    pub anchor_node: String,
    /// Port name where the wire drag started.
    pub anchor_port: String,
    /// Declared Field type on the anchor port.
    pub anchor_ty: String,
    /// Normalized Field type on the anchor port.
    pub anchor_norm_ty: String,
    /// Direction of the anchor port.
    pub anchor_dir: PortDirection,
    /// Whether the anchor belongs to a draft node.
    pub anchor_is_draft: bool,
    /// Canvas-local anchor center X.
    pub start_cx: f32,
    /// Canvas-local anchor center Y.
    pub start_cy: f32,
    /// Current canvas-local pointer X.
    pub cursor_cx: f32,
    /// Current canvas-local pointer Y.
    pub cursor_cy: f32,
    /// Compatible target socket currently snapped under the pointer, if any.
    pub snap_target: Option<GraphPortHit>,
}

/// One node-level kernel parameter (not bound to a scene `GraphParam`) exposed
/// for direct editing and one-click promotion to a live scene parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeParamEntry {
    /// Kernel parameter name.
    pub name: String,
    /// Declared type string (`Float`, `Int`, `Bool`, `Vec3`, ...).
    pub ty: String,
    /// Effective current value (node literal override or kernel manifest default).
    pub value: entelechy_kernel::Value,
    /// Kernel manifest default value.
    pub default: entelechy_kernel::Value,
    /// True when the node explicitly overrides the kernel default in `.esn`.
    pub is_overridden: bool,
    /// Declarative `@param(...)` / `@color` / `@range(...)` / `enum` UI metadata.
    pub ui_meta: entelechy_session::ParamUiMeta,
}

/// Houdini-style inspection snapshot for a selected node, subgraph, or I/O star.
#[derive(Clone, Debug)]
pub struct GraphNodeDetail {
    /// Visible graph item ID (`field`, `grp:raster`, `in:img`, `out:result`).
    pub id: String,
    /// Semantic item category.
    pub kind: GraphNodeKind,
    /// Kernel ID (for compute nodes).
    pub kernel: Option<String>,
    /// Concise leading `///` documentation summary for the node's Kernel, if any.
    pub doc: Option<String>,
    /// Live published kernel generation (when loaded in runtime).
    pub generation: Option<u64>,
    /// Live GPU execution time in milliseconds (when telemetry is available).
    pub gpu_ms: Option<f64>,
    /// Output preview kind (`Image`, `Grid`, `Rows`, `None`).
    pub preview_kind: PreviewKind,
    /// Editable scene `GraphParam` names feeding this node (via `node.params` or `node.domain`).
    pub graph_params: Vec<String>,
    /// Fixed node literal overrides and kernel manifest default parameters.
    pub literal_params: Vec<(String, String)>,
    /// Structured editable node-level parameters not yet bound to a scene `GraphParam`.
    pub node_params: Vec<NodeParamEntry>,
    /// Bound inputs `(port_name, source_label, is_state_previous)`.
    pub inputs: Vec<(String, String, bool)>,
    /// Output port labels from the kernel manifest.
    pub outputs: Vec<String>,
    /// Child node IDs when inspecting a folded subgraph.
    pub child_nodes: Vec<String>,
    /// Whether this node participates in a `<~` committed state loop.
    pub is_state_holder: bool,
    /// True when the node's Kernel declares `input.read` (interactive viewport tool).
    pub reads_input: bool,
    /// True when the node's Kernel carries an explicit `@tool` annotation.
    pub tool_annotated: bool,
    /// Optional `@tool(category = "...")` label.
    pub tool_category: Option<String>,
    /// Declarative UI/tool metadata per parameter name (covers both scene-bound and node-local params).
    pub param_ui_meta: BTreeMap<String, entelechy_session::ParamUiMeta>,
    /// Committed `<~` state producer `(node_id, port_name)` pairs feeding this node
    /// (targeted by one-click `[reset state]` inside the `TOOL` pane).
    pub state_ports: Vec<(String, String)>,
    /// Suggested 1-click `(from_out_port, to_in_port)` self-feedback loop when
    /// this node holds a stateless `<-` feedback input (`prev` / `state`) with
    /// a compatible output port and no active `<~` loop yet.
    pub suggested_state_loop: Option<(String, String)>,
    /// Live RGB swatches sampled from an upstream `@palette` `Rows<Vec4>` Field:
    /// `Some((target_param_name, rgb_swatches))`.
    pub live_palette: Option<(String, Vec<[u8; 3]>)>,
    /// Live tool slots sampled from an upstream `@toolbox` `Rows<IVec4>` Field:
    /// `Some((target_param_name, slots))` where each slot is `[kind, icon, size, flags]`.
    pub live_toolbox: Option<(String, Vec<[i32; 4]>)>,
}

impl GraphNodeDetail {
    /// Returns `true` when this node (or folded `@tool` subgraph) exposes
    /// interactive tool or stateful workbench capabilities (`@tool`,
    /// `requires input.read`, or `<~` state feedback), unlocking the optional
    /// `[PARAMS | TOOL | KERNEL]` pane.
    pub fn is_tool_node(&self) -> bool {
        (self.kind == GraphNodeKind::Node
            && (self.tool_annotated || self.reads_input || !self.state_ports.is_empty()))
            || (self.kind == GraphNodeKind::Subgraph && self.tool_annotated)
    }
}

/// One laid-out visible node/star in world coordinates.
#[derive(Clone, Debug)]
pub struct GraphItem {
    /// Unique visible ID (`field`, `grp:raster`, `in:tex`, `out:result`).
    pub id: String,
    /// Display title.
    pub label: String,
    /// Compact subtitle (kernel short name, child count, or output target).
    pub sub: String,
    /// Semantic kind.
    pub kind: GraphNodeKind,
    /// Backing kernel ID (empty for inputs, outputs, and folded subgraphs).
    pub kernel: String,
    /// Subgraph prefix when `kind == GraphNodeKind::Subgraph`.
    pub group_prefix: Option<String>,
    /// Topological layer rank.
    pub rank: usize,
    /// Whether the node reads or feeds `<~` committed state.
    pub has_memory: bool,
    /// Whether the node produces a previewable `Image` output.
    pub is_image: bool,
    /// Whether the node is an in-graph reverse-mode differentiation (`grad`) node.
    pub is_grad: bool,
    /// Whether the node's Kernel declares `stop_grad(...)` gradient barriers.
    pub has_stop_grad: bool,
    /// World-space card width.
    pub w: f32,
    /// World-space card height.
    pub h: f32,
    /// Laid-out base world X (top-left of card).
    pub base_x: f32,
    /// Laid-out base world Y (top-left of card).
    pub base_y: f32,
    /// Current world X including user drag offset.
    pub x: f32,
    /// Current world Y including user drag offset.
    pub y: f32,
    /// Declared input port sockets in display order.
    pub in_ports: Vec<GraphPort>,
    /// Declared output port sockets in display order.
    pub out_ports: Vec<GraphPort>,
    /// Deterministic `[0, 1)` phase for organic breathing animation.
    pub(super) phase: f32,
}

/// One directed connection between visible graph items.
#[derive(Clone, Debug)]
pub struct GraphEdge {
    /// Producing visible item ID.
    pub from: String,
    /// Producing output port name (empty when merged across multiple ports in star views).
    pub from_port: String,
    /// Consuming visible item ID.
    pub to: String,
    /// Consuming input port name (empty when merged across multiple ports in star views).
    pub to_port: String,
    /// True when the wire carries `<~` committed previous-frame state.
    pub state: bool,
    /// True when this edge involves an uncommitted canvas draft node.
    pub is_draft: bool,
    /// Number of merged port wires between the same pair.
    pub count: usize,
    /// Pre-resolved index into `GraphCanvas::items` for `from`.
    pub(super) from_idx: usize,
    /// Pre-resolved index into `GraphCanvas::items` for `to`.
    pub(super) to_idx: usize,
    /// Deterministic `[0, 1)` phase for living dataflow pulses.
    pub(super) phase: f32,
}

/// Canvas-local hit rectangle for one rendered node card or star.
#[derive(Clone, Debug)]
pub struct GraphHit {
    /// Visible item ID.
    pub id: String,
    /// Semantic item category.
    pub kind: GraphNodeKind,
    /// Canvas-local `(x, y, w, h)` bounds clipped to the canvas viewport.
    pub rect: (u32, u32, u32, u32),
}

pub(super) const CARD_H: f32 = 34.0;
pub(super) const AI_NODE_FLASH: Duration = Duration::from_millis(2400);
pub(super) const MAX_AMBIENT_PULSES: usize = 42;
pub(super) const MAX_AMBIENT_TWINKLES: usize = 28;
pub(super) const MIN_GRAPH_ZOOM: f32 = 0.005;
pub(super) const MAX_GRAPH_ZOOM: f32 = 2.4;
pub(super) const MIN_EFF_SCALE: f32 = 0.004;

/// L0 backdrop cache key (camera/viewport/theme/layout invariant to hover, select, pv, and timings).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BackdropKey {
    pub(super) vw: u32,
    pub(super) vh: u32,
    pub(super) scale: u32,
    pub(super) mode: GraphLayoutMode,
    pub(super) theme: InspectorTheme,
    pub(super) glass_alpha_scale: u8,
    pub(super) layout_sig: u64,
    pub(super) drag_rev: u64,
    pub(super) cam_x_bits: u32,
    pub(super) cam_y_bits: u32,
    pub(super) zoom_bits: u32,
}

/// L1 static graph scene key (edges + cards/stars composited over L0 backdrop).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StaticLayerKey {
    pub(super) backdrop: BackdropKey,
    pub(super) drag_rev: u64,
    pub(super) selected: Option<String>,
    pub(super) selected_sig: u64,
    pub(super) hovered: Option<String>,
    pub(super) hovered_port: Option<(String, String, PortDirection)>,
    pub(super) hovered_edge: Option<(String, String, String, String)>,
    pub(super) wire_anchor: Option<(String, String, PortDirection)>,
    pub(super) preview_node: Option<String>,
    pub(super) draft_rev: u64,
    pub(super) ai_active_sig: u64,
    pub(super) timings_sig: u64,
    pub(super) proof_rev: u64,
    pub(super) search_sig: u64,
    pub(super) show_labels: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum PulseCurve {
    Quad((f32, f32), (f32, f32), (f32, f32)),
    Cubic((f32, f32), (f32, f32), (f32, f32), (f32, f32)),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CachedEdgePulse {
    pub(super) curve: PulseCurve,
    pub(super) rgb: (u8, u8, u8),
    pub(super) bright: f32,
    pub(super) speed: f32,
    pub(super) phase: f32,
    pub(super) dual: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CachedTwinkle {
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) radius: f32,
    pub(super) rgb: (u8, u8, u8),
    pub(super) intensity: f32,
    pub(super) phase: f32,
    pub(super) speed: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CachedStarOrbiter {
    pub(super) cx: f32,
    pub(super) cy: f32,
    pub(super) ring_r: f32,
    pub(super) rgb: (u8, u8, u8),
    pub(super) phase: f32,
    pub(super) speed: f32,
}

#[derive(Clone, Debug)]
pub(super) struct CachedStarTooltip {
    pub(super) cx: f32,
    pub(super) cy: f32,
    pub(super) base_r: f32,
    pub(super) label: String,
    pub(super) sub: String,
    pub(super) lbl_col: u32,
    pub(super) border_col: u32,
}

#[derive(Debug, Default)]
pub(super) struct StaticLayerCache {
    /// L0 key & cached backdrop pixels (nebula clouds + starfield OR dot-grid).
    pub(super) backdrop_key: Option<BackdropKey>,
    pub(super) backdrop_panel: hud::Panel,
    pub(super) backdrop_rebuilds: u64,
    /// L1 key & cached static graph layer (backdrop + wires + cards/stars).
    pub(super) key: Option<StaticLayerKey>,
    pub(super) panel: hud::Panel,
    /// Reusable coarse-grid RGB nebula glow accumulator (`div = 4` on HiDPI, `2` on 1x).
    pub(super) nebula_acc: Vec<[u8; 3]>,
    /// Canvas-local hit boxes (queried directly with zero per-frame cloning).
    pub(super) local_hits: Vec<GraphHit>,
    /// Canvas-local port socket hit anchors (`Flow` / `Seed`).
    pub(super) local_port_hits: Vec<GraphPortHit>,
    /// Canvas-local wire polylines for hover & right-click hit-testing (`Flow` / `Seed`).
    pub(super) local_edge_hits: Vec<GraphEdgeHit>,
    pub(super) pulses: Vec<CachedEdgePulse>,
    pub(super) twinkles: Vec<CachedTwinkle>,
    pub(super) orbiters: Vec<CachedStarOrbiter>,
    pub(super) tooltips: Vec<CachedStarTooltip>,
    /// Canvas-local `(x, y, radius)` of the galaxy core nucleus for subtle breathing shimmer.
    pub(super) core_glow: Option<(f32, f32, f32)>,
    pub(super) scale: u32,
    pub(super) text_scale: u32,
    pub(super) theme: InspectorTheme,
}

/// Stateful interactive 4-mode visual Node Graph canvas owned by [`crate::inspector::Inspector`].
#[derive(Debug)]
pub struct GraphCanvas {
    pub(super) mode: GraphLayoutMode,
    pub(super) selected: Option<String>,
    pub(super) selected_set: BTreeSet<String>,
    pub(super) hovered: Option<String>,
    pub(super) collapsed_groups: BTreeSet<String>,
    pub(super) collapsed_rev: u64,
    pub(super) auto_folded_sig: Option<u64>,
    pub(super) node_offsets: BTreeMap<(GraphLayoutMode, String), (f32, f32)>,
    pub(super) drag_rev: u64,
    pub(super) proof_badges: BTreeMap<String, (u64, ProofBadge)>,
    pub(super) proof_checked_runtime_rev: u64,
    pub(super) proof_rev: u64,
    pub(super) cam_x: f32,
    pub(super) cam_y: f32,
    pub(super) zoom: f32,
    pub(super) needs_fit: bool,
    pub(super) layout_sig: u64,
    pub(super) cached_graph: Option<Weak<Graph>>,
    pub(super) cached_mode: GraphLayoutMode,
    pub(super) cached_collapsed_rev: u64,
    pub(super) items: Vec<GraphItem>,
    pub(super) edges: Vec<GraphEdge>,
    pub(super) foldable_groups: Vec<String>,
    /// Panel-local canvas viewport `(x, y, w, h)` from the most recent render.
    pub(super) viewport: (u32, u32, u32, u32),
    /// Recent AI-published kernel IDs pulsing on the live graph.
    pub(super) ai_kernel_flash: BTreeMap<String, Moment>,
    /// Active lowercase search filter highlighting matching nodes/stars.
    pub(super) search_query: String,
    /// Whether node names are displayed across all 4 graph modes (hovered nodes always show).
    pub(super) show_labels: bool,
    /// Last node click `(id, when)` for double-click preview flag.
    pub(super) last_click: Option<(String, Moment)>,
    /// Uncommitted canvas draft nodes staged before all required inputs are wired.
    pub(super) draft_nodes: Vec<DraftNode>,
    pub(super) draft_rev: u64,
    /// Desired world-space placement for newly committed nodes so they land under cursor.
    pub(super) pending_drop_pos: BTreeMap<String, (f32, f32)>,
    /// Per-scene Undo / Redo snapshot stack for interactive graph topology edits.
    undo_stack: Vec<edit::GraphUndoEntry>,
    redo_stack: Vec<edit::GraphUndoEntry>,
    /// Last observed `(scene_uri, universe_branch, scene_text)` for detecting
    /// AI protocol / external `compose` edits into the shared Undo stack.
    #[cfg(feature = "documents")]
    pub(super) last_known_scene: Option<(String, String, String)>,
    /// Last `session.position().0` checked by `observe_scene_changes` (O(1) steady-frame guard).
    #[cfg(feature = "documents")]
    pub(super) last_observed_rev: u64,
    /// Active interactive wire drag session from a port socket, if any.
    pub(super) wire_drag: Option<WireDrag>,
    /// Currently hovered port socket (`Flow` / `Seed`).
    pub(super) hovered_port: Option<GraphPortHit>,
    /// Currently hovered wire (`Flow` / `Seed`).
    pub(super) hovered_edge: Option<GraphEdgeHit>,
    /// Active searchable Node Picker overlay floating over the canvas.
    pub(super) picker: Option<NodePicker>,
    /// Cached + background-prewarmed Catalog index (eliminates open-picker stutter).
    catalog_index: picker::CatalogIndex,
    /// Active lightweight right-click Context Menu floating over the canvas.
    pub(super) context_menu: Option<GraphContextMenu>,
    /// Active marquee box selection rectangle, if dragging across empty canvas.
    pub(super) box_select: Option<BoxSelect>,
    /// Active `Ctrl+Right-Drag` knife wire-cut gesture, if tracing across wires.
    pub(super) wire_cut: Option<WireCut>,
    /// Highlighted wire under a single dragged node ready for drop-on-wire auto-splice.
    pub(super) splice_target: Option<GraphEdgeHit>,
    /// In-canvas node clipboard for `Ctrl+C` / `Ctrl+V` / `Ctrl+D`.
    node_clipboard: Vec<edit::ClipboardNode>,
    /// True when the latest pointer interaction came from a finger touch screen
    /// (expands socket/wire/star hit targets without affecting desktop mice).
    touch_mode: bool,
    /// Quantized alpha multiplier (`0..=255`) matching Studio's live glass
    /// opacity (`255` when maximized / opaque) so the canvas backdrop blends
    /// seamlessly with the outer drawer.
    pub(super) glass_alpha_scale: u8,
    /// True while a pointer is actively dragging node(s), suppressing redundant
    /// L0 nebula backdrop rebuilds until release.
    pub(super) node_dragging: bool,
    /// Unsnapped `(id, start_x, start_y)` anchor positions for the active node drag.
    pub(super) drag_raw_anchor: Vec<(String, f32, f32)>,
    /// Unsnapped accumulated world-space `(dx, dy)` delta for the active node drag.
    pub(super) drag_raw_accum: (f32, f32),
    /// Optional world-space X/Y alignment guide coordinates shown subtly while
    /// dragging a card in `Flow` / `Seed` mode.
    pub(super) align_guide_x: Option<f32>,
    pub(super) align_guide_y: Option<f32>,
    /// Canvas-local bounds `(x, y, w, h)` of the bottom-right zoom/stats micro-HUD
    /// badge (clickable to Fit graph cleanly).
    pub(super) hud_fit_rect: (u32, u32, u32, u32),
    /// Optional damped camera glide target `(target_x, target_y, target_zoom, last_tick)`.
    pub(super) cam_glide: Option<(f32, f32, f32, Moment)>,
    /// 3-tier pixel cache (L0 Backdrop -> L1 Static Graph -> L2 24 Hz Dynamic).
    pub(super) static_cache: StaticLayerCache,
}

impl Default for GraphCanvas {
    fn default() -> Self {
        Self {
            mode: GraphLayoutMode::Nebula,
            selected: None,
            selected_set: BTreeSet::new(),
            hovered: None,
            collapsed_groups: BTreeSet::new(),
            collapsed_rev: 0,
            auto_folded_sig: None,
            node_offsets: BTreeMap::new(),
            drag_rev: 0,
            proof_badges: BTreeMap::new(),
            proof_checked_runtime_rev: u64::MAX,
            proof_rev: 0,
            cam_x: 0.0,
            cam_y: 0.0,
            zoom: 1.0,
            needs_fit: true,
            layout_sig: 0,
            cached_graph: None,
            cached_mode: GraphLayoutMode::Nebula,
            cached_collapsed_rev: u64::MAX,
            items: Vec::new(),
            edges: Vec::new(),
            foldable_groups: Vec::new(),
            viewport: (0, 0, 0, 0),
            ai_kernel_flash: BTreeMap::new(),
            search_query: String::new(),
            show_labels: true,
            last_click: None,
            draft_nodes: Vec::new(),
            draft_rev: 0,
            pending_drop_pos: BTreeMap::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            #[cfg(feature = "documents")]
            last_known_scene: None,
            #[cfg(feature = "documents")]
            last_observed_rev: u64::MAX,
            wire_drag: None,
            hovered_port: None,
            hovered_edge: None,
            picker: None,
            catalog_index: picker::CatalogIndex::default(),
            context_menu: None,
            box_select: None,
            wire_cut: None,
            splice_target: None,
            node_clipboard: Vec::new(),
            touch_mode: false,
            glass_alpha_scale: 51,
            node_dragging: false,
            drag_raw_anchor: Vec::new(),
            drag_raw_accum: (0.0, 0.0),
            align_guide_x: None,
            align_guide_y: None,
            hud_fit_rect: (0, 0, 0, 0),
            cam_glide: None,
            static_cache: StaticLayerCache::default(),
        }
    }
}

impl GraphCanvas {
    /// Active visual layout mode (`Nebula`, `Ring`, `Flow`, or `Seed`).
    pub fn mode(&self) -> GraphLayoutMode {
        self.mode
    }

    /// Sets the canvas backdrop's alpha multiplier (`0.0..=1.0`, or `1.0` when
    /// maximized) to match Studio's live adjustable glass opacity.
    pub fn set_glass_opacity(&mut self, opacity: f32) {
        self.glass_alpha_scale = (opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    /// Enables or disables touch-expanded hit radii for fingers/tablets.
    pub fn set_touch_mode(&mut self, touch: bool) {
        self.touch_mode = touch;
    }

    /// Whether touch-expanded hit radii are active.
    pub fn is_touch_mode(&self) -> bool {
        self.touch_mode
    }

    /// Current camera zoom scale factor.
    pub fn zoom(&self) -> f32 {
        self.zoom
    }

    /// Switches the visual layout mode and schedules an auto-fit.
    pub fn set_mode(&mut self, mode: GraphLayoutMode) {
        if self.mode != mode {
            self.mode = mode;
            self.layout_sig = 0;
            self.cached_graph = None;
            self.cam_glide = None;
            self.needs_fit = true;
            self.invalidate_caches();
        }
    }

    /// Currently selected primary visible node ID, or `None` when viewing scene-level params.
    pub fn selected(&self) -> Option<&str> {
        self.selected.as_deref()
    }

    /// All currently selected visible node IDs (for multi-select drag, duplicate, and batch delete).
    pub fn selected_set(&self) -> &BTreeSet<String> {
        &self.selected_set
    }

    /// Returns `true` when `id` is part of the current selection.
    pub fn is_selected(&self, id: &str) -> bool {
        self.selected.as_deref() == Some(id) || self.selected_set.contains(id)
    }

    /// Selects a single visible node ID (replacing any multi-selection), or
    /// `None` to clear selection and return to scene-level params.
    pub fn select(&mut self, id: Option<String>) {
        self.selected_set.clear();
        if let Some(ref s) = id {
            self.selected_set.insert(s.clone());
        }
        self.selected = id;
    }

    /// Toggles `id` inside the multi-selection set (`Shift+Click` behavior).
    pub fn toggle_select(&mut self, id: String) {
        if self.selected_set.remove(&id) {
            if self.selected.as_deref() == Some(id.as_str()) {
                self.selected = self.selected_set.iter().next().cloned();
            }
        } else {
            self.selected_set.insert(id.clone());
            self.selected = Some(id);
        }
    }

    /// Selects every visible item on the canvas (`Ctrl+A`).
    pub fn select_all(&mut self) {
        self.selected_set.clear();
        for it in &self.items {
            self.selected_set.insert(it.id.clone());
        }
        if self
            .selected
            .as_deref()
            .is_none_or(|s| !self.selected_set.contains(s))
        {
            self.selected = self.items.first().map(|it| it.id.clone());
        }
    }

    /// Resets manual node offsets for the active layout mode and auto-fits the view.
    pub fn reset_layout(&mut self) {
        let mode = self.mode;
        self.node_offsets.retain(|(m, _), _| *m != mode);
        for it in &mut self.items {
            if it.kind != GraphNodeKind::Draft {
                it.x = it.base_x;
                it.y = it.base_y;
            }
        }
        self.drag_rev = self.drag_rev.wrapping_add(1);
        self.cam_glide = None;
        self.needs_fit = true;
        self.invalidate_caches();
    }

    /// Centers and frames the currently selected node(s) (`F` key), or frames the
    /// whole graph when nothing is selected.
    pub fn focus_selection(&mut self) {
        let cosmic_stars = matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring);
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut count = 0usize;
        for it in &self.items {
            if self.is_selected(&it.id) {
                if cosmic_stars {
                    let cx = it.x + it.w * 0.5;
                    let cy = it.y + it.h * 0.5;
                    min_x = min_x.min(cx);
                    min_y = min_y.min(cy);
                    max_x = max_x.max(cx);
                    max_y = max_y.max(cy);
                } else {
                    min_x = min_x.min(it.x);
                    min_y = min_y.min(it.y);
                    max_x = max_x.max(it.x + it.w);
                    max_y = max_y.max(it.y + it.h);
                }
                count += 1;
            }
        }
        if count == 0 {
            self.request_fit();
            return;
        }
        self.cam_x = (min_x + max_x) * 0.5;
        self.cam_y = (min_y + max_y) * 0.5;
        let (_, _, vw, vh) = self.viewport;
        if vw > 0 && vh > 0 {
            let s = self.static_cache.scale.max(1) as f32;
            let bw = (max_x - min_x).max(if cosmic_stars { 80.0 } else { 160.0 });
            let bh = (max_y - min_y).max(if cosmic_stars { 60.0 } else { 96.0 });
            let pad_x = (if cosmic_stars { 36.0 } else { 29.0 } * s).min(vw as f32 * 0.18);
            let pad_y = (if cosmic_stars { 28.0 } else { 25.0 } * s).min(vh as f32 * 0.18);
            let avail_w = (vw as f32 - pad_x * 2.0).max(24.0 * s) / s;
            let avail_h = (vh as f32 - pad_y * 2.0).max(24.0 * s) / s;
            self.zoom = (avail_w / bw).min(avail_h / bh).clamp(MIN_GRAPH_ZOOM, 1.35);
        } else if self.zoom < 0.72 {
            self.zoom = 0.72;
        }
        self.cam_glide = None;
        self.needs_fit = false;
        self.static_cache.key = None;
    }

    /// Currently hovered visible node ID.
    pub fn hovered(&self) -> Option<&str> {
        self.hovered.as_deref()
    }

    /// Updates hovered node ID; returns `true` when hover changed.
    pub fn set_hovered(&mut self, id: Option<String>) -> bool {
        if self.hovered != id {
            self.hovered = id;
            true
        } else {
            false
        }
    }

    /// Schedules framing the whole graph cleanly inside the viewport on next render.
    pub fn request_fit(&mut self) {
        self.cam_glide = None;
        self.needs_fit = true;
    }

    /// Computes the `(cam_x, cam_y, zoom)` framing target for either the selected
    /// node(s) (`selection_only = true`) or the entire graph.
    pub(super) fn compute_frame_target(&self, selection_only: bool) -> Option<(f32, f32, f32)> {
        let (_, _, vw, vh) = self.viewport;
        if self.items.is_empty() || vw == 0 || vh == 0 {
            return None;
        }
        let cosmic_stars = matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring);
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut count = 0usize;
        for it in &self.items {
            if selection_only && !self.is_selected(&it.id) {
                continue;
            }
            if cosmic_stars {
                let cx = it.x + it.w * 0.5;
                let cy = it.y + it.h * 0.5;
                min_x = min_x.min(cx);
                min_y = min_y.min(cy);
                max_x = max_x.max(cx);
                max_y = max_y.max(cy);
            } else {
                min_x = min_x.min(it.x);
                min_y = min_y.min(it.y);
                max_x = max_x.max(it.x + it.w);
                max_y = max_y.max(it.y + it.h);
            }
            count += 1;
        }
        if count == 0 {
            return if selection_only {
                self.compute_frame_target(false)
            } else {
                None
            };
        }
        let s = self.static_cache.scale.max(1) as f32;
        let (bw, bh, pad_x, pad_y) = if cosmic_stars {
            (
                (max_x - min_x).max(80.0),
                (max_y - min_y).max(60.0),
                (36.0 * s).min(vw as f32 * 0.18),
                (28.0 * s).min(vh as f32 * 0.18),
            )
        } else {
            let min_w = if selection_only { 160.0 } else { 120.0 };
            let min_h = if selection_only { 96.0 } else { 80.0 };
            (
                (max_x - min_x).max(min_w),
                (max_y - min_y).max(min_h),
                (24.0 * s).min(vw as f32 * 0.16) + 5.0 * s,
                (20.0 * s).min(vh as f32 * 0.16) + 5.0 * s,
            )
        };
        let avail_w = (vw as f32 - pad_x * 2.0).max(24.0 * s) / s;
        let avail_h = (vh as f32 - pad_y * 2.0).max(24.0 * s) / s;
        let tx = (min_x + max_x) * 0.5;
        let ty = (min_y + max_y) * 0.5;
        let tz = (avail_w / bw).min(avail_h / bh).clamp(MIN_GRAPH_ZOOM, 1.35);
        Some((tx, ty, tz))
    }

    /// Starts a smooth 130ms damped camera glide to frame the whole graph (falling
    /// back to immediate fit when viewport is not initialized yet).
    pub fn glide_fit(&mut self) {
        if let (Some((tx, ty, tz)), Some(now)) = (self.compute_frame_target(false), clock_now()) {
            self.needs_fit = false;
            self.cam_glide = Some((tx, ty, tz, now));
        } else {
            self.request_fit();
        }
    }

    /// Starts a smooth damped camera glide to frame the current selection (or whole graph).
    pub fn glide_focus_selection(&mut self) {
        if let (Some((tx, ty, tz)), Some(now)) = (self.compute_frame_target(true), clock_now()) {
            self.needs_fit = false;
            self.cam_glide = Some((tx, ty, tz, now));
        } else {
            self.focus_selection();
        }
    }

    /// Advances any active camera glide smoothly; returns `true` when camera moved.
    pub fn step_camera_glide(&mut self) -> bool {
        let Some((tx, ty, tz, prev)) = self.cam_glide else {
            return false;
        };
        let Some(now) = clock_now() else {
            self.cam_x = tx;
            self.cam_y = ty;
            self.zoom = tz;
            self.cam_glide = None;
            return true;
        };
        let dt = now.since(prev).as_secs_f32().clamp(0.008, 0.08);
        let alpha = 1.0 - (-dt * 22.0).exp();
        self.cam_x += (tx - self.cam_x) * alpha;
        self.cam_y += (ty - self.cam_y) * alpha;
        self.zoom += (tz - self.zoom) * alpha;
        let settled = (tx - self.cam_x).abs() < 0.4
            && (ty - self.cam_y).abs() < 0.4
            && (tz - self.zoom).abs() < 0.002;
        if settled {
            self.cam_x = tx;
            self.cam_y = ty;
            self.zoom = tz;
            self.cam_glide = None;
        } else {
            self.cam_glide = Some((tx, ty, tz, now));
        }
        self.static_cache.key = None;
        true
    }

    /// True while a smooth camera glide is still settling.
    pub fn is_camera_gliding(&self) -> bool {
        self.cam_glide.is_some()
    }

    /// Marks active node drag state so L0 backdrop stays cached during dragging
    /// and smart alignment guides / unsnapped drag accumulators clear on release.
    pub fn set_node_dragging(&mut self, active: bool) {
        if self.node_dragging != active {
            self.node_dragging = active;
            if !active {
                self.drag_raw_anchor.clear();
                self.drag_raw_accum = (0.0, 0.0);
                self.align_guide_x = None;
                self.align_guide_y = None;
                // Trigger one clean L0 nebula refresh on release if nodes moved.
                if matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring) {
                    self.static_cache.backdrop_key = None;
                }
            }
        }
    }

    /// Aligns all currently selected nodes (2+) horizontally (shared center Y)
    /// or vertically (shared center X). Returns `true` when any node moved.
    pub fn align_selected(&mut self, horizontal: bool) -> bool {
        if self.selected_set.len() < 2 {
            return false;
        }
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for it in &self.items {
            if self.selected_set.contains(&it.id) {
                sum += if horizontal {
                    it.y + it.h * 0.5
                } else {
                    it.x + it.w * 0.5
                };
                count += 1;
            }
        }
        if count < 2 {
            return false;
        }
        let target = sum / count as f32;
        let mut moved = false;
        for it in &mut self.items {
            if !self.selected_set.contains(&it.id) {
                continue;
            }
            if horizontal {
                let ny = target - it.h * 0.5;
                if (ny - it.y).abs() > 0.25 {
                    it.y = ny;
                    moved = true;
                }
            } else {
                let nx = target - it.w * 0.5;
                if (nx - it.x).abs() > 0.25 {
                    it.x = nx;
                    moved = true;
                }
            }
            if it.kind == GraphNodeKind::Draft {
                if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == it.id) {
                    draft.world_x = it.x;
                    draft.world_y = it.y;
                }
            } else {
                self.node_offsets.insert(
                    (self.mode, it.id.clone()),
                    (it.x - it.base_x, it.y - it.base_y),
                );
            }
        }
        if moved {
            self.drag_rev = self.drag_rev.wrapping_add(1);
            self.static_cache.key = None;
        }
        moved
    }

    /// Gently auto-pans the camera when an active wire drag approaches within
    /// 22 logical pixels of the canvas viewport edges; returns `true` if panned.
    pub fn nudge_edge_auto_pan(&mut self, lx: f64, ly: f64, scale: u32) -> bool {
        if self.wire_drag.is_none() {
            return false;
        }
        let (vx, vy, vw, vh) = self.viewport;
        let sf = scale.max(1) as f64;
        let edge = 22.0 * sf;
        if (vw as f64) <= edge * 3.0 || (vh as f64) <= edge * 3.0 {
            return false;
        }
        let cx = lx - vx as f64;
        let cy = ly - vy as f64;
        let mut dx_px = 0.0f64;
        let mut dy_px = 0.0f64;
        let speed = 7.0 * sf;
        if cx < edge {
            dx_px = ((edge - cx) / edge).clamp(0.0, 1.0) * speed;
        } else if cx > vw as f64 - edge {
            dx_px = -((cx - (vw as f64 - edge)) / edge).clamp(0.0, 1.0) * speed;
        }
        if cy < edge {
            dy_px = ((edge - cy) / edge).clamp(0.0, 1.0) * speed;
        } else if cy > vh as f64 - edge {
            dy_px = -((cy - (vh as f64 - edge)) / edge).clamp(0.0, 1.0) * speed;
        }
        if dx_px.abs() > 0.25 || dy_px.abs() > 0.25 {
            self.pan_by(dx_px, dy_px, scale);
            self.static_cache.key = None;
            return true;
        }
        false
    }

    /// Returns `true` when panel-local `(lx, ly)` hits the bottom-right micro-HUD Fit badge.
    pub fn hit_test_hud_fit(&self, lx: u32, ly: u32) -> bool {
        let Some((cx, cy)) = self.panel_to_canvas(lx, ly) else {
            return false;
        };
        let (rx, ry, rw, rh) = self.hud_fit_rect;
        rw > 0 && rh > 0 && cx >= rx && cy >= ry && cx < rx + rw && cy < ry + rh
    }

    /// Whether node names are currently visible across all 4 layout modes
    /// (hovered nodes always reveal their name regardless of this flag).
    pub fn show_labels(&self) -> bool {
        self.show_labels
    }

    /// Sets node label visibility across all 4 layout modes (keeps L0 backdrop cached).
    pub fn set_show_labels(&mut self, show: bool) {
        self.show_labels = show;
    }

    /// Toggles node names on or off across all 4 layout modes and returns the new state.
    pub fn toggle_labels(&mut self) -> bool {
        self.show_labels = !self.show_labels;
        self.show_labels
    }

    /// Current camera world-space center `(cam_x, cam_y)`.
    pub fn camera_center(&self) -> (f32, f32) {
        (self.cam_x, self.cam_y)
    }

    /// Panel-local viewport `(vx, vy, vw, vh)` from the most recent render.
    pub fn viewport(&self) -> (u32, u32, u32, u32) {
        self.viewport
    }

    /// Number of foldable dotted-prefix subgraphs (e.g. `kept.*`, `raster.*`).
    pub fn foldable_count(&self) -> usize {
        self.foldable_groups.len()
    }

    /// Whether any subgraph is currently collapsed.
    pub fn has_collapsed_groups(&self) -> bool {
        !self.collapsed_groups.is_empty()
    }

    /// Toggles collapsing/expanding all foldable dotted-prefix subgraphs at once.
    pub fn toggle_all_groups(&mut self) {
        if self.collapsed_groups.is_empty() {
            for g in &self.foldable_groups {
                self.collapsed_groups.insert(g.clone());
            }
            if let Some(sel) = &self.selected
                && let Some(pfx) = subgraph_prefix(sel)
                && self.collapsed_groups.contains(pfx)
            {
                self.selected = Some(format!("grp:{pfx}"));
            }
        } else {
            self.collapsed_groups.clear();
            if self
                .selected
                .as_deref()
                .is_some_and(|s| s.starts_with("grp:"))
            {
                self.selected = None;
            }
        }
        self.collapsed_rev = self.collapsed_rev.wrapping_add(1);
        self.layout_sig = 0;
        self.cam_glide = None;
        self.needs_fit = true;
        self.invalidate_caches();
    }

    /// Expands one folded subgraph prefix (`kept`, `raster`, ...).
    pub fn expand_group(&mut self, prefix: &str) {
        if self.collapsed_groups.remove(prefix) {
            if self.selected.as_deref() == Some(&format!("grp:{prefix}")) {
                self.selected = None;
            }
            self.collapsed_rev = self.collapsed_rev.wrapping_add(1);
            self.layout_sig = 0;
            self.cam_glide = None;
            self.needs_fit = true;
            self.invalidate_caches();
        }
    }

    /// Collapses one foldable subgraph prefix (`kept`, `raster`, ...).
    pub fn collapse_group(&mut self, prefix: &str) {
        if self.collapsed_groups.insert(prefix.to_owned()) {
            self.selected = Some(format!("grp:{prefix}"));
            self.collapsed_rev = self.collapsed_rev.wrapping_add(1);
            self.layout_sig = 0;
            self.cam_glide = None;
            self.needs_fit = true;
            self.invalidate_caches();
        }
    }

    /// Records a recently AI-published kernel ID so matching node stars pulse live.
    pub fn mark_kernel_touched(&mut self, kernel_id: impl Into<String>) {
        if let Some(now) = clock_now() {
            self.ai_kernel_flash.insert(kernel_id.into(), now);
        }
    }

    /// Whether any AI node pulse highlight is currently animating.
    pub fn has_active_flash(&self) -> bool {
        !self.ai_kernel_flash.is_empty()
    }

    /// Prunes expired AI node pulse highlights and polls background Catalog indexing;
    /// returns `true` when visual state changed.
    pub fn tick(&mut self) -> bool {
        let mut changed = false;
        if self.step_camera_glide() {
            changed = true;
        }
        if self.catalog_index.poll() {
            changed = true;
        }
        if self.ai_kernel_flash.is_empty() {
            return changed;
        }
        let Some(now) = clock_now() else {
            return changed;
        };
        let before = self.ai_kernel_flash.len();
        self.ai_kernel_flash
            .retain(|_, at| now.since(*at) < AI_NODE_FLASH);
        changed || self.ai_kernel_flash.len() != before
    }

    /// Starts non-blocking background Catalog prewarming for `session` and
    /// refreshes an open [`NodePicker`] seamlessly once indexing completes.
    pub fn warm_catalog(&mut self, session: &entelechy_session::Session) -> bool {
        let landed = self.catalog_index.poll();
        self.catalog_index.warm(session, false);
        if landed && self.picker.is_some() {
            let (entries, loading) = self.catalog_index.snapshot_entries(session);
            if let Some(picker) = &mut self.picker {
                picker.update_entries(entries, loading);
            }
            return true;
        }
        landed
    }

    /// Clears cached viewport/hit bounds and closes transient popups/drags when
    /// the graph canvas pane is hidden or collapsed so stale fast-path blits or
    /// coordinate hits can never paint over the sibling pane.
    pub fn clear_viewport(&mut self) {
        self.viewport = (0, 0, 0, 0);
        self.hovered = None;
        self.hovered_port = None;
        self.hovered_edge = None;
        self.picker = None;
        self.context_menu = None;
        self.wire_drag = None;
        self.box_select = None;
        self.wire_cut = None;
        self.splice_target = None;
        self.node_dragging = false;
        self.drag_raw_anchor.clear();
        self.drag_raw_accum = (0.0, 0.0);
        self.align_guide_x = None;
        self.align_guide_y = None;
        self.hud_fit_rect = (0, 0, 0, 0);
        self.cam_glide = None;
    }

    /// Records or updates the cached `(kernel_generation, ProofBadge)` for visible
    /// node `node_id` (zero layout rebuild; repaints only L1 static card/star badges).
    pub fn set_proof_badge(&mut self, node_id: &str, generation: u64, badge: ProofBadge) {
        let changed = match badge {
            ProofBadge::Unchecked => self.proof_badges.remove(node_id).is_some(),
            other => {
                self.proof_badges
                    .insert(node_id.to_owned(), (generation, other))
                    != Some((generation, other))
            }
        };
        if changed {
            self.proof_rev = self.proof_rev.wrapping_add(1);
        }
    }

    /// Returns the cached [`ProofBadge`] for visible node `node_id`.
    #[inline]
    pub fn proof_badge(&self, node_id: &str) -> ProofBadge {
        self.proof_badges
            .get(node_id)
            .map(|(_, b)| *b)
            .unwrap_or(ProofBadge::Unchecked)
    }

    /// Evicts any [`ProofBadge`] whose backing Kernel hot-swapped to a newer
    /// generation (O(1) no-op on steady frames via `runtime.revision()` fast-path)
    /// so proof jewels never lie about modified code.
    pub fn reconcile_proof_generations(&mut self, session: &entelechy_session::Session) {
        if self.proof_badges.is_empty() {
            return;
        }
        let rev = session.runtime().revision();
        if rev == self.proof_checked_runtime_rev {
            return;
        }
        self.proof_checked_runtime_rev = rev;
        let Some(graph) = session.graph() else {
            self.clear_proof_badges();
            return;
        };
        let mut stale = Vec::new();
        for (node_id, (proved_gen, _)) in &self.proof_badges {
            let current_gen = graph
                .nodes
                .iter()
                .find(|n| n.id.0.as_str() == node_id.as_str())
                .and_then(|n| session.runtime().kernel(&n.kernel))
                .map(|kv| kv.generation().0);
            if current_gen != Some(*proved_gen) {
                stale.push(node_id.clone());
            }
        }
        if !stale.is_empty() {
            for id in stale {
                self.proof_badges.remove(&id);
            }
            self.proof_rev = self.proof_rev.wrapping_add(1);
        }
    }

    /// Clears all cached proof badges on the canvas.
    pub fn clear_proof_badges(&mut self) {
        if !self.proof_badges.is_empty() {
            self.proof_badges.clear();
            self.proof_checked_runtime_rev = u64::MAX;
            self.proof_rev = self.proof_rev.wrapping_add(1);
        }
    }

    /// Resets transient selection and camera state after a scene switch.
    pub fn on_scene_switch(&mut self) {
        self.viewport = (0, 0, 0, 0);
        self.selected = None;
        self.selected_set.clear();
        self.hovered = None;
        self.collapsed_groups.clear();
        self.collapsed_rev = self.collapsed_rev.wrapping_add(1);
        self.auto_folded_sig = None;
        self.node_offsets.clear();
        self.drag_rev = self.drag_rev.wrapping_add(1);
        self.layout_sig = 0;
        self.cached_graph = None;
        self.needs_fit = true;
        self.ai_kernel_flash.clear();
        self.proof_badges.clear();
        self.proof_rev = self.proof_rev.wrapping_add(1);
        self.search_query.clear();
        self.last_click = None;
        self.draft_nodes.clear();
        self.draft_rev = self.draft_rev.wrapping_add(1);
        self.pending_drop_pos.clear();
        self.undo_stack.clear();
        self.redo_stack.clear();
        #[cfg(feature = "documents")]
        {
            self.last_known_scene = None;
            self.last_observed_rev = u64::MAX;
        }
        self.wire_drag = None;
        self.hovered_port = None;
        self.hovered_edge = None;
        self.picker = None;
        self.catalog_index.invalidate();
        self.context_menu = None;
        self.box_select = None;
        self.wire_cut = None;
        self.splice_target = None;
        self.node_dragging = false;
        self.drag_raw_anchor.clear();
        self.drag_raw_accum = (0.0, 0.0);
        self.align_guide_x = None;
        self.align_guide_y = None;
        self.hud_fit_rect = (0, 0, 0, 0);
        self.cam_glide = None;
        self.node_clipboard.clear();
        self.invalidate_caches();
    }

    /// Clears any pending single-click timestamp (e.g. when clicking empty canvas).
    pub fn clear_click_history(&mut self) {
        self.last_click = None;
    }

    /// Records a node click and returns `true` when it qualifies as a double-click.
    pub fn record_click(&mut self, id: &str) -> bool {
        let Some(now) = clock_now() else {
            self.last_click = None;
            return false;
        };
        let is_double = self
            .last_click
            .as_ref()
            .is_some_and(|(prev, at)| prev == id && now.since(*at) <= Duration::from_millis(380));
        if is_double {
            self.last_click = None;
        } else {
            self.last_click = Some((id.to_owned(), now));
        }
        is_double
    }

    /// Pans the camera by `(dx_px, dy_px)` in physical pixels.
    pub fn pan_by(&mut self, dx_px: f64, dy_px: f64, scale: u32) {
        let denom = (self.zoom * scale.max(1) as f32).max(MIN_EFF_SCALE) as f64;
        self.cam_x -= (dx_px / denom) as f32;
        self.cam_y -= (dy_px / denom) as f32;
        self.cam_glide = None;
        self.needs_fit = false;
    }

    /// Zooms the camera smoothly around a panel-local cursor coordinate `(lx, ly)`
    /// by discrete mouse-wheel ticks.
    pub fn zoom_at(&mut self, lx: f64, ly: f64, delta_steps: f32, scale: u32) {
        let factor = if delta_steps > 0.0 {
            1.14_f32
        } else {
            1.0 / 1.14
        };
        self.zoom_by_factor(lx, ly, factor, scale);
    }

    /// Zooms the camera continuously around panel-local `(lx, ly)` by a
    /// multiplicative `factor` (e.g. two-finger pinch ratio or trackpad zoom).
    pub fn zoom_by_factor(&mut self, lx: f64, ly: f64, factor: f32, scale: u32) {
        let (vx, vy, vw, vh) = self.viewport;
        if vw == 0 || vh == 0 || !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let s = scale.max(1) as f32;
        let cx = vx as f32 + vw as f32 * 0.5;
        let cy = vy as f32 + vh as f32 * 0.5;
        let old_scale = (self.zoom * s).max(MIN_EFF_SCALE);
        let wx = self.cam_x + (lx as f32 - cx) / old_scale;
        let wy = self.cam_y + (ly as f32 - cy) / old_scale;

        let clamped_factor = factor.clamp(0.5, 2.0);
        self.zoom = (self.zoom * clamped_factor).clamp(MIN_GRAPH_ZOOM, MAX_GRAPH_ZOOM);
        let new_scale = (self.zoom * s).max(MIN_EFF_SCALE);
        self.cam_x = wx - (lx as f32 - cx) / new_scale;
        self.cam_y = wy - (ly as f32 - cy) / new_scale;
        self.cam_glide = None;
        self.needs_fit = false;
    }

    /// Moves a single node's per-mode drag offset (or draft world position) by
    /// `(dx_px, dy_px)` physical pixels.
    pub fn drag_node_by(&mut self, id: &str, dx_px: f64, dy_px: f64, scale: u32) {
        let denom = (self.zoom * scale.max(1) as f32).max(MIN_EFF_SCALE) as f64;
        let dwx = (dx_px / denom) as f32;
        let dwy = (dy_px / denom) as f32;
        if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == id) {
            draft.world_x += dwx;
            draft.world_y += dwy;
            if let Some(it) = self.items.iter_mut().find(|n| n.id == id) {
                it.base_x = draft.world_x;
                it.base_y = draft.world_y;
                it.x = draft.world_x;
                it.y = draft.world_y;
            }
            self.drag_rev = self.drag_rev.wrapping_add(1);
            self.needs_fit = false;
            return;
        }
        let entry = self
            .node_offsets
            .entry((self.mode, id.to_owned()))
            .or_insert((0.0, 0.0));
        entry.0 += dwx;
        entry.1 += dwy;
        if let Some(it) = self.items.iter_mut().find(|n| n.id == id) {
            it.x = it.base_x + entry.0;
            it.y = it.base_y + entry.1;
        }
        self.drag_rev = self.drag_rev.wrapping_add(1);
        self.needs_fit = false;
    }

    /// Moves `primary_id` (and every other node currently in `selected_set` when
    /// `primary_id` is part of a multi-selection) by `(dx_px, dy_px)` physical pixels.
    pub fn drag_nodes_by(&mut self, primary_id: &str, dx_px: f64, dy_px: f64, scale: u32) {
        self.drag_nodes_by_snapped(primary_id, dx_px, dy_px, scale, false);
    }

    /// Moves `primary_id` (and multi-selection) with an unsnapped drag accumulator
    /// so `Alt` 16-unit grid snap and Flow/Seed magnetic alignment guides never
    /// stick or lose small per-frame mouse deltas.
    pub fn drag_nodes_by_snapped(
        &mut self,
        primary_id: &str,
        dx_px: f64,
        dy_px: f64,
        scale: u32,
        snap_grid: bool,
    ) {
        let needs_anchor = !self.node_dragging
            || self.drag_raw_anchor.is_empty()
            || !self
                .drag_raw_anchor
                .iter()
                .any(|(id, _, _)| id == primary_id);
        if needs_anchor {
            self.drag_raw_anchor.clear();
            self.drag_raw_accum = (0.0, 0.0);
            if self.selected_set.len() > 1 && self.selected_set.contains(primary_id) {
                for it in &self.items {
                    if self.selected_set.contains(&it.id) {
                        self.drag_raw_anchor.push((it.id.clone(), it.x, it.y));
                    }
                }
            } else if let Some(it) = self.items.iter().find(|it| it.id == primary_id) {
                self.drag_raw_anchor.push((it.id.clone(), it.x, it.y));
            }
        }
        self.node_dragging = true;
        self.cam_glide = None;

        let Some(&(_, anchor_x, anchor_y)) = self
            .drag_raw_anchor
            .iter()
            .find(|(id, _, _)| id == primary_id)
        else {
            return;
        };
        let Some(p_idx) = self.items.iter().position(|it| it.id == primary_id) else {
            return;
        };
        let pw = self.items[p_idx].w;
        let ph = self.items[p_idx].h;

        let denom = (self.zoom * scale.max(1) as f32).max(MIN_EFF_SCALE) as f64;
        self.drag_raw_accum.0 += (dx_px / denom) as f32;
        self.drag_raw_accum.1 += (dy_px / denom) as f32;

        let raw_x = anchor_x + self.drag_raw_accum.0;
        let raw_y = anchor_y + self.drag_raw_accum.1;
        self.align_guide_x = None;
        self.align_guide_y = None;

        let (mut target_x, mut target_y) = if snap_grid {
            ((raw_x / 16.0).round() * 16.0, (raw_y / 16.0).round() * 16.0)
        } else {
            (raw_x, raw_y)
        };

        let single_card_mode = matches!(self.mode, GraphLayoutMode::Flow | GraphLayoutMode::Seed)
            && self.drag_raw_anchor.len() == 1;
        if single_card_mode {
            let pcx = target_x + pw * 0.5;
            let pcy = target_y + ph * 0.5;
            let snap_tol = if snap_grid { 0.75 } else { 5.0 };
            let mut best_x: Option<(f32, f32)> = None;
            let mut best_y: Option<(f32, f32)> = None;
            for (idx, other) in self.items.iter().enumerate() {
                if idx == p_idx {
                    continue;
                }
                let ocx = other.x + other.w * 0.5;
                let ocy = other.y + other.h * 0.5;
                let dx = (pcx - ocx).abs();
                let dy = (pcy - ocy).abs();
                if dx <= snap_tol && best_x.is_none_or(|(bd, _)| dx < bd) {
                    best_x = Some((dx, ocx));
                }
                if dy <= snap_tol && best_y.is_none_or(|(bd, _)| dy < bd) {
                    best_y = Some((dy, ocy));
                }
            }
            if let Some((_, ocx)) = best_x {
                if !snap_grid {
                    target_x = ocx - pw * 0.5;
                }
                self.align_guide_x = Some(ocx);
            }
            if let Some((_, ocy)) = best_y {
                if !snap_grid {
                    target_y = ocy - ph * 0.5;
                }
                self.align_guide_y = Some(ocy);
            }
        }

        let applied_dx = target_x - anchor_x;
        let applied_dy = target_y - anchor_y;
        let anchors: Vec<(String, f32, f32)> = self.drag_raw_anchor.clone();
        for (id, sx, sy) in anchors {
            let nx = sx + applied_dx;
            let ny = sy + applied_dy;
            if let Some(it) = self.items.iter_mut().find(|n| n.id == id) {
                it.x = nx;
                it.y = ny;
                if it.kind == GraphNodeKind::Draft {
                    it.base_x = nx;
                    it.base_y = ny;
                    if let Some(d) = self.draft_nodes.iter_mut().find(|d| d.id == id) {
                        d.world_x = nx;
                        d.world_y = ny;
                    }
                } else {
                    self.node_offsets
                        .insert((self.mode, id), (nx - it.base_x, ny - it.base_y));
                }
            }
        }
        self.drag_rev = self.drag_rev.wrapping_add(1);
        self.needs_fit = false;
    }

    /// Active marquee box selection rectangle, if currently dragging.
    pub fn box_select(&self) -> Option<BoxSelect> {
        self.box_select
    }

    /// Begins a marquee box selection at panel-local `(lx, ly)`.
    pub fn begin_box_select(&mut self, lx: f64, ly: f64, additive: bool) {
        let (vx, vy, _, _) = self.viewport;
        let cx = (lx as f32) - vx as f32;
        let cy = (ly as f32) - vy as f32;
        self.box_select = Some(BoxSelect {
            start_cx: cx,
            start_cy: cy,
            cur_cx: cx,
            cur_cy: cy,
            additive,
        });
    }

    /// Updates the active marquee box selection corner in panel-local coordinates.
    pub fn update_box_select(&mut self, lx: f64, ly: f64) {
        let (vx, vy, _, _) = self.viewport;
        if let Some(bs) = &mut self.box_select {
            bs.cur_cx = (lx as f32) - vx as f32;
            bs.cur_cy = (ly as f32) - vy as f32;
        }
    }

    /// Finishes the marquee box selection, updating `selected_set` with every
    /// visible node intersecting the rectangle. Returns the number of selected nodes.
    pub fn finish_box_select(&mut self) -> usize {
        let Some(bs) = self.box_select.take() else {
            return self.selected_set.len();
        };
        let x0 = bs.start_cx.min(bs.cur_cx);
        let y0 = bs.start_cy.min(bs.cur_cy);
        let x1 = bs.start_cx.max(bs.cur_cx);
        let y1 = bs.start_cy.max(bs.cur_cy);
        if !bs.additive {
            self.selected_set.clear();
            self.selected = None;
        }
        for hit in &self.static_cache.local_hits {
            let (rx, ry, rw, rh) = hit.rect;
            let hx0 = rx as f32;
            let hy0 = ry as f32;
            let hx1 = (rx + rw) as f32;
            let hy1 = (ry + rh) as f32;
            if hx0 <= x1 && hx1 >= x0 && hy0 <= y1 && hy1 >= y0 {
                self.selected_set.insert(hit.id.clone());
                self.selected = Some(hit.id.clone());
            }
        }
        self.selected_set.len()
    }

    /// Cancels an active marquee box selection without modifying selection.
    pub fn cancel_box_select(&mut self) -> bool {
        self.box_select.take().is_some()
    }

    /// Active `Ctrl+Right-Drag` wire-cut gesture, if tracing across wires.
    pub fn wire_cut(&self) -> Option<&WireCut> {
        self.wire_cut.as_ref()
    }

    /// Begins a knife wire-cut gesture at panel-local `(lx, ly)`.
    pub fn begin_wire_cut(&mut self, lx: f64, ly: f64) {
        let (vx, vy, _, _) = self.viewport;
        let pt = ((lx as f32) - vx as f32, (ly as f32) - vy as f32);
        self.context_menu = None;
        self.picker = None;
        self.wire_cut = Some(WireCut { points: vec![pt] });
    }

    /// Appends a point to the active knife wire-cut stroke.
    pub fn update_wire_cut(&mut self, lx: f64, ly: f64) {
        let (vx, vy, _, _) = self.viewport;
        let pt = ((lx as f32) - vx as f32, (ly as f32) - vy as f32);
        if let Some(wc) = &mut self.wire_cut
            && wc
                .points
                .last()
                .is_none_or(|p| (pt.0 - p.0).hypot(pt.1 - p.1) >= 3.0)
        {
            wc.points.push(pt);
        }
    }

    /// Cancels an active knife wire-cut gesture.
    pub fn cancel_wire_cut(&mut self) -> bool {
        self.wire_cut.take().is_some()
    }

    /// Returns all rendered wires currently crossed by the active knife stroke.
    pub fn wire_cut_intersections(&self) -> Vec<GraphEdgeHit> {
        let Some(wc) = &self.wire_cut else {
            return Vec::new();
        };
        if wc.points.len() < 2 {
            return Vec::new();
        }
        let mut cmin_x = f32::INFINITY;
        let mut cmin_y = f32::INFINITY;
        let mut cmax_x = f32::NEG_INFINITY;
        let mut cmax_y = f32::NEG_INFINITY;
        for &(px, py) in &wc.points {
            cmin_x = cmin_x.min(px);
            cmin_y = cmin_y.min(py);
            cmax_x = cmax_x.max(px);
            cmax_y = cmax_y.max(py);
        }
        let mut hit = Vec::new();
        for edge in &self.static_cache.local_edge_hits {
            if edge.aabb[2] < cmin_x
                || edge.aabb[0] > cmax_x
                || edge.aabb[3] < cmin_y
                || edge.aabb[1] > cmax_y
            {
                continue;
            }
            if polyline_intersects_polyline(&wc.points, &edge.pts) {
                hit.push(edge.clone());
            }
        }
        hit
    }

    /// Currently highlighted wire under a dragged node for drop-on-wire auto-splice.
    pub fn splice_target(&self) -> Option<&GraphEdgeHit> {
        self.splice_target.as_ref()
    }

    /// Clears and returns any active drop-on-wire splice target.
    pub fn take_splice_target(&mut self) -> Option<GraphEdgeHit> {
        self.splice_target.take()
    }

    /// Updates the drop-on-wire splice highlight while dragging a single node `node_id`.
    pub fn update_splice_target(&mut self, node_id: &str) {
        self.splice_target = self.find_splice_candidate(node_id);
    }

    /// Converts panel-local physical coordinates `(lx, ly)` to canvas-local coordinates.
    pub fn panel_to_canvas(&self, lx: u32, ly: u32) -> Option<(u32, u32)> {
        let (vx, vy, vw, vh) = self.viewport;
        if lx < vx || ly < vy || lx >= vx.saturating_add(vw) || ly >= vy.saturating_add(vh) {
            return None;
        }
        Some((lx - vx, ly - vy))
    }

    /// Converts panel-local physical coordinates `(lx, ly)` into graph world coordinates.
    pub fn screen_to_world(&self, lx: f64, ly: f64, scale: u32) -> (f32, f32) {
        let (vx, vy, vw, vh) = self.viewport;
        if vw == 0 || vh == 0 {
            return (self.cam_x, self.cam_y);
        }
        let cx = vx as f32 + vw as f32 * 0.5;
        let cy = vy as f32 + vh as f32 * 0.5;
        let eff = (self.zoom * scale.max(1) as f32).max(MIN_EFF_SCALE);
        (
            self.cam_x + (lx as f32 - cx) / eff,
            self.cam_y + (ly as f32 - cy) / eff,
        )
    }

    /// Hit-tests a panel-local point `(lx, ly)` directly against cached
    /// canvas-local node hit boxes with zero per-frame allocations. In touch
    /// mode, falls back to a finger-padded radius around compact stars/cards.
    pub fn hit_test_node(&self, lx: u32, ly: u32) -> Option<&GraphHit> {
        let (cx, cy) = self.panel_to_canvas(lx, ly)?;
        if let Some(exact) = self.static_cache.local_hits.iter().rev().find(|h| {
            let (rx, ry, rw, rh) = h.rect;
            cx >= rx && cy >= ry && cx < rx.saturating_add(rw) && cy < ry.saturating_add(rh)
        }) {
            return Some(exact);
        }
        if !self.touch_mode {
            return None;
        }
        let pad = 7u32.saturating_mul(self.static_cache.scale.max(1));
        let fx = cx as f32;
        let fy = cy as f32;
        let mut best: Option<(f32, &GraphHit)> = None;
        for h in self.static_cache.local_hits.iter().rev() {
            let (rx, ry, rw, rh) = h.rect;
            let x0 = rx.saturating_sub(pad);
            let y0 = ry.saturating_sub(pad);
            let x1 = rx.saturating_add(rw).saturating_add(pad);
            let y1 = ry.saturating_add(rh).saturating_add(pad);
            if cx >= x0 && cy >= y0 && cx < x1 && cy < y1 {
                let mid_x = rx as f32 + rw as f32 * 0.5;
                let mid_y = ry as f32 + rh as f32 * 0.5;
                let d2 = (fx - mid_x).powi(2) + (fy - mid_y).powi(2);
                if best.is_none_or(|(bd, _)| d2 < bd) {
                    best = Some((d2, h));
                }
            }
        }
        best.map(|(_, h)| h)
    }

    /// Hit-tests a panel-local point `(lx, ly)` against rendered port sockets
    /// (`Flow` / `Seed` cards and `Nebula` / `Ring` orbital satellites) using
    /// an adaptive mouse or finger-touch radius for smooth wiring.
    pub fn hit_test_port(&self, lx: u32, ly: u32, scale: u32) -> Option<&GraphPortHit> {
        let (cx, cy) = self.panel_to_canvas(lx, ly)?;
        let fx = cx as f32;
        let fy = cy as f32;
        let base_r = if self.touch_mode { 18.0 } else { 9.5 };
        let max_r = (base_r * scale.max(1) as f32).max(base_r);
        let max_d2 = max_r * max_r;
        let mut best: Option<(f32, &GraphPortHit)> = None;
        for p in &self.static_cache.local_port_hits {
            let dx = fx - p.cx;
            let dy = fy - p.cy;
            let d2 = dx * dx + dy * dy;
            if d2 <= max_d2 && best.is_none_or(|(bd, _)| d2 < bd) {
                best = Some((d2, p));
            }
        }
        best.map(|(_, hit)| hit)
    }

    /// Hit-tests a panel-local point `(lx, ly)` against rendered port-to-port
    /// wire curves across all 4 layout modes using O(1) AABB rejection first.
    pub fn hit_test_edge(&self, lx: u32, ly: u32, scale: u32) -> Option<&GraphEdgeHit> {
        let (cx, cy) = self.panel_to_canvas(lx, ly)?;
        let fx = cx as f32;
        let fy = cy as f32;
        let base_r = if self.touch_mode { 14.0 } else { 6.5 };
        let max_r = (base_r * scale.max(1) as f32).max(base_r);
        let max_d2 = max_r * max_r;
        let mut best: Option<(f32, &GraphEdgeHit)> = None;
        for e in &self.static_cache.local_edge_hits {
            if fx < e.aabb[0] - max_r
                || fx > e.aabb[2] + max_r
                || fy < e.aabb[1] - max_r
                || fy > e.aabb[3] + max_r
            {
                continue;
            }
            for win in e.pts.windows(2) {
                let d2 = point_to_segment_dist2(fx, fy, win[0], win[1]);
                if d2 <= max_d2 && best.is_none_or(|(bd, _)| d2 < bd) {
                    best = Some((d2, e));
                }
            }
        }
        best.map(|(_, hit)| hit)
    }

    /// Currently hovered port socket, if any.
    pub fn hovered_port(&self) -> Option<&GraphPortHit> {
        self.hovered_port.as_ref()
    }

    /// Updates hovered port socket; returns `true` when hover changed.
    pub fn set_hovered_port(&mut self, next: Option<GraphPortHit>) -> bool {
        let same = match (&self.hovered_port, &next) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.node_id == b.node_id && a.port == b.port && a.direction == b.direction
            }
            _ => false,
        };
        if !same {
            self.hovered_port = next;
            true
        } else {
            false
        }
    }

    /// Currently hovered wire, if any.
    pub fn hovered_edge(&self) -> Option<&GraphEdgeHit> {
        self.hovered_edge.as_ref()
    }

    /// Updates hovered wire; returns `true` when hover changed.
    pub fn set_hovered_edge(&mut self, next: Option<GraphEdgeHit>) -> bool {
        let same = match (&self.hovered_edge, &next) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.from_node == b.from_node
                    && a.from_port == b.from_port
                    && a.to_node == b.to_node
                    && a.to_port == b.to_port
            }
            _ => false,
        };
        if !same {
            self.hovered_edge = next;
            true
        } else {
            false
        }
    }

    /// Active wire drag state, if the user is dragging a wire from a socket.
    pub fn wire_drag(&self) -> Option<&WireDrag> {
        self.wire_drag.as_ref()
    }

    /// Starts dragging a new wire from port socket `port`.
    pub fn begin_wire_drag(&mut self, port: GraphPortHit) {
        self.context_menu = None;
        self.picker = None;
        self.wire_drag = Some(WireDrag {
            anchor_node: port.node_id,
            anchor_port: port.port,
            anchor_ty: port.ty,
            anchor_norm_ty: port.norm_ty,
            anchor_dir: port.direction,
            anchor_is_draft: port.is_draft,
            start_cx: port.cx,
            start_cy: port.cy,
            cursor_cx: port.cx,
            cursor_cy: port.cy,
            snap_target: None,
        });
    }

    /// Updates active wire drag cursor in panel-local coordinates and snaps
    /// magnetically to any compatible opposite-direction socket within reach.
    pub fn update_wire_drag(&mut self, lx: f64, ly: f64, scale: u32) {
        let (vx, vy, _, _) = self.viewport;
        let cx = (lx as f32) - vx as f32;
        let cy = (ly as f32) - vy as f32;
        let snap_mult = if self.touch_mode {
            24.0
        } else if matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring) {
            18.0
        } else {
            16.0
        };
        let snap_r = (snap_mult * scale.max(1) as f32).max(snap_mult);
        let snap_d2 = snap_r * snap_r;

        let Some(ref drag) = self.wire_drag else {
            return;
        };
        let wanted_dir = match drag.anchor_dir {
            PortDirection::Output => PortDirection::Input,
            PortDirection::Input => PortDirection::Output,
        };
        let mut best: Option<(f32, GraphPortHit)> = None;
        for p in &self.static_cache.local_port_hits {
            if p.direction != wanted_dir {
                continue;
            }
            if p.node_id == drag.anchor_node {
                // Allow self-loop magnetic snap on both committed live nodes and
                // draft nodes to form `<~` temporal state feedback loops
                // (e.g. `paint.strokes -> paint.prev`).
                let can_self_loop = (drag.anchor_is_draft && p.is_draft)
                    || (!drag.anchor_is_draft
                        && !p.is_draft
                        && (p.direction != PortDirection::Input || p.bound));
                if !can_self_loop {
                    continue;
                }
            }
            if !field_types_compatible(&drag.anchor_norm_ty, &p.norm_ty) {
                continue;
            }
            let dx = cx - p.cx;
            let dy = cy - p.cy;
            let d2 = dx * dx + dy * dy;
            if d2 <= snap_d2 && best.as_ref().is_none_or(|(bd, _)| d2 < *bd) {
                best = Some((d2, p.clone()));
            }
        }
        if let Some(ref mut drag) = self.wire_drag {
            drag.cursor_cx = cx;
            drag.cursor_cy = cy;
            drag.snap_target = best.map(|(_, p)| p);
        }
    }

    /// Completes and takes the active wire drag session.
    pub fn take_wire_drag(&mut self) -> Option<WireDrag> {
        self.wire_drag.take()
    }

    /// Cancels an active wire drag session, returning `true` if one was active.
    pub fn cancel_wire_drag(&mut self) -> bool {
        self.wire_drag.take().is_some()
    }

    /// Active searchable Node Picker overlay, if open.
    pub fn picker(&self) -> Option<&NodePicker> {
        self.picker.as_ref()
    }

    /// Mutable access to the active Node Picker overlay.
    pub fn picker_mut(&mut self) -> Option<&mut NodePicker> {
        self.picker.as_mut()
    }

    /// Opens the searchable Node Picker at canvas-local `(cx, cy)` and world
    /// placement `(wx, wy)`, optionally carrying a dragged wire context.
    /// Uses the cached + background-prewarmed Catalog index so opening never stalls
    /// and preserves the user's active visual mode (`Nebula`, `Ring`, `Flow`, or `Seed`).
    pub fn open_picker(
        &mut self,
        session: &entelechy_session::Session,
        cx: u32,
        cy: u32,
        world_pos: (f32, f32),
        wire_ctx: Option<WireSpawnContext>,
    ) {
        self.context_menu = None;
        self.wire_drag = None;
        self.box_select = None;
        self.wire_cut = None;
        let (entries, loading) = self.catalog_index.snapshot_entries(session);
        self.picker = Some(NodePicker::from_entries(
            entries, loading, cx, cy, world_pos, wire_ctx,
        ));
    }

    /// Opens the searchable Node Picker centered inside the canvas viewport.
    pub fn open_picker_centered(&mut self, session: &entelechy_session::Session) {
        let (_, _, vw, vh) = self.viewport;
        let cx = vw / 2;
        let cy = vh / 3;
        let world_pos = (self.cam_x - 60.0, self.cam_y - 18.0);
        self.open_picker(session, cx, cy, world_pos, None);
    }

    /// Closes the Node Picker overlay, returning `true` if it was open.
    pub fn close_picker(&mut self) -> bool {
        self.picker.take().is_some()
    }

    /// Active right-click Context Menu overlay, if open.
    pub fn context_menu(&self) -> Option<&GraphContextMenu> {
        self.context_menu.as_ref()
    }

    /// Mutable access to the active right-click Context Menu overlay.
    pub fn context_menu_mut(&mut self) -> Option<&mut GraphContextMenu> {
        self.context_menu.as_mut()
    }

    /// Opens a lightweight right-click Context Menu over the canvas.
    pub fn open_context_menu(&mut self, menu: GraphContextMenu) {
        self.picker = None;
        self.wire_drag = None;
        self.context_menu = Some(menu);
    }

    /// Closes the active right-click Context Menu, returning `true` if open.
    pub fn close_context_menu(&mut self) -> bool {
        self.context_menu.take().is_some()
    }

    /// Returns cached canvas-local port socket hit anchors from the last render.
    pub fn local_port_hits(&self) -> &[GraphPortHit] {
        &self.static_cache.local_port_hits
    }

    /// Returns cached canvas-local edge hit polylines from the last render.
    pub fn local_edge_hits(&self) -> &[GraphEdgeHit] {
        &self.static_cache.local_edge_hits
    }

    /// Sets the active case-insensitive node search filter on the canvas.
    pub fn set_search_query(&mut self, query: &str) -> bool {
        let next = query.trim().to_lowercase();
        if self.search_query == next {
            return false;
        }
        self.search_query = next;
        self.static_cache.key = None;
        true
    }

    /// Returns true if visible item `it` matches lowercase `query`.
    pub(super) fn item_matches_query(it: &GraphItem, query_lower: &str) -> bool {
        if query_lower.is_empty() {
            return false;
        }
        it.id.to_lowercase().contains(query_lower)
            || it.label.to_lowercase().contains(query_lower)
            || it.sub.to_lowercase().contains(query_lower)
            || it.kernel.to_lowercase().contains(query_lower)
    }

    /// Returns ordered IDs of graph nodes (including children inside folded
    /// subgraphs), inputs, and outputs matching `query`.
    pub fn search_matches(
        &mut self,
        session: &entelechy_session::Session,
        query: &str,
    ) -> Vec<String> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return Vec::new();
        }
        self.sync_layout(session);
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        if let Some(graph) = session.graph() {
            for node in &graph.nodes {
                let id = node.id.to_string();
                let kernel = node.kernel.to_string();
                if (id.to_lowercase().contains(&q) || kernel.to_lowercase().contains(&q))
                    && seen.insert(id.clone())
                {
                    out.push(id);
                }
            }
        }
        for it in &self.items {
            if Self::item_matches_query(it, &q) && seen.insert(it.id.clone()) {
                out.push(it.id.clone());
            }
        }
        out
    }

    /// Selects `id` (auto-expanding its folded subgraph if needed) and smoothly
    /// centers the graph camera on it at a legible zoom level.
    pub fn focus_node(&mut self, session: &entelechy_session::Session, id: &str) -> bool {
        self.sync_layout(session);
        if !self.items.iter().any(|it| it.id == id)
            && let Some(pfx) = subgraph_prefix(id)
            && self.collapsed_groups.contains(pfx)
        {
            self.expand_group(pfx);
            self.sync_layout(session);
        }
        let Some(it) = self.items.iter().find(|it| it.id == id) else {
            return false;
        };
        let cx = it.x + it.w * 0.5;
        let cy = it.y + it.h * 0.5;
        self.selected = Some(id.to_owned());
        self.cam_x = cx;
        self.cam_y = cy;
        if self.zoom < 0.72 {
            self.zoom = 0.72;
        }
        self.needs_fit = false;
        self.static_cache.key = None;
        true
    }

    /// Returns the most recently laid-out items (useful for tests & inspection).
    pub fn items(&self) -> &[GraphItem] {
        &self.items
    }

    /// Returns the most recently built edges.
    pub fn edges(&self) -> &[GraphEdge] {
        &self.edges
    }

    /// Returns cached canvas-local node hit boxes from the last render.
    pub fn local_hits(&self) -> &[GraphHit] {
        &self.static_cache.local_hits
    }

    #[cfg(test)]
    pub(crate) fn backdrop_rebuilds(&self) -> u64 {
        self.static_cache.backdrop_rebuilds
    }

    pub(super) fn invalidate_caches(&mut self) {
        self.static_cache.backdrop_key = None;
        self.static_cache.key = None;
    }
}

fn point_to_segment_dist2(px: f32, py: f32, a: (f32, f32), b: (f32, f32)) -> f32 {
    let vx = b.0 - a.0;
    let vy = b.1 - a.1;
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-6 {
        let dx = px - a.0;
        let dy = py - a.1;
        return dx * dx + dy * dy;
    }
    let t = (((px - a.0) * vx + (py - a.1) * vy) / len2).clamp(0.0, 1.0);
    let qx = a.0 + t * vx;
    let qy = a.1 + t * vy;
    let dx = px - qx;
    let dy = py - qy;
    dx * dx + dy * dy
}

fn segments_intersect(a: (f32, f32), b: (f32, f32), c: (f32, f32), d: (f32, f32)) -> bool {
    let min_ax = a.0.min(b.0);
    let max_ax = a.0.max(b.0);
    let min_ay = a.1.min(b.1);
    let max_ay = a.1.max(b.1);
    let min_cx = c.0.min(d.0);
    let max_cx = c.0.max(d.0);
    let min_cy = c.1.min(d.1);
    let max_cy = c.1.max(d.1);
    if max_ax < min_cx || max_cx < min_ax || max_ay < min_cy || max_cy < min_ay {
        return false;
    }
    let cross = |o: (f32, f32), p: (f32, f32), q: (f32, f32)| -> f32 {
        (p.0 - o.0) * (q.1 - o.1) - (p.1 - o.1) * (q.0 - o.0)
    };
    let d1 = cross(a, b, c);
    let d2 = cross(a, b, d);
    let d3 = cross(c, d, a);
    let d4 = cross(c, d, b);
    let sep_ab = (d1 > 0.0 && d2 > 0.0) || (d1 < 0.0 && d2 < 0.0);
    let sep_cd = (d3 > 0.0 && d4 > 0.0) || (d3 < 0.0 && d4 < 0.0);
    !sep_ab && !sep_cd
}

fn polyline_intersects_polyline(a: &[(f32, f32)], b: &[(f32, f32)]) -> bool {
    for wa in a.windows(2) {
        for wb in b.windows(2) {
            if segments_intersect(wa[0], wa[1], wb[0], wb[1]) {
                return true;
            }
        }
    }
    false
}
