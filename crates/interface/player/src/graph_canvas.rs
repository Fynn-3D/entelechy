//! Native 4-mode visual Node Graph canvas (`nebula`, `ring`, `flow`, `seed`) and
//! Houdini-style node-to-parameter inspector queries for the Player Studio
//! Inspector.
//!
//! Layout algorithms (sunflower golden-angle spiral + spatial-grid cluster
//! force solver + differential spiral arm twist for `nebula`; concentric
//! topological rings for `ring`; barycenter-sorted left-to-right DAG flow for
//! `flow`; bottom-to-top Living Seed vertical network for `seed`) mirror
//! Entelechy's self-hosted `graphview` organ and Web Studio constellation view
//! while rendering directly into the Player's `hud::Panel` with zero external
//! UI dependencies.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use entelechy_graph::{Binding, DomainExpr, DomainSpec, Graph, Node, ParamValue, Source};
use entelechy_session::Session;
use entelechy_session::play::{PreviewKind, hud};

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
    /// Bound inputs `(port_name, source_label, is_state_previous)`.
    pub inputs: Vec<(String, String, bool)>,
    /// Output port labels from the kernel manifest.
    pub outputs: Vec<String>,
    /// Child node IDs when inspecting a folded subgraph.
    pub child_nodes: Vec<String>,
    /// Whether this node participates in a `<~` committed state loop.
    pub is_state_holder: bool,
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
    /// Deterministic `[0, 1)` phase for organic breathing animation.
    phase: f32,
}

/// One directed connection between visible graph items.
#[derive(Clone, Debug)]
pub struct GraphEdge {
    /// Producing visible item ID.
    pub from: String,
    /// Consuming visible item ID.
    pub to: String,
    /// True when the wire carries `<~` committed previous-frame state.
    pub state: bool,
    /// Number of merged port wires between the same pair.
    pub count: usize,
    /// Pre-resolved index into `GraphCanvas::items` for `from`.
    from_idx: usize,
    /// Pre-resolved index into `GraphCanvas::items` for `to`.
    to_idx: usize,
    /// Deterministic `[0, 1)` phase for living dataflow pulses.
    phase: f32,
}

/// Panel-local hit rectangle for one rendered node card.
#[derive(Clone, Debug)]
pub struct GraphHit {
    /// Visible item ID.
    pub id: String,
    /// Semantic item category.
    pub kind: GraphNodeKind,
    /// Panel-local `(x, y, w, h)` bounds clipped to the canvas viewport.
    pub rect: (u32, u32, u32, u32),
}

const CARD_H: f32 = 34.0;
const AI_NODE_FLASH: Duration = Duration::from_millis(2400);

// Palette matching Entelechy Obsidian / Solar-Gold / Web Studio Nebula
const COSMOS_BG: u32 = 0xF503_040A;
const FLOW_BG: u32 = 0xF507_080D;
const CARD_FILL: u32 = 0xEE0D_101B;
const CARD_FILL_HOVER: u32 = 0xF515_1A2B;
const CARD_FILL_SEL: u32 = 0xFA1E_1912;
const BORDER_SUBTLE: u32 = 0xCC28_2C3A;
const GOLD: u32 = 0xFFFF_B000;
const IVORY: u32 = 0xFFFF_F6E0;
const TEXT: u32 = 0xFFD8_DCE6;
const MUTED: u32 = 0xFF83_8A9C;
const CYAN: u32 = 0xFF38_BDF8;
const INDIGO: u32 = 0xFF8D_A2FF;
const VIOLET: u32 = 0xFFD9_77F8;
const EMERALD: u32 = 0xFF56_E39F;

#[derive(Clone, Debug, PartialEq, Eq)]
struct StaticLayerKey {
    vw: u32,
    vh: u32,
    scale: u32,
    mode: GraphLayoutMode,
    layout_sig: u64,
    drag_rev: u64,
    cam_x_bits: u32,
    cam_y_bits: u32,
    zoom_bits: u32,
    selected: Option<String>,
    hovered: Option<String>,
    preview_node: Option<String>,
    ai_active_sig: u64,
    timings_sig: u64,
}

#[derive(Clone, Copy, Debug)]
enum PulseCurve {
    Quad((f32, f32), (f32, f32), (f32, f32)),
    Cubic((f32, f32), (f32, f32), (f32, f32), (f32, f32)),
}

#[derive(Clone, Copy, Debug)]
struct CachedEdgePulse {
    curve: PulseCurve,
    rgb: (u8, u8, u8),
    bright: f32,
    speed: f32,
    phase: f32,
    dual: bool,
}

#[derive(Clone, Copy, Debug)]
struct CachedTwinkle {
    x: f32,
    y: f32,
    radius: f32,
    rgb: (u8, u8, u8),
    intensity: f32,
    phase: f32,
    speed: f32,
}

#[derive(Clone, Debug)]
struct CachedStarTooltip {
    cx: f32,
    cy: f32,
    base_r: f32,
    label: String,
    lbl_col: u32,
    border_col: u32,
}

#[derive(Debug, Default)]
struct StaticLayerCache {
    key: Option<StaticLayerKey>,
    panel: hud::Panel,
    /// Reusable coarse-grid RGB nebula glow accumulator (`div = 4` on HiDPI, `2` on 1x).
    nebula_acc: Vec<[u8; 3]>,
    /// Canvas-local hit boxes (shifted by `(vx, vy)` into panel coordinates).
    local_hits: Vec<GraphHit>,
    pulses: Vec<CachedEdgePulse>,
    twinkles: Vec<CachedTwinkle>,
    tooltips: Vec<CachedStarTooltip>,
    /// Canvas-local `(x, y, radius)` of the galaxy core nucleus for subtle breathing shimmer.
    core_glow: Option<(f32, f32, f32)>,
    scale: u32,
    text_scale: u32,
}

/// Stateful interactive 3-mode visual Node Graph canvas owned by [`crate::inspector::Inspector`].
#[derive(Debug)]
pub struct GraphCanvas {
    mode: GraphLayoutMode,
    selected: Option<String>,
    hovered: Option<String>,
    collapsed_groups: BTreeSet<String>,
    collapsed_rev: u64,
    auto_folded_sig: Option<u64>,
    node_offsets: BTreeMap<(GraphLayoutMode, String), (f32, f32)>,
    drag_rev: u64,
    cam_x: f32,
    cam_y: f32,
    zoom: f32,
    needs_fit: bool,
    layout_sig: u64,
    cached_graph: Option<Weak<Graph>>,
    cached_mode: GraphLayoutMode,
    cached_collapsed_rev: u64,
    items: Vec<GraphItem>,
    edges: Vec<GraphEdge>,
    foldable_groups: Vec<String>,
    /// Panel-local canvas viewport `(x, y, w, h)` from the most recent render.
    viewport: (u32, u32, u32, u32),
    /// Panel-local hit boxes for rendered nodes (front-to-back).
    hits: Vec<GraphHit>,
    /// Recent AI-published kernel IDs pulsing on the live graph.
    ai_kernel_flash: BTreeMap<String, Instant>,
    /// Last node click `(id, when)` for double-click preview flag.
    last_click: Option<(String, Instant)>,
    /// Baked static backdrop + Bezier wires + cards/stars layer for fast 24 Hz living animation.
    static_cache: StaticLayerCache,
}

impl Default for GraphCanvas {
    fn default() -> Self {
        Self {
            mode: GraphLayoutMode::Nebula,
            selected: None,
            hovered: None,
            collapsed_groups: BTreeSet::new(),
            collapsed_rev: 0,
            auto_folded_sig: None,
            node_offsets: BTreeMap::new(),
            drag_rev: 0,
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
            hits: Vec::new(),
            ai_kernel_flash: BTreeMap::new(),
            last_click: None,
            static_cache: StaticLayerCache::default(),
        }
    }
}

impl GraphCanvas {
    /// Active visual layout mode (`Nebula`, `Ring`, or `Flow`).
    pub fn mode(&self) -> GraphLayoutMode {
        self.mode
    }

    /// Switches the visual layout mode and schedules an auto-fit.
    pub fn set_mode(&mut self, mode: GraphLayoutMode) {
        if self.mode != mode {
            self.mode = mode;
            self.layout_sig = 0;
            self.cached_graph = None;
            self.needs_fit = true;
            self.static_cache.key = None;
        }
    }

    /// Currently selected visible node ID, or `None` when viewing scene-level params.
    pub fn selected(&self) -> Option<&str> {
        self.selected.as_deref()
    }

    /// Selects a specific visible node ID (or `None` to return to scene-level params).
    pub fn select(&mut self, id: Option<String>) {
        self.selected = id;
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
        self.needs_fit = true;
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
        self.needs_fit = true;
        self.static_cache.key = None;
    }

    /// Expands one folded subgraph prefix (`kept`, `raster`, ...).
    pub fn expand_group(&mut self, prefix: &str) {
        if self.collapsed_groups.remove(prefix) {
            if self.selected.as_deref() == Some(&format!("grp:{prefix}")) {
                self.selected = None;
            }
            self.collapsed_rev = self.collapsed_rev.wrapping_add(1);
            self.layout_sig = 0;
            self.needs_fit = true;
            self.static_cache.key = None;
        }
    }

    /// Collapses one foldable subgraph prefix (`kept`, `raster`, ...).
    pub fn collapse_group(&mut self, prefix: &str) {
        if self.collapsed_groups.insert(prefix.to_owned()) {
            self.selected = Some(format!("grp:{prefix}"));
            self.collapsed_rev = self.collapsed_rev.wrapping_add(1);
            self.layout_sig = 0;
            self.needs_fit = true;
            self.static_cache.key = None;
        }
    }

    /// Records a recently AI-published kernel ID so matching node stars pulse live.
    pub fn mark_kernel_touched(&mut self, kernel_id: impl Into<String>) {
        self.ai_kernel_flash
            .insert(kernel_id.into(), Instant::now());
    }

    /// Whether any AI node pulse highlight is currently animating.
    pub fn has_active_flash(&self) -> bool {
        !self.ai_kernel_flash.is_empty()
    }

    /// Prunes expired AI node pulse highlights; returns `true` if any expired.
    pub fn tick(&mut self) -> bool {
        if self.ai_kernel_flash.is_empty() {
            return false;
        }
        let now = Instant::now();
        let before = self.ai_kernel_flash.len();
        self.ai_kernel_flash
            .retain(|_, at| now.duration_since(*at) < AI_NODE_FLASH);
        self.ai_kernel_flash.len() != before
    }

    /// Resets transient selection and camera state after a scene switch.
    pub fn on_scene_switch(&mut self) {
        self.selected = None;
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
        self.last_click = None;
        self.static_cache.key = None;
    }

    /// Clears any pending single-click timestamp (e.g. when clicking empty canvas).
    pub fn clear_click_history(&mut self) {
        self.last_click = None;
    }

    /// Records a node click and returns `true` when it qualifies as a double-click.
    pub fn record_click(&mut self, id: &str) -> bool {
        let now = Instant::now();
        let is_double = self.last_click.as_ref().is_some_and(|(prev, at)| {
            prev == id && now.duration_since(*at) <= Duration::from_millis(380)
        });
        if is_double {
            self.last_click = None;
        } else {
            self.last_click = Some((id.to_owned(), now));
        }
        is_double
    }

    /// Pans the camera by `(dx_px, dy_px)` in physical pixels.
    pub fn pan_by(&mut self, dx_px: f64, dy_px: f64, scale: u32) {
        let denom = (self.zoom * scale.max(1) as f32).max(0.05) as f64;
        self.cam_x -= (dx_px / denom) as f32;
        self.cam_y -= (dy_px / denom) as f32;
        self.needs_fit = false;
    }

    /// Zooms the camera smoothly around a panel-local cursor coordinate `(lx, ly)`.
    pub fn zoom_at(&mut self, lx: f64, ly: f64, delta_steps: f32, scale: u32) {
        let (vx, vy, vw, vh) = self.viewport;
        if vw == 0 || vh == 0 {
            return;
        }
        let s = scale.max(1) as f32;
        let cx = vx as f32 + vw as f32 * 0.5;
        let cy = vy as f32 + vh as f32 * 0.5;
        let old_scale = (self.zoom * s).max(0.05);
        let wx = self.cam_x + (lx as f32 - cx) / old_scale;
        let wy = self.cam_y + (ly as f32 - cy) / old_scale;

        let factor = if delta_steps > 0.0 {
            1.14_f32
        } else {
            1.0 / 1.14
        };
        self.zoom = (self.zoom * factor).clamp(0.16, 2.4);
        let new_scale = (self.zoom * s).max(0.05);
        self.cam_x = wx - (lx as f32 - cx) / new_scale;
        self.cam_y = wy - (ly as f32 - cy) / new_scale;
        self.needs_fit = false;
    }

    /// Moves a single node's per-mode drag offset by `(dx_px, dy_px)` physical pixels.
    pub fn drag_node_by(&mut self, id: &str, dx_px: f64, dy_px: f64, scale: u32) {
        let denom = (self.zoom * scale.max(1) as f32).max(0.05) as f64;
        let dwx = (dx_px / denom) as f32;
        let dwy = (dy_px / denom) as f32;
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

    /// Hit-tests a panel-local point `(lx, ly)` against rendered node cards.
    pub fn hit_test_node(&self, lx: u32, ly: u32) -> Option<&GraphHit> {
        self.hits.iter().rev().find(|h| {
            let (rx, ry, rw, rh) = h.rect;
            lx >= rx && ly >= ry && lx < rx.saturating_add(rw) && ly < ry.saturating_add(rh)
        })
    }

    /// Returns the most recently laid-out items (useful for tests & inspection).
    pub fn items(&self) -> &[GraphItem] {
        &self.items
    }

    /// Returns the most recently built edges.
    pub fn edges(&self) -> &[GraphEdge] {
        &self.edges
    }

    /// Synchronizes graph topology & layout cache with `session`.
    pub fn sync_layout(&mut self, session: &Session) {
        let Some(shared_graph) = session.shared_graph() else {
            self.items.clear();
            self.edges.clear();
            self.foldable_groups.clear();
            self.selected = None;
            self.layout_sig = 0;
            self.cached_graph = None;
            self.static_cache.key = None;
            return;
        };

        // O(1) pointer fast-path when graph Arc, layout mode, and collapsed set are unchanged.
        if self.cached_mode == self.mode
            && self.cached_collapsed_rev == self.collapsed_rev
            && !self.items.is_empty()
            && self
                .cached_graph
                .as_ref()
                .and_then(Weak::upgrade)
                .is_some_and(|prev| Arc::ptr_eq(&prev, &shared_graph))
        {
            return;
        }

        let graph = shared_graph.as_ref();

        // Detect foldable dotted-prefix subgraphs (>=3 nodes sharing a prefix).
        let mut prefix_counts: BTreeMap<String, usize> = BTreeMap::new();
        for n in &graph.nodes {
            let id = n.id.to_string();
            if let Some(pfx) = subgraph_prefix(&id) {
                *prefix_counts.entry(pfx.to_owned()).or_insert(0) += 1;
            }
        }
        let foldable: Vec<String> = prefix_counts
            .iter()
            .filter(|(_, cnt)| **cnt >= 3)
            .map(|(pfx, _)| pfx.clone())
            .collect();
        self.foldable_groups = foldable;

        // Compute topology signature so we only re-run the force solver when structure changes.
        let mut base_sig = 0xcbf2_9ce4_8422_2325u64;
        for b in graph.name.bytes() {
            base_sig = fnv1a_step(base_sig, b);
        }
        base_sig = fnv1a_step(base_sig, graph.nodes.len() as u8);
        for n in &graph.nodes {
            for b in n.id.0.as_bytes() {
                base_sig = fnv1a_step(base_sig, *b);
            }
            for b in n.kernel.to_string().bytes() {
                base_sig = fnv1a_step(base_sig, b);
            }
            for (port, bind) in &n.inputs {
                for b in port.bytes() {
                    base_sig = fnv1a_step(base_sig, b);
                }
                base_sig = fnv1a_step(
                    base_sig,
                    match bind {
                        Binding::Now(_) => 1,
                        Binding::Previous { .. } => 2,
                    },
                );
            }
        }
        for (out_name, _) in &graph.outputs {
            for b in out_name.bytes() {
                base_sig = fnv1a_step(base_sig, b);
            }
        }

        // Auto-fold large scenes (>20 nodes) once per scene so the initial constellation stays clean.
        if self.auto_folded_sig != Some(base_sig) {
            self.auto_folded_sig = Some(base_sig);
            self.collapsed_groups.clear();
            if graph.nodes.len() > 20 {
                for g in &self.foldable_groups {
                    self.collapsed_groups.insert(g.clone());
                }
            }
            self.needs_fit = true;
        }

        let mut full_sig = fnv1a_step(base_sig, self.mode as u8);
        for g in &self.collapsed_groups {
            for b in g.bytes() {
                full_sig = fnv1a_step(full_sig, b);
            }
        }
        if full_sig == self.layout_sig && !self.items.is_empty() {
            // Keep drag offsets applied cleanly.
            for it in &mut self.items {
                if let Some(&(ox, oy)) = self.node_offsets.get(&(self.mode, it.id.clone())) {
                    it.x = it.base_x + ox;
                    it.y = it.base_y + oy;
                }
            }
            self.cached_graph = Some(Arc::downgrade(&shared_graph));
            self.cached_mode = self.mode;
            self.cached_collapsed_rev = self.collapsed_rev;
            return;
        }
        self.layout_sig = full_sig;
        self.static_cache.key = None;

        let map_vis = |raw: &str, collapsed: &BTreeSet<String>| -> String {
            if raw.starts_with("in:") || raw.starts_with("out:") {
                return raw.to_owned();
            }
            if let Some(pfx) = subgraph_prefix(raw)
                && collapsed.contains(pfx)
            {
                return format!("grp:{pfx}");
            }
            raw.to_owned()
        };

        let mut items_map: BTreeMap<String, GraphItem> = BTreeMap::new();
        for ext in &graph.externals {
            let id = format!("in:{ext}");
            let phase = str_phase(&id);
            items_map.insert(
                id.clone(),
                GraphItem {
                    id,
                    label: ext.clone(),
                    sub: "input".to_owned(),
                    kind: GraphNodeKind::Input,
                    kernel: String::new(),
                    group_prefix: None,
                    rank: 0,
                    has_memory: false,
                    is_image: false,
                    w: 112.0,
                    h: CARD_H,
                    base_x: 0.0,
                    base_y: 0.0,
                    x: 0.0,
                    y: 0.0,
                    phase,
                },
            );
        }

        for pfx in &self.collapsed_groups {
            if let Some(&cnt) = prefix_counts.get(pfx) {
                let id = format!("grp:{pfx}");
                let phase = str_phase(&id);
                items_map.insert(
                    id.clone(),
                    GraphItem {
                        id,
                        label: format!("[+] {pfx}"),
                        sub: format!("{cnt} nodes"),
                        kind: GraphNodeKind::Subgraph,
                        kernel: String::new(),
                        group_prefix: Some(pfx.clone()),
                        rank: 1,
                        has_memory: false,
                        is_image: false,
                        w: 120.0,
                        h: CARD_H,
                        base_x: 0.0,
                        base_y: 0.0,
                        x: 0.0,
                        y: 0.0,
                        phase,
                    },
                );
            }
        }

        for n in &graph.nodes {
            let raw_id = n.id.to_string();
            let vis = map_vis(&raw_id, &self.collapsed_groups);
            if vis.starts_with("grp:") {
                continue;
            }
            let (_, pkind) = entelechy_session::play::preview_port_and_kind(session, &n.id);
            let kernel_str = n.kernel.to_string();
            let k_short = short_kernel_name(&kernel_str);
            let phase = str_phase(&raw_id);
            items_map.insert(
                raw_id.clone(),
                GraphItem {
                    id: raw_id.clone(),
                    label: raw_id,
                    sub: k_short,
                    kind: GraphNodeKind::Node,
                    kernel: kernel_str,
                    group_prefix: None,
                    rank: 1,
                    has_memory: false,
                    is_image: pkind == PreviewKind::Image,
                    w: 120.0,
                    h: CARD_H,
                    base_x: 0.0,
                    base_y: 0.0,
                    x: 0.0,
                    y: 0.0,
                    phase,
                },
            );
        }

        for (out_name, _) in &graph.outputs {
            let id = format!("out:{out_name}");
            let phase = str_phase(&id);
            items_map.insert(
                id.clone(),
                GraphItem {
                    id,
                    label: out_name.clone(),
                    sub: "output".to_owned(),
                    kind: GraphNodeKind::Output,
                    kernel: String::new(),
                    group_prefix: None,
                    rank: 2,
                    has_memory: false,
                    is_image: true,
                    w: 108.0,
                    h: CARD_H,
                    base_x: 0.0,
                    base_y: 0.0,
                    x: 0.0,
                    y: 0.0,
                    phase,
                },
            );
        }

        let mut edge_map: BTreeMap<(String, String), GraphEdge> = BTreeMap::new();
        let mut state_nodes: HashSet<String> = HashSet::new();
        let mut push_edge = |raw_from: String, raw_to: String, is_state: bool| {
            let from = map_vis(&raw_from, &self.collapsed_groups);
            let to = map_vis(&raw_to, &self.collapsed_groups);
            if is_state {
                state_nodes.insert(from.clone());
                state_nodes.insert(to.clone());
            }
            if (from == to && !is_state)
                || !items_map.contains_key(&from)
                || !items_map.contains_key(&to)
            {
                return;
            }
            let key = (from.clone(), to.clone());
            if let Some(prev) = edge_map.get_mut(&key) {
                prev.count += 1;
                if !is_state {
                    prev.state = false;
                }
            } else {
                let phase = edge_phase(&from, &to);
                edge_map.insert(
                    key,
                    GraphEdge {
                        from,
                        to,
                        state: is_state,
                        count: 1,
                        from_idx: 0,
                        to_idx: 0,
                        phase,
                    },
                );
            }
        };

        let source_raw = |src: &Source| -> String {
            match src {
                Source::External(name) => format!("in:{name}"),
                Source::Node { node, .. } => node.to_string(),
            }
        };

        for n in &graph.nodes {
            let dst = n.id.to_string();
            for bind in n.inputs.values() {
                match bind {
                    Binding::Now(src) => push_edge(source_raw(src), dst.clone(), false),
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        push_edge(source_raw(source), dst.clone(), true);
                        push_edge(source_raw(initial), dst.clone(), false);
                    }
                }
            }
        }
        for (out_name, src) in &graph.outputs {
            push_edge(source_raw(src), format!("out:{out_name}"), false);
        }

        let mut edges: Vec<GraphEdge> = edge_map.into_values().collect();

        // Topological rank relaxation (24 passes) on non-state edges.
        for _ in 0..24 {
            let mut changed = false;
            for e in &edges {
                if e.state {
                    continue;
                }
                let ra = items_map.get(&e.from).map(|i| i.rank).unwrap_or(0);
                if let Some(b) = items_map.get_mut(&e.to)
                    && b.rank <= ra
                {
                    b.rank = (ra + 1).min(24);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Pull un-fed initializers right before their first consumer.
        let fed: HashSet<&str> = edges
            .iter()
            .filter(|e| !e.state)
            .map(|e| e.to.as_str())
            .collect();
        let all_ids: Vec<String> = items_map.keys().cloned().collect();
        for _ in 0..3 {
            for id in &all_ids {
                let kind = items_map[id].kind;
                if kind == GraphNodeKind::Input || fed.contains(id.as_str()) {
                    continue;
                }
                let min_reader = edges
                    .iter()
                    .filter(|e| !e.state && e.from == *id)
                    .filter_map(|e| items_map.get(&e.to).map(|i| i.rank))
                    .min();
                if let Some(r) = min_reader
                    && let Some(it) = items_map.get_mut(id)
                {
                    it.rank = r.saturating_sub(1);
                }
            }
        }

        let max_node_rank = items_map
            .values()
            .filter(|i| matches!(i.kind, GraphNodeKind::Node | GraphNodeKind::Subgraph))
            .map(|i| i.rank)
            .max()
            .unwrap_or(1);

        let mut items: Vec<GraphItem> = items_map.into_values().collect();
        for it in &mut items {
            if it.kind == GraphNodeKind::Output {
                it.rank = max_node_rank + 1;
            }
            it.has_memory = state_nodes.contains(&it.id);
            let lbl_chars = it.label.chars().count().min(18) as f32;
            let sub_chars = it.sub.chars().count().min(20) as f32;
            it.w = (lbl_chars * 6.5 + 22.0)
                .max(sub_chars * 6.0 + 18.0)
                .clamp(92.0, 168.0);
        }

        // Pre-resolve integer item indices on every edge for O(1) rendering lookups.
        let idx_map: HashMap<&str, usize> = items
            .iter()
            .enumerate()
            .map(|(i, it)| (it.id.as_str(), i))
            .collect();
        edges.retain_mut(|e| {
            let (Some(&fi), Some(&ti)) = (idx_map.get(e.from.as_str()), idx_map.get(e.to.as_str()))
            else {
                return false;
            };
            e.from_idx = fi;
            e.to_idx = ti;
            true
        });

        compute_positions(&mut items, &edges, self.mode);
        for it in &mut items {
            let (ox, oy) = self
                .node_offsets
                .get(&(self.mode, it.id.clone()))
                .copied()
                .unwrap_or((0.0, 0.0));
            it.x = it.base_x + ox;
            it.y = it.base_y + oy;
        }

        // Drop stale selection if node disappeared after compose.
        if let Some(sel) = &self.selected
            && !items.iter().any(|i| i.id == *sel)
        {
            self.selected = None;
        }

        self.items = items;
        self.edges = edges;
        self.cached_graph = Some(Arc::downgrade(&shared_graph));
        self.cached_mode = self.mode;
        self.cached_collapsed_rev = self.collapsed_rev;
    }

    /// Queries Houdini-style node details (bound editable `GraphParam`s, kernel
    /// manifest params, ports, generation, GPU ms) for `visible_id`.
    pub fn inspect_node(
        &self,
        session: &Session,
        visible_id: &str,
        gpu_timings: &[(String, f64)],
    ) -> Option<GraphNodeDetail> {
        let graph = session.graph()?;
        let item = self.items.iter().find(|i| i.id == visible_id)?;
        let declared_param_order: Vec<&str> =
            graph.params.iter().map(|p| p.name.as_str()).collect();
        let declared_set: HashSet<&str> = declared_param_order.iter().copied().collect();

        match item.kind {
            GraphNodeKind::Node => {
                let node = graph.nodes.iter().find(|n| &*n.id.0 == visible_id)?;
                let mut bound_set: HashSet<String> = HashSet::new();
                collect_node_graph_params(node, &declared_set, &mut bound_set);
                let graph_params: Vec<String> = declared_param_order
                    .iter()
                    .filter(|p| bound_set.contains(**p))
                    .map(|p| (*p).to_owned())
                    .collect();

                let mut literal_params: Vec<(String, String)> = Vec::new();
                let mut seen_kparams: HashSet<String> = HashSet::new();
                for (k, v) in &node.params {
                    seen_kparams.insert(k.clone());
                    if let ParamValue::Literal(val) = v {
                        literal_params.push((k.clone(), format!("{val}")));
                    }
                }
                let kv = session.runtime().kernel(&node.kernel);
                let generation = kv.as_ref().map(|v| v.generation().0);
                let mut outputs = Vec::new();
                if let Some(kv) = &kv {
                    let manifest = kv.manifest();
                    for p in &manifest.params {
                        if !seen_kparams.contains(&p.name) {
                            literal_params.push((p.name.clone(), format!("{}", p.default)));
                        }
                    }
                    for o in &manifest.outputs {
                        outputs.push(format!("{}: {}", o.name, o.ty));
                    }
                }

                let inputs: Vec<(String, String, bool)> = node
                    .inputs
                    .iter()
                    .map(|(port, bind)| match bind {
                        Binding::Now(src) => (port.clone(), src.to_string(), false),
                        Binding::Previous { source, .. } => {
                            (port.clone(), source.to_string(), true)
                        }
                    })
                    .collect();
                let gpu_ms = gpu_timings
                    .iter()
                    .find(|(n, _)| n == visible_id)
                    .map(|(_, ms)| *ms);
                let (_, preview_kind) =
                    entelechy_session::play::preview_port_and_kind(session, &node.id);

                Some(GraphNodeDetail {
                    id: item.id.clone(),
                    kind: GraphNodeKind::Node,
                    kernel: Some(node.kernel.to_string()),
                    generation,
                    gpu_ms,
                    preview_kind,
                    graph_params,
                    literal_params,
                    inputs,
                    outputs,
                    child_nodes: Vec::new(),
                    is_state_holder: item.has_memory,
                })
            }
            GraphNodeKind::Subgraph => {
                let pfx = item.group_prefix.as_deref()?;
                let dot_pfx = format!("{pfx}.");
                let mut bound_set: HashSet<String> = HashSet::new();
                let mut children = Vec::new();
                let mut sum_ms = 0.0;
                let mut any_ms = false;
                for node in &graph.nodes {
                    let nid = node.id.to_string();
                    if nid.starts_with(&dot_pfx) {
                        collect_node_graph_params(node, &declared_set, &mut bound_set);
                        if let Some((_, ms)) = gpu_timings.iter().find(|(n, _)| n == &nid) {
                            sum_ms += *ms;
                            any_ms = true;
                        }
                        children.push(nid);
                    }
                }
                let graph_params: Vec<String> = declared_param_order
                    .iter()
                    .filter(|p| bound_set.contains(**p))
                    .map(|p| (*p).to_owned())
                    .collect();
                Some(GraphNodeDetail {
                    id: item.id.clone(),
                    kind: GraphNodeKind::Subgraph,
                    kernel: None,
                    generation: None,
                    gpu_ms: any_ms.then_some(sum_ms),
                    preview_kind: PreviewKind::Other,
                    graph_params,
                    literal_params: Vec::new(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    child_nodes: children,
                    is_state_holder: item.has_memory,
                })
            }
            GraphNodeKind::Input | GraphNodeKind::Output => {
                let mut inputs = Vec::new();
                if item.kind == GraphNodeKind::Output
                    && let Some((_, src)) = graph
                        .outputs
                        .iter()
                        .find(|(name, _)| format!("out:{name}") == visible_id)
                {
                    inputs.push(("result".to_owned(), src.to_string(), false));
                }
                Some(GraphNodeDetail {
                    id: item.id.clone(),
                    kind: item.kind,
                    kernel: None,
                    generation: None,
                    gpu_ms: None,
                    preview_kind: if item.kind == GraphNodeKind::Output {
                        PreviewKind::Image
                    } else {
                        PreviewKind::Other
                    },
                    graph_params: Vec::new(),
                    literal_params: Vec::new(),
                    inputs,
                    outputs: Vec::new(),
                    child_nodes: Vec::new(),
                    is_state_holder: false,
                })
            }
        }
    }

    /// Renders the interactive 3-mode Node Graph into panel-local viewport `(vx, vy, vw, vh)`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_into(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        vx: u32,
        vy: u32,
        vw: u32,
        vh: u32,
        s: u32,
        preview_node: Option<&str>,
        gpu_timings: &[(String, f64)],
        time_s: f32,
    ) {
        self.viewport = (vx, vy, vw, vh);
        self.hits.clear();
        if vw < 24 * s || vh < 24 * s {
            self.static_cache.key = None;
            return;
        }
        self.sync_layout(session);

        // Auto-frame the whole constellation neatly when requested.
        if self.needs_fit {
            self.fit_to_viewport(vw, vh, s);
            self.needs_fit = false;
        }

        let now = Instant::now();
        let mut ai_active_count = 0u64;
        let mut ai_active_sig = 0xcbf2_9ce4_8422_2325u64;
        for (k, at) in &self.ai_kernel_flash {
            if now.duration_since(*at) < AI_NODE_FLASH {
                ai_active_count += 1;
                for b in k.bytes() {
                    ai_active_sig = fnv1a_step(ai_active_sig, b);
                }
                ai_active_sig = fnv1a_step(ai_active_sig, 0xFF);
            }
        }
        ai_active_sig ^= ai_active_count;

        let star_lod = matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring)
            && self.zoom < 0.56;
        let timings_sig = if star_lod || gpu_timings.is_empty() {
            0
        } else {
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (gpu_timings.len() as u64);
            for (n, ms) in gpu_timings {
                for b in n.bytes() {
                    h = fnv1a_step(h, b);
                }
                let q = (*ms * 100.0).round() as u32;
                for b in q.to_le_bytes() {
                    h = fnv1a_step(h, b);
                }
            }
            h
        };

        let key = StaticLayerKey {
            vw,
            vh,
            scale: s,
            mode: self.mode,
            layout_sig: self.layout_sig,
            drag_rev: self.drag_rev,
            cam_x_bits: self.cam_x.to_bits(),
            cam_y_bits: self.cam_y.to_bits(),
            zoom_bits: self.zoom.to_bits(),
            selected: self.selected.clone(),
            hovered: self.hovered.clone(),
            preview_node: preview_node.map(str::to_owned),
            ai_active_sig,
            timings_sig,
        };

        if self.static_cache.key.as_ref() != Some(&key) {
            self.rebuild_static_layer(vw, vh, s, preview_node, gpu_timings, now, key);
        }

        self.blit_static_layer(panel, vx, vy);
        self.hits.reserve(self.static_cache.local_hits.len());
        for h in &self.static_cache.local_hits {
            self.hits.push(GraphHit {
                id: h.id.clone(),
                kind: h.kind,
                rect: (h.rect.0 + vx, h.rect.1 + vy, h.rect.2, h.rect.3),
            });
        }
        self.render_dynamic_layer(panel, vx, vy, vw, vh, s, time_s);
    }

    /// Fast-path 24 Hz living dataflow update: blits the cached static graph
    /// backdrop/wires/cards and paints only live comets, star twinkles, and
    /// topmost tooltips directly into `panel` at the last rendered viewport.
    /// Returns the dirty panel row band `(y0, y1)` when updated, or `None` if
    /// no matching static layer cache is resident.
    pub fn render_animation_only(&self, panel: &mut hud::Panel, time_s: f32) -> Option<(u32, u32)> {
        self.static_cache.key.as_ref()?;
        let (vx, vy, vw, vh) = self.viewport;
        if vw == 0
            || vh == 0
            || self.static_cache.panel.width != vw
            || self.static_cache.panel.height != vh
            || vx.saturating_add(vw) > panel.width
            || vy.saturating_add(vh) > panel.height
        {
            return None;
        }
        let s = self.static_cache.scale.max(1);
        self.blit_static_layer(panel, vx, vy);
        self.render_dynamic_layer(panel, vx, vy, vw, vh, s, time_s);
        hud::stroke_rect_argb(panel, vx, vy, vw, vh, s, BORDER_SUBTLE);
        Some((vy, vy.saturating_add(vh).min(panel.height)))
    }

    fn blit_static_layer(&self, dst: &mut hud::Panel, vx: u32, vy: u32) {
        let src = &self.static_cache.panel;
        if src.width == 0 || src.height == 0 || dst.width == 0 || dst.height == 0 {
            return;
        }
        let w = src.width.min(dst.width.saturating_sub(vx)) as usize;
        let h = src.height.min(dst.height.saturating_sub(vy)) as usize;
        if w == 0 || h == 0 {
            return;
        }
        let src_stride = src.width as usize;
        let dst_stride = dst.width as usize;
        let vx_us = vx as usize;
        let vy_us = vy as usize;
        for row in 0..h {
            let s0 = row * src_stride;
            let d0 = (vy_us + row) * dst_stride + vx_us;
            dst.pixels[d0..d0 + w].copy_from_slice(&src.pixels[s0..s0 + w]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rebuild_static_layer(
        &mut self,
        vw: u32,
        vh: u32,
        s: u32,
        preview_node: Option<&str>,
        gpu_timings: &[(String, f64)],
        now: Instant,
        key: StaticLayerKey,
    ) {
        let active_ai_kernels: HashSet<&str> = self
            .ai_kernel_flash
            .iter()
            .filter(|(_, at)| now.duration_since(**at) < AI_NODE_FLASH)
            .map(|(k, _)| k.as_str())
            .collect();
        let bg = match self.mode {
            GraphLayoutMode::Flow | GraphLayoutMode::Seed => FLOW_BG,
            GraphLayoutMode::Nebula | GraphLayoutMode::Ring => COSMOS_BG,
        };
        self.static_cache.local_hits.clear();
        self.static_cache.pulses.clear();
        self.static_cache.twinkles.clear();
        self.static_cache.tooltips.clear();
        self.static_cache.core_glow = None;
        self.static_cache.scale = s;

        let clip = ClipRect {
            x0: 0,
            y0: 0,
            x1: vw as i32,
            y1: vh as i32,
        };

        let sf = s as f32;
        let cx = vw as f32 * 0.5;
        let cy = vh as f32 * 0.5;
        let eff_scale = (self.zoom * sf).max(0.05);
        let to_screen = |wx: f32, wy: f32| -> (f32, f32) {
            (
                cx + (wx - self.cam_x) * eff_scale,
                cy + (wy - self.cam_y) * eff_scale,
            )
        };

        // 1. Backdrop (Deep Cosmos + Bilinear Quarter-Res Nebula Clouds + Starfield OR Dot-Grid).
        match self.mode {
            GraphLayoutMode::Flow | GraphLayoutMode::Seed => {
                hud::reset_panel(&mut self.static_cache.panel, vw, vh, bg, false, None);
                let panel = &mut self.static_cache.panel;
                let step = (24.0 * eff_scale).max(10.0 * sf);
                if step >= 8.0 {
                    let ox = (cx - self.cam_x * eff_scale).rem_euclid(step);
                    let oy = (cy - self.cam_y * eff_scale).rem_euclid(step);
                    let mut gx = ox;
                    while gx < vw as f32 {
                        let ix = gx as i32;
                        let mut gy = oy;
                        while gy < vh as f32 {
                            blend_pixel(panel, ix, gy as i32, clip, 0x26C4_CEF5);
                            gy += step;
                        }
                        gx += step;
                    }
                }
            }
            GraphLayoutMode::Nebula | GraphLayoutMode::Ring => {
                // Accumulate all soft nebula clouds at 1/4 res (HiDPI) or 1/2 res (1x)
                // in L2 cache, then composite smoothly with bilinear interpolation in
                // one single write pass (no redundant clear + 16x fewer glow ops).
                let div: u32 = if s >= 2 { 4 } else { 2 };
                let nw = vw.div_ceil(div) as usize + 1;
                let nh = vh.div_ceil(div) as usize + 1;
                self.static_cache.nebula_acc.resize(nw * nh, [0, 0, 0]);
                self.static_cache.nebula_acc.fill([0, 0, 0]);

                let (core_x, core_y) = to_screen(0.0, 0.0);
                let core_r = (210.0 * eff_scale).clamp(64.0 * sf, 280.0 * sf);
                accum_nebula_glow(
                    &mut self.static_cache.nebula_acc,
                    nw,
                    nh,
                    div,
                    core_x,
                    core_y,
                    core_r,
                    (104, 132, 248),
                    0.13,
                );
                accum_nebula_glow(
                    &mut self.static_cache.nebula_acc,
                    nw,
                    nh,
                    div,
                    core_x + core_r * 0.14,
                    core_y - core_r * 0.1,
                    core_r * 0.72,
                    (146, 68, 178),
                    0.085,
                );
                let pulse_core_r = (core_r * 0.45).min(130.0 * sf);
                if core_x + pulse_core_r > 0.0
                    && core_x - pulse_core_r < vw as f32
                    && core_y + pulse_core_r > 0.0
                    && core_y - pulse_core_r < vh as f32
                {
                    self.static_cache.core_glow = Some((core_x, core_y, pulse_core_r));
                }

                let stride = (self.items.len() / 16).max(1);
                for it in self.items.iter().step_by(stride) {
                    let (sx, sy) = to_screen(it.x + it.w * 0.5, it.y + it.h * 0.5);
                    let r = (76.0 * eff_scale).clamp(28.0 * sf, 120.0 * sf);
                    if sx + r < 0.0 || sx - r > vw as f32 || sy + r < 0.0 || sy - r > vh as f32 {
                        continue;
                    }
                    let ai_hot =
                        !it.kernel.is_empty() && active_ai_kernels.contains(it.kernel.as_str());
                    let rgb = if ai_hot || self.selected.as_deref() == Some(it.id.as_str()) {
                        (255, 176, 0)
                    } else {
                        match it.kind {
                            GraphNodeKind::Input => (56, 189, 248),
                            GraphNodeKind::Output => (185, 86, 224),
                            GraphNodeKind::Subgraph => (255, 176, 0),
                            GraphNodeKind::Node if it.is_image => (64, 210, 148),
                            GraphNodeKind::Node => (96, 126, 240),
                        }
                    };
                    accum_nebula_glow(
                        &mut self.static_cache.nebula_acc,
                        nw,
                        nh,
                        div,
                        sx,
                        sy,
                        r,
                        rgb,
                        if ai_hot { 0.18 } else { 0.09 },
                    );
                }

                composite_nebula_backdrop(
                    &mut self.static_cache.panel,
                    vw,
                    vh,
                    bg,
                    &self.static_cache.nebula_acc,
                    nw,
                    div,
                );

                // Deterministic parallax starfield.
                let panel = &mut self.static_cache.panel;
                let px_off = -self.cam_x * eff_scale * 0.12;
                let py_off = -self.cam_y * eff_scale * 0.12;
                let cell = 64.0 * sf;
                let c0x = (-px_off / cell).floor() as i32 - 1;
                let c1x = ((vw as f32 - px_off) / cell).ceil() as i32 + 1;
                let c0y = (-py_off / cell).floor() as i32 - 1;
                let c1y = ((vh as f32 - py_off) / cell).ceil() as i32 + 1;
                for gx in c0x..=c1x {
                    for gy in c0y..=c1y {
                        let h0 = gx
                            .wrapping_mul(374_761_393)
                            .wrapping_add(gy.wrapping_mul(668_265_263));
                        let h1 = (h0 ^ (h0 >> 13)).wrapping_mul(1_274_126_177);
                        let u = ((h1 ^ (h1 >> 16)) as u32) as f32 / 4_294_967_296.0;
                        if u > 0.58 {
                            continue;
                        }
                        let hx = ((h1.wrapping_mul(2_246_822_519_u32 as i32) as u32) % 1000) as f32
                            / 1000.0;
                        let hy = ((h1.wrapping_mul(3_266_489_917_u32 as i32) as u32) % 1000) as f32
                            / 1000.0;
                        let sx = (px_off + (gx as f32 + hx) * cell) as i32;
                        let sy = (py_off + (gy as f32 + hy) * cell) as i32;
                        if u < 0.11 {
                            let halo = 0x2EA5_BEFF;
                            blend_pixel(panel, sx - 1, sy, clip, halo);
                            blend_pixel(panel, sx + 1, sy, clip, halo);
                            blend_pixel(panel, sx, sy - 1, clip, halo);
                            blend_pixel(panel, sx, sy + 1, clip, halo);
                            blend_pixel(panel, sx, sy, clip, 0xD2EB_F0FF);
                        } else {
                            let alpha = ((0.18 + u * 0.42) * 255.0) as u32;
                            blend_pixel(panel, sx, sy, clip, (alpha << 24) | 0x00CD_D7FA);
                        }
                    }
                }
            }
        }
        let panel = &mut self.static_cache.panel;

        if self.items.is_empty() {
            let msg = "no graph loaded";
            let (cell_w, _) = hud::glyph_cell();
            let mw = msg.len() as u32 * cell_w * s;
            hud::draw_text_argb(
                panel,
                msg,
                vw.saturating_sub(mw) / 2,
                vh / 2,
                s,
                msg.len(),
                MUTED,
            );
            self.static_cache.text_scale = s;
            self.static_cache.key = Some(key);
            return;
        }

        let focus_id = self.selected.as_deref().or(self.hovered.as_deref());

        // 2. Anti-aliased Bezier edges + cache visible edge curves for 24 Hz living pulses.
        for e in &self.edges {
            let (Some(a), Some(b)) = (self.items.get(e.from_idx), self.items.get(e.to_idx)) else {
                continue;
            };
            let is_in = focus_id == Some(e.to.as_str());
            let is_out = focus_id == Some(e.from.as_str());
            let is_connected = is_in || is_out;
            let ai_edge = (!a.kernel.is_empty() && active_ai_kernels.contains(a.kernel.as_str()))
                || (!b.kernel.is_empty() && active_ai_kernels.contains(b.kernel.as_str()));

            let col = if e.state {
                if is_connected || focus_id.is_none() {
                    0xD8FF_B000
                } else {
                    0x40D8_9A28
                }
            } else if ai_edge {
                0xE856_E39F
            } else if is_in {
                0xE838_BDF8
            } else if is_out {
                0xE8FF_B000
            } else if focus_id.is_some() {
                0x284B_5A88
            } else {
                0x885C_72B8
            };

            let thickness = if is_connected || e.state || e.count > 1 {
                (1.4 * sf).max(1.0)
            } else {
                (1.0 * sf).max(1.0)
            };

            let pulse_rgb = if e.state {
                (255, 196, 56)
            } else if ai_edge {
                (86, 236, 168)
            } else if is_in {
                (82, 212, 255)
            } else if is_out {
                (255, 194, 52)
            } else {
                (148, 182, 255)
            };
            let show_pulse = focus_id.is_none() || is_connected || e.state || ai_edge;
            let pulse_speed = if ai_edge {
                0.92
            } else if is_connected {
                0.62
            } else if e.state {
                0.44
            } else {
                0.30
            };
            let dual_pulse = is_connected || ai_edge;
            let pulse_bright = if is_connected || ai_edge {
                1.0
            } else if e.state {
                0.85
            } else {
                0.56
            };

            if e.from_idx == e.to_idx {
                let (p0, c1, c2, p3) = if self.mode == GraphLayoutMode::Seed {
                    // Right-side `<~` loop so top-center / bottom-center vertical ports stay unobstructed.
                    let (x1, y1) = to_screen(a.x + a.w, a.y + a.h * 0.25);
                    let (x2, y2) = to_screen(a.x + a.w, a.y + a.h * 0.75);
                    let bow = (24.0 * eff_scale).clamp(10.0 * sf, 38.0 * sf);
                    (
                        (x1, y1),
                        (x1 + bow, y1 - bow * 0.35),
                        (x2 + bow, y2 + bow * 0.35),
                        (x2, y2),
                    )
                } else {
                    let (x1, y1) = to_screen(a.x + a.w * 0.72, a.y);
                    let (x2, y2) = to_screen(a.x + a.w * 0.28, a.y);
                    let arch = (24.0 * eff_scale).clamp(10.0 * sf, 38.0 * sf);
                    (
                        (x1, y1),
                        (x1 + arch * 0.6, y1 - arch),
                        (x2 - arch * 0.6, y2 - arch),
                        (x2, y2),
                    )
                };
                if cubic_intersects_clip(p0, c1, c2, p3, clip, thickness + 6.0 * sf) {
                    draw_cubic_bezier(panel, clip, p0, c1, c2, p3, col, thickness, true);
                    if show_pulse {
                        self.static_cache.pulses.push(CachedEdgePulse {
                            curve: PulseCurve::Cubic(p0, c1, c2, p3),
                            rgb: pulse_rgb,
                            bright: pulse_bright,
                            speed: pulse_speed,
                            phase: e.phase,
                            dual: false,
                        });
                    }
                }
                continue;
            }

            match self.mode {
                GraphLayoutMode::Nebula => {
                    let (ax, ay) = to_screen(a.x + a.w * 0.5, a.y + a.h * 0.5);
                    let (bx, by) = to_screen(b.x + b.w * 0.5, b.y + b.h * 0.5);
                    let qx = (ax + bx) * 0.5 + (ay - by) * 0.18;
                    let qy = (ay + by) * 0.5 + (bx - ax) * 0.18;
                    if quad_intersects_clip(
                        (ax, ay),
                        (qx, qy),
                        (bx, by),
                        clip,
                        thickness + 6.0 * sf,
                    ) {
                        draw_quad_bezier(
                            panel,
                            clip,
                            (ax, ay),
                            (qx, qy),
                            (bx, by),
                            col,
                            thickness,
                            e.state,
                        );
                        if show_pulse {
                            self.static_cache.pulses.push(CachedEdgePulse {
                                curve: PulseCurve::Quad((ax, ay), (qx, qy), (bx, by)),
                                rgb: pulse_rgb,
                                bright: pulse_bright,
                                speed: pulse_speed,
                                phase: e.phase,
                                dual: dual_pulse,
                            });
                        }
                    }
                }
                GraphLayoutMode::Ring => {
                    let (ax, ay) = to_screen(a.x + a.w * 0.5, a.y + a.h * 0.5);
                    let (bx, by) = to_screen(b.x + b.w * 0.5, b.y + b.h * 0.5);
                    let (ox, oy) = to_screen(0.0, 0.0);
                    let mx = (ax + bx) * 0.5;
                    let my = (ay + by) * 0.5;
                    let qx = ox + (mx - ox) * 0.82;
                    let qy = oy + (my - oy) * 0.82;
                    if quad_intersects_clip(
                        (ax, ay),
                        (qx, qy),
                        (bx, by),
                        clip,
                        thickness + 6.0 * sf,
                    ) {
                        draw_quad_bezier(
                            panel,
                            clip,
                            (ax, ay),
                            (qx, qy),
                            (bx, by),
                            col,
                            thickness,
                            e.state,
                        );
                        if show_pulse {
                            self.static_cache.pulses.push(CachedEdgePulse {
                                curve: PulseCurve::Quad((ax, ay), (qx, qy), (bx, by)),
                                rgb: pulse_rgb,
                                bright: pulse_bright,
                                speed: pulse_speed,
                                phase: e.phase,
                                dual: dual_pulse,
                            });
                        }
                    }
                }
                GraphLayoutMode::Flow => {
                    let (x1, y1) = to_screen(a.x + a.w, a.y + a.h * 0.5);
                    let (x2, y2) = to_screen(b.x, b.y + b.h * 0.5);
                    let ahead = x2 - x1;
                    let back = ahead <= 6.0 * eff_scale;
                    let reach = if back {
                        (56.0 * eff_scale) + ahead.abs() * 0.24
                    } else {
                        (28.0 * eff_scale).max(ahead * 0.48)
                    };
                    let dip = if back {
                        (48.0 * eff_scale) + (y2 - y1).abs() * 0.2
                    } else {
                        0.0
                    };
                    let c1 = (x1 + reach, y1 + dip);
                    let c2 = (x2 - reach, y2 + dip);
                    if cubic_intersects_clip((x1, y1), c1, c2, (x2, y2), clip, thickness + 6.0 * sf)
                    {
                        draw_cubic_bezier(
                            panel,
                            clip,
                            (x1, y1),
                            c1,
                            c2,
                            (x2, y2),
                            col,
                            thickness,
                            e.state,
                        );
                        if show_pulse {
                            self.static_cache.pulses.push(CachedEdgePulse {
                                curve: PulseCurve::Cubic((x1, y1), c1, c2, (x2, y2)),
                                rgb: pulse_rgb,
                                bright: pulse_bright,
                                speed: pulse_speed,
                                phase: e.phase,
                                dual: dual_pulse,
                            });
                        }
                    }
                }
                GraphLayoutMode::Seed => {
                    // Bottom-to-top Living Seed vertical network: wires rise from producer top
                    // port into consumer bottom port, with `<~` feedback sweeping right cleanly.
                    let (x1, y1) = to_screen(a.x + a.w * 0.5, a.y);
                    let (x2, y2) = to_screen(b.x + b.w * 0.5, b.y + b.h);
                    let rise = y1 - y2;
                    let back = rise <= 6.0 * eff_scale;
                    let (c1, c2) = if back {
                        let swing = (52.0 * eff_scale) + (x2 - x1).abs() * 0.22 + rise.abs() * 0.16;
                        let reach = (28.0 * eff_scale).max(rise.abs() * 0.35);
                        ((x1 + swing, y1 - reach), (x2 + swing, y2 + reach))
                    } else {
                        let reach = (22.0 * eff_scale).max(rise * 0.48);
                        ((x1, y1 - reach), (x2, y2 + reach))
                    };
                    if cubic_intersects_clip((x1, y1), c1, c2, (x2, y2), clip, thickness + 6.0 * sf)
                    {
                        draw_cubic_bezier(
                            panel,
                            clip,
                            (x1, y1),
                            c1,
                            c2,
                            (x2, y2),
                            col,
                            thickness,
                            e.state,
                        );
                        if show_pulse {
                            self.static_cache.pulses.push(CachedEdgePulse {
                                curve: PulseCurve::Cubic((x1, y1), c1, c2, (x2, y2)),
                                rgb: pulse_rgb,
                                bright: pulse_bright,
                                speed: pulse_speed,
                                phase: e.phase,
                                dual: dual_pulse,
                            });
                        }
                    }
                }
            }
        }

        // 3. Node rendering: true celestial stars with diffraction spikes when zoomed out
        // in Nebula/Ring mode, smoothly resolving into crisp labeled cards up close.
        let (cell_w, _) = hud::glyph_cell();
        let text_scale = if eff_scale >= 1.35 * sf { s } else { s.min(1) };
        self.static_cache.text_scale = text_scale;
        let t_char_w = cell_w * text_scale;
        let star_lod = matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring)
            && self.zoom < 0.56;

        for it in &self.items {
            let (sx0, sy0) = to_screen(it.x, it.y);
            let sw = (it.w * eff_scale).max(10.0 * sf);
            let sh = (it.h * eff_scale).max(10.0 * sf);
            let star_cx = sx0 + sw * 0.5;
            let star_cy = sy0 + sh * 0.5;

            let is_sel = self.selected.as_deref() == Some(it.id.as_str());
            let is_hov = self.hovered.as_deref() == Some(it.id.as_str());
            let is_pv = preview_node == Some(it.id.as_str());
            let is_ai = !it.kernel.is_empty() && active_ai_kernels.contains(it.kernel.as_str());

            let accent = if is_sel || is_ai {
                GOLD
            } else if is_pv {
                EMERALD
            } else {
                match it.kind {
                    GraphNodeKind::Input => CYAN,
                    GraphNodeKind::Output => VIOLET,
                    GraphNodeKind::Subgraph => GOLD,
                    GraphNodeKind::Node => INDIGO,
                }
            };

            if star_lod {
                let major = is_sel
                    || is_hov
                    || is_pv
                    || is_ai
                    || it.has_memory
                    || matches!(it.kind, GraphNodeKind::Output | GraphNodeKind::Subgraph);
                let base_r =
                    ((3.4 + (self.zoom / 0.56) * 2.2) * sf) * if major { 1.28 } else { 1.0 };
                let hit_half = (base_r * 2.2).max(9.0 * sf).round() as i32;
                let hx0 = (star_cx.round() as i32 - hit_half).max(clip.x0);
                let hy0 = (star_cy.round() as i32 - hit_half).max(clip.y0);
                let hx1 = (star_cx.round() as i32 + hit_half).min(clip.x1);
                let hy1 = (star_cy.round() as i32 + hit_half).min(clip.y1);
                if hx1 <= hx0 || hy1 <= hy0 {
                    continue;
                }
                self.static_cache.local_hits.push(GraphHit {
                    id: it.id.clone(),
                    kind: it.kind,
                    rect: (
                        hx0 as u32,
                        hy0 as u32,
                        (hx1 - hx0) as u32,
                        (hy1 - hy0) as u32,
                    ),
                });

                let rgb = (
                    ((accent >> 16) & 0xFF) as u8,
                    ((accent >> 8) & 0xFF) as u8,
                    (accent & 0xFF) as u8,
                );
                let focused = is_sel || is_hov || is_pv || is_ai;
                draw_celestial_star(
                    panel, clip, star_cx, star_cy, base_r, rgb, focused, major, 0.92, sf,
                );
                self.static_cache.twinkles.push(CachedTwinkle {
                    x: star_cx,
                    y: star_cy,
                    radius: (base_r * if focused { 3.2 } else { 2.4 }).max(7.0 * sf),
                    rgb,
                    intensity: if focused {
                        0.24
                    } else if major {
                        0.16
                    } else {
                        0.11
                    },
                    phase: it.phase,
                    speed: 1.9,
                });

                if is_hov || is_sel || is_ai {
                    let lbl_col = if is_sel || is_ai { GOLD } else { IVORY };
                    let border_col = if is_sel || is_ai {
                        GOLD
                    } else if is_pv {
                        EMERALD
                    } else {
                        accent
                    };
                    self.static_cache.tooltips.push(CachedStarTooltip {
                        cx: star_cx,
                        cy: star_cy,
                        base_r,
                        label: it.label.clone(),
                        lbl_col,
                        border_col,
                    });
                }
                continue;
            }

            let rx0 = sx0.round() as i32;
            let ry0 = sy0.round() as i32;
            let rx1 = (sx0 + sw).round() as i32;
            let ry1 = (sy0 + sh).round() as i32;
            if rx1 <= clip.x0 || rx0 >= clip.x1 || ry1 <= clip.y0 || ry0 >= clip.y1 {
                continue;
            }

            let fill = if is_sel {
                CARD_FILL_SEL
            } else if is_hov {
                CARD_FILL_HOVER
            } else {
                CARD_FILL
            };

            let hx0 = rx0.max(clip.x0) as u32;
            let hy0 = ry0.max(clip.y0) as u32;
            let hx1 = rx1.min(clip.x1) as u32;
            let hy1 = ry1.min(clip.y1) as u32;
            if hx1 > hx0 && hy1 > hy0 {
                self.static_cache.local_hits.push(GraphHit {
                    id: it.id.clone(),
                    kind: it.kind,
                    rect: (hx0, hy0, hx1 - hx0, hy1 - hy0),
                });
            }

            if is_sel || is_pv || is_ai || it.has_memory {
                let glow_rgb = if is_pv && !is_sel {
                    (86, 227, 159)
                } else {
                    (255, 176, 0)
                };
                let glow_r = (sw.max(sh) * 0.72).max(20.0 * sf);
                let base_int = if is_sel || is_ai {
                    0.22
                } else if is_pv {
                    0.16
                } else {
                    0.09
                };
                draw_radial_glow(panel, clip, star_cx, star_cy, glow_r, glow_rgb, base_int);
                self.static_cache.twinkles.push(CachedTwinkle {
                    x: star_cx,
                    y: star_cy,
                    radius: glow_r * 0.62,
                    rgb: glow_rgb,
                    intensity: base_int * 0.45,
                    phase: it.phase,
                    speed: 2.2,
                });
            }

            // Fill clipped card body + left semantic stripe + border.
            fill_clipped_rect(panel, clip, rx0, ry0, rx1, ry1, fill);
            let stripe_w = (2 * s).max(1) as i32;
            fill_clipped_rect(
                panel,
                clip,
                rx0,
                ry0,
                (rx0 + stripe_w).min(rx1),
                ry1,
                accent,
            );
            let border = if is_sel || is_pv || is_ai || is_hov {
                accent
            } else {
                (accent & 0x00FF_FFFF) | 0x6600_0000
            };
            stroke_clipped_rect(panel, clip, rx0, ry0, rx1, ry1, s as i32, border);

            // Subtle Houdini-style top/bottom port connector pips in vertical Seed layout.
            if self.mode == GraphLayoutMode::Seed {
                let port_w = (4 * s) as i32;
                let half_h = s as i32;
                let mid_x = (rx0 + rx1 - port_w) / 2;
                if it.kind != GraphNodeKind::Input {
                    fill_clipped_rect(
                        panel,
                        clip,
                        mid_x,
                        ry1 - half_h,
                        mid_x + port_w,
                        ry1 + half_h,
                        border,
                    );
                }
                if it.kind != GraphNodeKind::Output {
                    fill_clipped_rect(
                        panel,
                        clip,
                        mid_x,
                        ry0 - half_h,
                        mid_x + port_w,
                        ry0 + half_h,
                        accent,
                    );
                }
            }

            // Tiny status indicator pips on top-right corner (pv = Emerald, state <~ = Gold).
            let mut pip_x = rx1 - (5 * s) as i32;
            let pip_y = ry0 + (4 * s) as i32;
            let pip_sz = (3 * s) as i32;
            if is_pv && pip_x > rx0 + stripe_w {
                fill_clipped_rect(
                    panel,
                    clip,
                    pip_x,
                    pip_y,
                    pip_x + pip_sz,
                    pip_y + pip_sz,
                    EMERALD,
                );
                pip_x -= (5 * s) as i32;
            }
            if it.has_memory && pip_x > rx0 + stripe_w {
                fill_clipped_rect(
                    panel,
                    clip,
                    pip_x,
                    pip_y,
                    pip_x + pip_sz,
                    pip_y + pip_sz,
                    GOLD,
                );
                pip_x -= (5 * s) as i32;
            }
            if it.is_image && it.kind == GraphNodeKind::Node && !is_pv && pip_x > rx0 + stripe_w {
                fill_clipped_rect(
                    panel,
                    clip,
                    pip_x,
                    pip_y,
                    pip_x + pip_sz,
                    pip_y + pip_sz,
                    0x9956_E39F,
                );
            }

            // Text rendering when card is large enough and inside clip bounds.
            let card_w_u = (rx1 - rx0).max(0) as u32;
            let card_h_u = (ry1 - ry0).max(0) as u32;
            let tx_i = rx0 + stripe_w + (3 * s) as i32;
            let ty1_i = ry0 + (4 * s) as i32;
            let right_limit = rx1.min(clip.x1) - (3 * s) as i32;
            if card_w_u >= t_char_w * 3
                && card_h_u >= 11 * text_scale
                && tx_i >= clip.x0
                && right_limit > tx_i + t_char_w as i32
                && ty1_i >= clip.y0
                && ty1_i + (8 * text_scale) as i32 <= clip.y1
            {
                let tx = tx_i as u32;
                let avail_cols = ((right_limit - tx_i) as u32 / t_char_w).max(2) as usize;
                let title_col = if is_sel || is_ai {
                    GOLD
                } else if is_pv || is_hov {
                    IVORY
                } else {
                    TEXT
                };
                hud::draw_text_argb(
                    panel,
                    &it.label,
                    tx,
                    ty1_i as u32,
                    text_scale,
                    avail_cols,
                    title_col,
                );
                let ty2_i = ry0 + (14 * text_scale) as i32;
                if card_h_u >= 21 * text_scale
                    && ty2_i >= clip.y0
                    && ty2_i + (8 * text_scale) as i32 <= clip.y1
                {
                    if let Some((_, ms)) = gpu_timings.iter().find(|(n, _)| n == &it.id) {
                        let sub_txt = format!("{:.2}ms · {}", ms, it.sub);
                        hud::draw_text_argb(
                            panel,
                            &sub_txt,
                            tx,
                            ty2_i as u32,
                            text_scale,
                            avail_cols,
                            if is_pv { EMERALD } else { MUTED },
                        );
                    } else {
                        hud::draw_text_argb(
                            panel,
                            &it.sub,
                            tx,
                            ty2_i as u32,
                            text_scale,
                            avail_cols,
                            if is_pv { EMERALD } else { MUTED },
                        );
                    }
                }
            }
        }

        self.static_cache.key = Some(key);
    }

    #[allow(clippy::too_many_arguments)]
    fn render_dynamic_layer(
        &self,
        panel: &mut hud::Panel,
        vx: u32,
        vy: u32,
        vw: u32,
        vh: u32,
        s: u32,
        time_s: f32,
    ) {
        let clip = ClipRect {
            x0: vx as i32,
            y0: vy as i32,
            x1: (vx + vw) as i32,
            y1: (vy + vh) as i32,
        };
        let ox = vx as f32;
        let oy = vy as f32;
        let sf = s as f32;

        // 1. Gentle cosmic galaxy core breathing shimmer (coarse block step, <0.03ms).
        if let Some((cx, cy, core_r)) = self.static_cache.core_glow {
            let breath = 0.5 + 0.5 * (time_s * 1.35).sin();
            if breath > 0.05 {
                draw_radial_glow_step(
                    panel,
                    clip,
                    ox + cx,
                    oy + cy,
                    core_r,
                    (118, 142, 255),
                    0.05 * breath,
                    4,
                );
            }
        }

        // 2. Living directional dataflow pulse comets gliding along visible wires.
        for p in &self.static_cache.pulses {
            let pulse_t = (time_s * p.speed + p.phase).rem_euclid(1.0);
            match p.curve {
                PulseCurve::Quad(p0, p1, p2) => {
                    let q0 = (p0.0 + ox, p0.1 + oy);
                    let q1 = (p1.0 + ox, p1.1 + oy);
                    let q2 = (p2.0 + ox, p2.1 + oy);
                    draw_quad_pulse(panel, clip, q0, q1, q2, pulse_t, p.rgb, p.bright, sf);
                    if p.dual {
                        draw_quad_pulse(
                            panel,
                            clip,
                            q0,
                            q1,
                            q2,
                            (pulse_t + 0.5).fract(),
                            p.rgb,
                            p.bright * 0.82,
                            sf,
                        );
                    }
                }
                PulseCurve::Cubic(p0, p1, p2, p3) => {
                    let c0 = (p0.0 + ox, p0.1 + oy);
                    let c1 = (p1.0 + ox, p1.1 + oy);
                    let c2 = (p2.0 + ox, p2.1 + oy);
                    let c3 = (p3.0 + ox, p3.1 + oy);
                    draw_cubic_pulse(panel, clip, c0, c1, c2, c3, pulse_t, p.rgb, p.bright, sf);
                    if p.dual {
                        draw_cubic_pulse(
                            panel,
                            clip,
                            c0,
                            c1,
                            c2,
                            c3,
                            (pulse_t + 0.5).fract(),
                            p.rgb,
                            p.bright * 0.82,
                            sf,
                        );
                    }
                }
            }
        }

        // 3. Subtle star twinkling & focused-node breathing halo accents.
        for tw in &self.static_cache.twinkles {
            let wave = 0.5 + 0.5 * (time_s * tw.speed + tw.phase * std::f32::consts::TAU).sin();
            let intensity = tw.intensity * wave;
            if intensity > 0.015 {
                let step = if tw.radius > 28.0 { 2 } else { 1 };
                draw_radial_glow_step(
                    panel,
                    clip,
                    ox + tw.x,
                    oy + tw.y,
                    tw.radius,
                    tw.rgb,
                    intensity,
                    step,
                );
            }
        }

        // 4. Pass 4: Crisp topmost floating pill badges for hovered/selected/AI stars in Star-LOD.
        if !self.static_cache.tooltips.is_empty() {
            let (cell_w, _) = hud::glyph_cell();
            let text_scale = self.static_cache.text_scale.max(1);
            let t_char_w = cell_w * text_scale;
            for tip in &self.static_cache.tooltips {
                let star_cx = ox + tip.cx;
                let star_cy = oy + tip.cy;
                let lbl_cols = tip.label.chars().count().min(20);
                let pad_h = 4 * text_scale;
                let pad_v = 2 * text_scale;
                let lw = lbl_cols as u32 * t_char_w;
                let pill_w = lw + pad_h * 2;
                let pill_h = 7 * text_scale + pad_v * 2;
                let px = (star_cx.round() as i32 - (pill_w / 2) as i32).clamp(
                    clip.x0 + 2 * s as i32,
                    (clip.x1 - pill_w as i32 - 2 * s as i32).max(clip.x0),
                );
                let mut py = (star_cy + tip.base_r * 1.65 + 4.0 * sf).round() as i32;
                if py + pill_h as i32 + 2 * s as i32 > clip.y1 {
                    py = (star_cy - tip.base_r * 1.65 - pill_h as f32 - 4.0 * sf).round() as i32;
                }
                if py >= clip.y0 && py + pill_h as i32 <= clip.y1 && px + pill_w as i32 <= clip.x1 {
                    fill_clipped_rect(
                        panel,
                        clip,
                        px,
                        py,
                        px + pill_w as i32,
                        py + pill_h as i32,
                        0xF00B_0E18,
                    );
                    stroke_clipped_rect(
                        panel,
                        clip,
                        px,
                        py,
                        px + pill_w as i32,
                        py + pill_h as i32,
                        text_scale as i32,
                        (tip.border_col & 0x00FF_FFFF) | 0xCC00_0000,
                    );
                    hud::draw_text_argb(
                        panel,
                        &tip.label,
                        (px as u32) + pad_h,
                        (py as u32) + pad_v,
                        text_scale,
                        lbl_cols,
                        tip.lbl_col,
                    );
                }
            }
        }
    }

    fn fit_to_viewport(&mut self, vw: u32, vh: u32, s: u32) {
        if self.items.is_empty() || vw == 0 || vh == 0 {
            self.cam_x = 0.0;
            self.cam_y = 0.0;
            self.zoom = 1.0;
            return;
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for it in &self.items {
            min_x = min_x.min(it.x);
            min_y = min_y.min(it.y);
            max_x = max_x.max(it.x + it.w);
            max_y = max_y.max(it.y + it.h);
        }
        let bw = (max_x - min_x).max(120.0);
        let bh = (max_y - min_y).max(80.0);
        let pad = 24.0 * s as f32;
        let avail_w = (vw as f32 - pad * 2.0).max(40.0) / s.max(1) as f32;
        let avail_h = (vh as f32 - pad * 2.0).max(40.0) / s.max(1) as f32;
        self.cam_x = (min_x + max_x) * 0.5;
        self.cam_y = (min_y + max_y) * 0.5;
        self.zoom = (avail_w / bw).min(avail_h / bh).clamp(0.32, 1.35);
    }
}

/// Collects every `GraphParam` name referenced by a single node's `params` or `domain`.
fn collect_node_graph_params(node: &Node, declared: &HashSet<&str>, out: &mut HashSet<String>) {
    for val in node.params.values() {
        if let ParamValue::Graph(name) = val
            && declared.contains(name.as_str())
        {
            out.insert(name.clone());
        }
    }
    if let Some(DomainSpec::Expr(expr)) = &node.domain {
        collect_domain_params(expr, declared, out);
    }
}

fn collect_domain_params(expr: &DomainExpr, declared: &HashSet<&str>, out: &mut HashSet<String>) {
    match expr {
        DomainExpr::Name(name) => {
            if declared.contains(name.as_str()) {
                out.insert(name.clone());
            }
        }
        DomainExpr::Vector(items) | DomainExpr::Call(_, items) => {
            for item in items {
                collect_domain_params(item, declared, out);
            }
        }
        DomainExpr::Neg(inner) => collect_domain_params(inner, declared, out),
        DomainExpr::Binary(_, lhs, rhs) => {
            collect_domain_params(lhs, declared, out);
            collect_domain_params(rhs, declared, out);
        }
        DomainExpr::Int(_)
        | DomainExpr::Float(_)
        | DomainExpr::Count(_)
        | DomainExpr::Size(_)
        | DomainExpr::Value(_, _)
        | DomainExpr::Context(_) => {}
    }
}

fn subgraph_prefix(node_id: &str) -> Option<&str> {
    let idx = node_id.find('.')?;
    (idx > 0).then_some(&node_id[..idx])
}

fn short_kernel_name(kernel: &str) -> String {
    let no_ver = kernel.split('@').next().unwrap_or(kernel);
    no_ver.rsplit('.').next().unwrap_or(no_ver).to_owned()
}

fn fnv1a_step(hash: u64, byte: u8) -> u64 {
    (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
}

/// Deterministic PRNG matching Web Studio's `seededRand(1)` for reproducible constellations.
struct SeededRng(u32);

impl SeededRng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
}

/// Computes world-space positions for all 3 layout modes (`Nebula`, `Ring`, `Flow`).
fn compute_positions(items: &mut [GraphItem], edges: &[GraphEdge], mode: GraphLayoutMode) {
    let n = items.len();
    if n == 0 {
        return;
    }
    let idx_of: HashMap<String, usize> = items
        .iter()
        .enumerate()
        .map(|(i, it)| (it.id.clone(), i))
        .collect();

    // Group and 2-pass barycenter-order layers by topological rank.
    let mut order_by_rank: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, it) in items.iter().enumerate() {
        order_by_rank.entry(it.rank).or_default().push(idx);
    }
    let ranks: Vec<usize> = order_by_rank.keys().copied().collect();
    let mut place = vec![0usize; n];
    for &rk in &ranks {
        for (k, &idx) in order_by_rank[&rk].iter().enumerate() {
            place[idx] = k;
        }
    }
    for _ in 0..2 {
        for &rk in &ranks {
            let arr = order_by_rank.get_mut(&rk).expect("rank present");
            arr.sort_by(|&ia, &ib| {
                let avg = |target: usize| -> f64 {
                    let mut sum = 0.0;
                    let mut cnt = 0usize;
                    for e in edges {
                        if !e.state
                            && idx_of.get(e.to.as_str()) == Some(&target)
                            && let Some(&src) = idx_of.get(e.from.as_str())
                        {
                            sum += place[src] as f64;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        sum / cnt as f64
                    } else {
                        place[target] as f64
                    }
                };
                avg(ia)
                    .partial_cmp(&avg(ib))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for (k, &idx) in arr.iter().enumerate() {
                place[idx] = k;
            }
        }
    }

    match mode {
        GraphLayoutMode::Nebula => {
            let mut rng = SeededRng(1);
            let mut by_layer: Vec<usize> = (0..n).collect();
            by_layer.sort_by_key(|&i| (items[i].rank, i));
            let mut x = vec![0.0f64; n];
            let mut y = vec![0.0f64; n];
            for (k, &i) in by_layer.iter().enumerate() {
                let rad = 76.0 * ((k as f64) + 0.5).sqrt();
                let ang = (k as f64) * 2.399_963_2;
                x[i] = rad * ang.cos();
                y[i] = rad * ang.sin();
            }
            let links: Vec<(usize, usize, f64)> = edges
                .iter()
                .filter_map(|e| {
                    let ia = *idx_of.get(e.from.as_str())?;
                    let ib = *idx_of.get(e.to.as_str())?;
                    (ia != ib).then_some((ia, ib, if e.state { 0.35 } else { 1.0 }))
                })
                .collect();

            let spring_l = 148.0;
            let cell = 340.0;
            let steps = 220usize;
            let mut fx = vec![0.0f64; n];
            let mut fy = vec![0.0f64; n];
            let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();

            for step in 0..steps {
                let heat = 52.0 * (1.0 - step as f64 / steps as f64) + 2.0;
                fx.fill(0.0);
                fy.fill(0.0);
                grid.clear();
                for i in 0..n {
                    let key = ((x[i] / cell).floor() as i32, (y[i] / cell).floor() as i32);
                    grid.entry(key).or_default().push(i);
                }
                for (&(cx, cy), ids) in &grid {
                    for dx_c in -1..=1 {
                        for dy_c in -1..=1 {
                            let Some(nb) = grid.get(&(cx + dx_c, cy + dy_c)) else {
                                continue;
                            };
                            for &i in ids {
                                for &j in nb {
                                    if j <= i {
                                        continue;
                                    }
                                    let mut dx = x[i] - x[j];
                                    let mut dy = y[i] - y[j];
                                    let mut d2 = dx * dx + dy * dy;
                                    if d2 < 1.0 {
                                        dx = rng.next_f64() * 2.0 - 1.0;
                                        dy = rng.next_f64() * 2.0 - 1.0;
                                        d2 = 1.0;
                                    }
                                    if d2 > cell * cell {
                                        continue;
                                    }
                                    let f = (spring_l * spring_l) / d2;
                                    fx[i] += dx * f;
                                    fy[i] += dy * f;
                                    fx[j] -= dx * f;
                                    fy[j] -= dy * f;
                                }
                            }
                        }
                    }
                }
                for &(ia, ib, w) in &links {
                    let dx = x[ib] - x[ia];
                    let dy = y[ib] - y[ia];
                    let d = dx.hypot(dy).max(1.0);
                    let f = (w * d) / spring_l;
                    fx[ia] += dx * f;
                    fy[ia] += dy * f;
                    fx[ib] -= dx * f;
                    fy[ib] -= dy * f;
                }
                for i in 0..n {
                    fx[i] -= x[i] * 0.024;
                    fy[i] -= y[i] * 0.024;
                    let m = fx[i].hypot(fy[i]).max(1.0);
                    let step_s = m.min(heat) / m;
                    x[i] += fx[i] * step_s;
                    y[i] += fy[i] * step_s;
                }
            }

            // Differential spiral arm rotation.
            let far = (0..n).fold(1.0f64, |acc, i| acc.max(x[i].hypot(y[i])));
            for i in 0..n {
                let rad = x[i].hypot(y[i]);
                let ang = y[i].atan2(x[i]) + 2.1 * (rad / far).powf(1.3);
                x[i] = rad * ang.cos();
                y[i] = rad * ang.sin();
            }

            // Non-overlap box push-apart.
            for _ in 0..70 {
                let mut moved = false;
                for i in 0..n {
                    for j in (i + 1)..n {
                        let ox =
                            (f64::from(items[i].w + items[j].w)) * 0.5 + 16.0 - (x[i] - x[j]).abs();
                        let oy = f64::from(CARD_H) + 16.0 - (y[i] - y[j]).abs();
                        if ox <= 0.0 || oy <= 0.0 {
                            continue;
                        }
                        moved = true;
                        if ox * 0.38 < oy {
                            let sx = if x[i] >= x[j] { 1.0 } else { -1.0 };
                            x[i] += sx * ox * 0.5;
                            x[j] -= sx * ox * 0.5;
                        } else {
                            let sy = if y[i] >= y[j] { 1.0 } else { -1.0 };
                            y[i] += sy * oy * 0.5;
                            y[j] -= sy * oy * 0.5;
                        }
                    }
                }
                if !moved {
                    break;
                }
            }

            let cx = x.iter().sum::<f64>() / n as f64;
            let cy = y.iter().sum::<f64>() / n as f64;
            for i in 0..n {
                items[i].base_x = (x[i] - cx) as f32 - items[i].w * 0.5;
                items[i].base_y = (y[i] - cy) as f32 - CARD_H * 0.5;
            }
        }
        GraphLayoutMode::Ring => {
            let mut radius = 0.0f64;
            let mut angles: HashMap<usize, f64> = HashMap::new();
            let gx = 24.0;
            let gy = 44.0;
            for &rk in &ranks {
                let ids = &order_by_rank[&rk];
                let circum: f64 = ids.iter().map(|&i| f64::from(items[i].w) + gx).sum();
                let need = circum / std::f64::consts::TAU;
                let max_w = ids
                    .iter()
                    .map(|&i| f64::from(items[i].w))
                    .fold(80.0f64, f64::max);
                let step = max_w * 0.68 + gy;
                radius = if radius > 0.0 || ids.len() > 1 {
                    (radius + step).max(need)
                } else {
                    need
                };

                let mut want: Vec<(f64, usize)> = ids
                    .iter()
                    .enumerate()
                    .map(|(k, &i)| {
                        let mut sin_s = 0.0;
                        let mut cos_s = 0.0;
                        let mut cnt = 0usize;
                        for e in edges {
                            if !e.state
                                && idx_of.get(e.to.as_str()) == Some(&i)
                                && let Some(&src) = idx_of.get(e.from.as_str())
                                && let Some(&a) = angles.get(&src)
                            {
                                sin_s += a.sin();
                                cos_s += a.cos();
                                cnt += 1;
                            }
                        }
                        if cnt == 0 {
                            (
                                std::f64::consts::TAU * k as f64 / ids.len().max(1) as f64,
                                i,
                            )
                        } else {
                            let mut a = sin_s.atan2(cos_s);
                            if a < 0.0 {
                                a += std::f64::consts::TAU;
                            }
                            (a, i)
                        }
                    })
                    .collect();
                want.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                let gaps: Vec<f64> = want
                    .iter()
                    .map(|&(_, i)| (f64::from(items[i].w) + gx) / radius.max(1.0))
                    .collect();
                let mut angs: Vec<f64> = want.iter().map(|&(a, _)| a).collect();
                for _ in 0..(angs.len() * 2) {
                    for k in 1..angs.len() {
                        let least = (gaps[k - 1] + gaps[k]) * 0.5;
                        if angs[k] - angs[k - 1] < least {
                            angs[k] = angs[k - 1] + least;
                        }
                    }
                }
                for (k, &(_, i)) in want.iter().enumerate() {
                    let a = angs[k];
                    angles.insert(i, a);
                    items[i].base_x = (a.sin() * radius) as f32 - items[i].w * 0.5;
                    items[i].base_y = (-a.cos() * radius) as f32 - CARD_H * 0.5;
                }
            }
        }
        GraphLayoutMode::Flow => {
            let mut cur_x = 0.0f32;
            let col_gap = 58.0f32;
            let row_gap = 18.0f32;
            for &rk in &ranks {
                let ids = &order_by_rank[&rk];
                let col_w = ids.iter().map(|&i| items[i].w).fold(92.0f32, f32::max);
                let total_h =
                    ids.len() as f32 * CARD_H + ids.len().saturating_sub(1) as f32 * row_gap;
                for (k, &i) in ids.iter().enumerate() {
                    items[i].base_x = cur_x;
                    items[i].base_y = -total_h * 0.5 + k as f32 * (CARD_H + row_gap);
                }
                cur_x += col_w + col_gap;
            }
            let mid_x = (cur_x - col_gap).max(0.0) * 0.5;
            for it in items.iter_mut() {
                it.base_x -= mid_x;
            }
        }
        GraphLayoutMode::Seed => {
            // Bottom-to-top vertical Living Seed DAG: rank 0 roots at the bottom,
            // higher ranks rising upward symmetrically to outputs crowning the top.
            let col_gap = 24.0f32;
            let row_gap = 46.0f32;
            let total_h =
                ranks.len() as f32 * CARD_H + ranks.len().saturating_sub(1) as f32 * row_gap;
            let mut cur_y = total_h * 0.5 - CARD_H;
            for &rk in &ranks {
                let ids = &order_by_rank[&rk];
                let row_w: f32 = ids.iter().map(|&i| items[i].w).sum::<f32>()
                    + ids.len().saturating_sub(1) as f32 * col_gap;
                let mut cur_x = -row_w * 0.5;
                for &i in ids {
                    items[i].base_x = cur_x;
                    items[i].base_y = cur_y;
                    cur_x += items[i].w + col_gap;
                }
                cur_y -= CARD_H + row_gap;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ClipRect {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

#[inline]
const fn div255(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

#[inline]
const fn blend_word(dst: u32, src: u32) -> u32 {
    let a = src >> 24;
    if a == 0 {
        return dst;
    }
    if a == 255 {
        return src;
    }
    let inv = 255 - a;
    let r = div255(((src >> 16) & 0xFF) * a + ((dst >> 16) & 0xFF) * inv);
    let g = div255(((src >> 8) & 0xFF) * a + ((dst >> 8) & 0xFF) * inv);
    let b = div255((src & 0xFF) * a + (dst & 0xFF) * inv);
    let da = dst >> 24;
    let oa = a + div255(da * inv);
    let oa_c = if oa > 255 { 255 } else { oa };
    (oa_c << 24) | (r << 16) | (g << 8) | b
}

#[inline]
const fn screen_add_word(dst: u32, sr: u32, sg: u32, sb: u32) -> u32 {
    let da = dst & 0xFF00_0000;
    let dr = (dst >> 16) & 0xFF;
    let dg = (dst >> 8) & 0xFF;
    let db = dst & 0xFF;
    let r = dr + div255(sr * (255 - dr));
    let g = dg + div255(sg * (255 - dg));
    let b = db + div255(sb * (255 - db));
    da | (r << 16) | (g << 8) | b
}

#[inline]
fn blend_pixel(panel: &mut hud::Panel, x: i32, y: i32, clip: ClipRect, src: u32) {
    if x < clip.x0 || y < clip.y0 || x >= clip.x1 || y >= clip.y1 {
        return;
    }
    let ux = x as u32;
    let uy = y as u32;
    if ux >= panel.width || uy >= panel.height {
        return;
    }
    let idx = (uy as usize) * (panel.width as usize) + (ux as usize);
    panel.pixels[idx] = blend_word(panel.pixels[idx], src);
}

#[inline]
fn quad_intersects_clip(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    clip: ClipRect,
    pad: f32,
) -> bool {
    let min_x = p0.0.min(p1.0).min(p2.0) - pad;
    let max_x = p0.0.max(p1.0).max(p2.0) + pad;
    let min_y = p0.1.min(p1.1).min(p2.1) - pad;
    let max_y = p0.1.max(p1.1).max(p2.1) + pad;
    max_x >= clip.x0 as f32
        && min_x <= clip.x1 as f32
        && max_y >= clip.y0 as f32
        && min_y <= clip.y1 as f32
}

#[inline]
fn cubic_intersects_clip(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    clip: ClipRect,
    pad: f32,
) -> bool {
    let min_x = p0.0.min(p1.0).min(p2.0).min(p3.0) - pad;
    let max_x = p0.0.max(p1.0).max(p2.0).max(p3.0) + pad;
    let min_y = p0.1.min(p1.1).min(p2.1).min(p3.1) - pad;
    let max_y = p0.1.max(p1.1).max(p2.1).max(p3.1) + pad;
    max_x >= clip.x0 as f32
        && min_x <= clip.x1 as f32
        && max_y >= clip.y0 as f32
        && min_y <= clip.y1 as f32
}

fn str_phase(s: &str) -> f32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h = fnv1a_step(h, b);
    }
    ((h >> 32) as u32 % 10_000) as f32 / 10_000.0
}

fn edge_phase(from: &str, to: &str) -> f32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in from.bytes() {
        h = fnv1a_step(h, b);
    }
    h = fnv1a_step(h, b'>');
    for b in to.bytes() {
        h = fnv1a_step(h, b);
    }
    ((h >> 32) as u32 % 10_000) as f32 / 10_000.0
}

#[allow(clippy::too_many_arguments)]
fn draw_celestial_star(
    panel: &mut hud::Panel,
    clip: ClipRect,
    cx: f32,
    cy: f32,
    r: f32,
    rgb: (u8, u8, u8),
    focused: bool,
    major: bool,
    breath: f32,
    sf: f32,
) {
    // 1. Soft colored nebula corona.
    let corona_r = (r * if focused { 5.2 } else { 3.9 } * (0.94 + 0.08 * breath)).max(11.0 * sf);
    draw_radial_glow(
        panel,
        clip,
        cx,
        cy,
        corona_r,
        rgb,
        (if focused {
            0.44
        } else if major {
            0.30
        } else {
            0.22
        }) * breath,
    );

    // 2. Crisp 4-point optical diffraction spikes (plus delicate diagonal rays on major stars).
    let spike_len =
        (r * if focused {
            3.1
        } else if major {
            2.5
        } else {
            1.9
        } * (0.90 + 0.14 * breath))
            .max(5.0 * sf);
    let spike_steps = spike_len.ceil() as i32;
    let inv = 1.0 / spike_steps.max(1) as f32;
    let ix = cx.round() as i32;
    let iy = cy.round() as i32;
    let spike_rgb = (u32::from(rgb.0.saturating_add(45)) << 16)
        | (u32::from(rgb.1.saturating_add(45)) << 8)
        | u32::from(rgb.2.saturating_add(45));
    let rgb_u = (u32::from(rgb.0) << 16) | (u32::from(rgb.1) << 8) | u32::from(rgb.2);
    let spike_scale = if focused { 0.95 * 235.0 } else { 0.72 * 235.0 };
    let diag_scale = if focused { 0.95 * 145.0 } else { 0.72 * 145.0 };
    let diag_max = (spike_steps * 6 / 10).max(2);
    for d in 1..=spike_steps {
        let t = 1.0 - d as f32 * inv;
        let t2 = t * t;
        let col = (((t2 * spike_scale) as u32) << 24) | spike_rgb;
        blend_pixel(panel, ix - d, iy, clip, col);
        blend_pixel(panel, ix + d, iy, clip, col);
        blend_pixel(panel, ix, iy - d, clip, col);
        blend_pixel(panel, ix, iy + d, clip, col);
        if major && d <= diag_max {
            let diag_col = (((t2 * diag_scale) as u32) << 24) | rgb_u;
            blend_pixel(panel, ix - d, iy - d, clip, diag_col);
            blend_pixel(panel, ix + d, iy - d, clip, diag_col);
            blend_pixel(panel, ix - d, iy + d, clip, diag_col);
            blend_pixel(panel, ix + d, iy + d, clip, diag_col);
        }
    }

    // 3. Luminous colored star disc + incandescent ivory-white core (squared distance fast-path).
    let disc_r = r.max(2.0 * sf);
    let core_r = (disc_r * 0.56).max(1.1 * sf);
    let outer_r = disc_r + 0.8;
    let core_r2 = core_r * core_r;
    let outer_r2 = outer_r * outer_r;
    let inv_rim = 1.0 / (outer_r - core_r).max(0.001);
    let rad = outer_r.ceil() as i32;
    let x0 = (ix - rad).max(clip.x0).max(0);
    let x1 = (ix + rad).min(clip.x1 - 1).min(panel.width as i32 - 1);
    let y0 = (iy - rad).max(clip.y0).max(0);
    let y1 = (iy + rad).min(clip.y1 - 1).min(panel.height as i32 - 1);
    let stride = panel.width as usize;
    for py in y0..=y1 {
        let dy = py as f32 - cy;
        let dy2 = dy * dy;
        let row_base = (py as usize) * stride;
        for px in x0..=x1 {
            let dx = px as f32 - cx;
            let d2 = dx * dx + dy2;
            if d2 <= core_r2 {
                panel.pixels[row_base + px as usize] = 0xFFFF_FAEC;
            } else if d2 < outer_r2 {
                let w = ((outer_r - d2.sqrt()) * inv_rim).clamp(0.0, 1.0);
                let a = (w * 245.0) as u32;
                if a >= 8 {
                    let idx = row_base + px as usize;
                    panel.pixels[idx] = blend_word(panel.pixels[idx], (a << 24) | rgb_u);
                }
            }
        }
    }

    // 4. Crisp orbital ring when selected, hovered, previewed, or AI-touched (rotation recurrence).
    if focused {
        let ring_r = (disc_r * 1.9 + 2.5 * sf).max(6.0 * sf);
        let segs = 28usize;
        let step_ang = std::f32::consts::TAU / segs as f32;
        let (ds, dc) = step_ang.sin_cos();
        let mut rx = ring_r;
        let mut ry = 0.0f32;
        let ring_col = 0xCC00_0000 | rgb_u;
        for _ in 0..segs {
            blend_pixel(
                panel,
                (cx + rx).round() as i32,
                (cy + ry).round() as i32,
                clip,
                ring_col,
            );
            let nx = rx * dc - ry * ds;
            let ny = rx * ds + ry * dc;
            rx = nx;
            ry = ny;
        }
    }
}

fn draw_radial_glow(
    panel: &mut hud::Panel,
    clip: ClipRect,
    cx: f32,
    cy: f32,
    radius: f32,
    rgb: (u8, u8, u8),
    intensity: f32,
) {
    let step = if radius > 160.0 {
        4
    } else if radius > 64.0 {
        2
    } else {
        1
    };
    draw_radial_glow_step(panel, clip, cx, cy, radius, rgb, intensity, step);
}

#[allow(clippy::too_many_arguments)]
fn draw_radial_glow_step(
    panel: &mut hud::Panel,
    clip: ClipRect,
    cx: f32,
    cy: f32,
    radius: f32,
    rgb: (u8, u8, u8),
    intensity: f32,
    step: i32,
) {
    if radius <= 2.0 || intensity <= 0.005 || panel.width == 0 || panel.height == 0 {
        return;
    }
    let pw = panel.width as i32;
    let ph = panel.height as i32;
    let x_min = clip.x0.max(0);
    let y_min = clip.y0.max(0);
    let x_max = clip.x1.min(pw);
    let y_max = clip.y1.min(ph);
    let y0 = ((cy - radius).floor() as i32).max(y_min);
    let y1 = ((cy + radius).ceil() as i32).min(y_max);
    let x0_all = ((cx - radius).floor() as i32).max(x_min);
    let x1_all = ((cx + radius).ceil() as i32).min(x_max);
    if x0_all >= x1_all || y0 >= y1 {
        return;
    }
    let r2 = radius * radius;
    let inv_r2 = 1.0 / r2;
    let br = f32::from(rgb.0) * intensity;
    let bg = f32::from(rgb.1) * intensity;
    let bb = f32::from(rgb.2) * intensity;
    let stride = panel.width as usize;
    let step = step.max(1);
    let half_step = (step as f32) * 0.5;

    let mut y = y0;
    while y < y1 {
        let dy = y as f32 + half_step - cy;
        let dy2 = dy * dy;
        let rem = r2 - dy2;
        if rem <= 0.0 {
            y += step;
            continue;
        }
        let chord = rem.sqrt();
        let rx0 = ((cx - chord).floor() as i32).max(x0_all);
        let rx1 = ((cx + chord).ceil() as i32).min(x1_all);
        if rx0 >= rx1 {
            y += step;
            continue;
        }
        if step == 1 {
            let row = &mut panel.pixels[(y as usize) * stride..];
            for x in rx0..rx1 {
                let dx = x as f32 + 0.5 - cx;
                let t = 1.0 - (dx * dx + dy2) * inv_r2;
                if t > 0.0 {
                    let w = t * t;
                    let sr = (br * w) as u32;
                    let sg = (bg * w) as u32;
                    let sb = (bb * w) as u32;
                    if (sr | sg | sb) != 0 {
                        let ux = x as usize;
                        row[ux] = screen_add_word(row[ux], sr.min(255), sg.min(255), sb.min(255));
                    }
                }
            }
        } else {
            let y_end = (y + step).min(y1);
            let mut x = rx0;
            while x < rx1 {
                let dx = x as f32 + half_step - cx;
                let t = 1.0 - (dx * dx + dy2) * inv_r2;
                if t > 0.0 {
                    let w = t * t;
                    let sr = (br * w) as u32;
                    let sg = (bg * w) as u32;
                    let sb = (bb * w) as u32;
                    if (sr | sg | sb) != 0 {
                        let sr = sr.min(255);
                        let sg = sg.min(255);
                        let sb = sb.min(255);
                        let x_end = (x + step).min(rx1);
                        for by in y..y_end {
                            let row = &mut panel.pixels[(by as usize) * stride..];
                            for bx in x..x_end {
                                let ux = bx as usize;
                                row[ux] = screen_add_word(row[ux], sr, sg, sb);
                            }
                        }
                    }
                }
                x += step;
            }
        }
        y += step;
    }
}

fn fill_clipped_rect(
    panel: &mut hud::Panel,
    clip: ClipRect,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    col: u32,
) {
    let cx0 = x0.max(clip.x0);
    let cy0 = y0.max(clip.y0);
    let cx1 = x1.min(clip.x1);
    let cy1 = y1.min(clip.y1);
    if cx0 >= cx1 || cy0 >= cy1 {
        return;
    }
    hud::fill_rect_argb(
        panel,
        cx0 as u32,
        cy0 as u32,
        (cx1 - cx0) as u32,
        (cy1 - cy0) as u32,
        col,
    );
}

#[allow(clippy::too_many_arguments)]
fn stroke_clipped_rect(
    panel: &mut hud::Panel,
    clip: ClipRect,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    t: i32,
    col: u32,
) {
    let t = t.max(1);
    fill_clipped_rect(panel, clip, x0, y0, x1, y0 + t, col);
    fill_clipped_rect(panel, clip, x0, y1 - t, x1, y1, col);
    fill_clipped_rect(panel, clip, x0, y0, x0 + t, y1, col);
    fill_clipped_rect(panel, clip, x1 - t, y0, x1, y1, col);
}

fn draw_aa_segment(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    col: u32,
    thickness: f32,
) {
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let len2 = dx * dx + dy * dy;
    if len2 < 0.0625 || panel.width == 0 || panel.height == 0 {
        return;
    }
    let half = (thickness * 0.5).max(0.5);
    let outer = half + 0.65;
    let x_min = clip.x0.max(0);
    let y_min = clip.y0.max(0);
    let x_max = clip.x1.min(panel.width as i32);
    let y_max = clip.y1.min(panel.height as i32);
    let bx0 = ((p0.0.min(p1.0) - outer).floor() as i32).max(x_min);
    let bx1 = ((p0.0.max(p1.0) + outer).ceil() as i32).min(x_max - 1);
    let by0 = ((p0.1.min(p1.1) - outer).floor() as i32).max(y_min);
    let by1 = ((p0.1.max(p1.1) + outer).ceil() as i32).min(y_max - 1);
    if bx0 > bx1 || by0 > by1 {
        return;
    }

    let base_a_u = col >> 24;
    if base_a_u < 6 {
        return;
    }
    let base_a = base_a_u as f32;
    let rgb = col & 0x00FF_FFFF;
    let inner = (half - 0.55).max(0.0);
    let outer2 = outer * outer;
    let inner2 = inner * inner;
    let inv_aa = 1.0 / (outer - inner).max(0.001);
    let inv_len2 = 1.0 / len2;
    let stride = panel.width as usize;

    // Scan once per pixel along the segment's major axis (zero overdraw, zero `hypot`).
    if dx.abs() >= dy.abs() {
        let (ax, ay, bx, by) = if p0.0 <= p1.0 {
            (p0.0, p0.1, p1.0, p1.1)
        } else {
            (p1.0, p1.1, p0.0, p0.1)
        };
        let sdx = bx - ax;
        let slope = if sdx > 1e-4 { (by - ay) / sdx } else { 0.0 };
        let span = (outer * (1.0 + slope * slope).sqrt()).ceil() as i32;
        for ix in bx0..=bx1 {
            let fxp = ix as f32 + 0.5;
            let yc = ay + (fxp - ax).clamp(0.0, sdx) * slope;
            let y_lo = (yc.floor() as i32 - span).max(by0);
            let y_hi = (yc.ceil() as i32 + span).min(by1);
            let px = fxp - p0.0;
            let px_dx = px * dx;
            for iy in y_lo..=y_hi {
                let py = iy as f32 + 0.5 - p0.1;
                let proj = ((px_dx + py * dy) * inv_len2).clamp(0.0, 1.0);
                let rx = px - dx * proj;
                let ry = py - dy * proj;
                let d2 = rx * rx + ry * ry;
                if d2 >= outer2 {
                    continue;
                }
                let a = if d2 <= inner2 {
                    base_a_u
                } else {
                    (((outer - d2.sqrt()) * inv_aa) * base_a) as u32
                };
                if a >= 6 {
                    let idx = (iy as usize) * stride + (ix as usize);
                    panel.pixels[idx] = blend_word(panel.pixels[idx], (a << 24) | rgb);
                }
            }
        }
    } else {
        let (ax, ay, bx, by) = if p0.1 <= p1.1 {
            (p0.0, p0.1, p1.0, p1.1)
        } else {
            (p1.0, p1.1, p0.0, p0.1)
        };
        let sdy = by - ay;
        let inv_slope = if sdy > 1e-4 { (bx - ax) / sdy } else { 0.0 };
        let span = (outer * (1.0 + inv_slope * inv_slope).sqrt()).ceil() as i32;
        for iy in by0..=by1 {
            let fyp = iy as f32 + 0.5;
            let xc = ax + (fyp - ay).clamp(0.0, sdy) * inv_slope;
            let x_lo = (xc.floor() as i32 - span).max(bx0);
            let x_hi = (xc.ceil() as i32 + span).min(bx1);
            let py = fyp - p0.1;
            let py_dy = py * dy;
            let row_base = (iy as usize) * stride;
            for ix in x_lo..=x_hi {
                let px = ix as f32 + 0.5 - p0.0;
                let proj = ((px * dx + py_dy) * inv_len2).clamp(0.0, 1.0);
                let rx = px - dx * proj;
                let ry = py - dy * proj;
                let d2 = rx * rx + ry * ry;
                if d2 >= outer2 {
                    continue;
                }
                let a = if d2 <= inner2 {
                    base_a_u
                } else {
                    (((outer - d2.sqrt()) * inv_aa) * base_a) as u32
                };
                if a >= 6 {
                    let idx = row_base + (ix as usize);
                    panel.pixels[idx] = blend_word(panel.pixels[idx], (a << 24) | rgb);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accum_nebula_glow(
    acc: &mut [[u8; 3]],
    nw: usize,
    nh: usize,
    div: u32,
    cx: f32,
    cy: f32,
    radius: f32,
    rgb: (u8, u8, u8),
    intensity: f32,
) {
    if radius <= 2.0 || intensity <= 0.004 || nw == 0 || nh == 0 {
        return;
    }
    let inv_div = 1.0 / div as f32;
    let gcx = cx * inv_div;
    let gcy = cy * inv_div;
    let gr = radius * inv_div;
    let r2 = gr * gr;
    let inv_r2 = 1.0 / r2.max(1e-4);
    let y0 = ((gcy - gr).floor() as i32).max(0) as usize;
    let y1 = ((gcy + gr).ceil() as i32 + 1).min(nh as i32).max(0) as usize;
    let x0_all = ((gcx - gr).floor() as i32).max(0) as usize;
    let x1_all = ((gcx + gr).ceil() as i32 + 1).min(nw as i32).max(0) as usize;
    if x0_all >= x1_all || y0 >= y1 {
        return;
    }
    let br = f32::from(rgb.0) * intensity;
    let bg = f32::from(rgb.1) * intensity;
    let bb = f32::from(rgb.2) * intensity;
    for gy in y0..y1 {
        let dy = gy as f32 - gcy;
        let dy2 = dy * dy;
        let rem = r2 - dy2;
        if rem <= 0.0 {
            continue;
        }
        let chord = rem.sqrt();
        let rx0 = ((gcx - chord).floor() as i32).max(x0_all as i32) as usize;
        let rx1 = ((gcx + chord).ceil() as i32 + 1).min(x1_all as i32) as usize;
        let row = &mut acc[gy * nw..gy * nw + nw];
        for (gx, slot) in row.iter_mut().enumerate().take(rx1).skip(rx0) {
            let dx = gx as f32 - gcx;
            let t = 1.0 - (dx * dx + dy2) * inv_r2;
            if t > 0.0 {
                let w = t * t;
                let sr = (br * w) as u32;
                let sg = (bg * w) as u32;
                let sb = (bb * w) as u32;
                if (sr | sg | sb) != 0 {
                    let dr = u32::from(slot[0]);
                    let dg = u32::from(slot[1]);
                    let db = u32::from(slot[2]);
                    slot[0] = (dr + div255(sr.min(255) * (255 - dr))).min(255) as u8;
                    slot[1] = (dg + div255(sg.min(255) * (255 - dg))).min(255) as u8;
                    slot[2] = (db + div255(sb.min(255) * (255 - db))).min(255) as u8;
                }
            }
        }
    }
}

fn composite_nebula_backdrop(
    panel: &mut hud::Panel,
    vw: u32,
    vh: u32,
    bg: u32,
    acc: &[[u8; 3]],
    nw: usize,
    div: u32,
) {
    let len = (vw as usize).saturating_mul(vh as usize);
    panel.width = vw;
    panel.height = vh;
    panel.centered = false;
    panel.origin = None;
    panel.pixels.resize(len, bg);

    let bg_a = bg & 0xFF00_0000;
    let bg_r = (bg >> 16) & 0xFF;
    let bg_g = (bg >> 8) & 0xFF;
    let bg_b = bg & 0xFF;
    let inv_bg_r = 255 - bg_r;
    let inv_bg_g = 255 - bg_g;
    let inv_bg_b = 255 - bg_b;

    let stride = vw as usize;
    let div_us = div as usize;
    let shift = if div == 4 { 4u32 } else { 2u32 };
    let cells_x = (vw as usize).div_ceil(div_us);
    let cells_y = (vh as usize).div_ceil(div_us);

    for gy in 0..cells_y {
        let y0 = gy * div_us;
        let y1 = (y0 + div_us).min(vh as usize);
        let row0 = gy * nw;
        let row1 = (gy + 1) * nw;
        for gx in 0..cells_x {
            let x0 = gx * div_us;
            let x1 = (x0 + div_us).min(vw as usize);
            let c00 = acc[row0 + gx];
            let c10 = acc[row0 + gx + 1];
            let c01 = acc[row1 + gx];
            let c11 = acc[row1 + gx + 1];

            // Fast-path pure deep-space tiles with zero glow.
            if (c00[0]
                | c00[1]
                | c00[2]
                | c10[0]
                | c10[1]
                | c10[2]
                | c01[0]
                | c01[1]
                | c01[2]
                | c11[0]
                | c11[1]
                | c11[2])
                == 0
            {
                for py in y0..y1 {
                    let base = py * stride;
                    panel.pixels[base + x0..base + x1].fill(bg);
                }
                continue;
            }

            for (ly, py) in (y0..y1).enumerate() {
                let wy1 = ly as u32;
                let wy0 = div - wy1;
                let base = py * stride;
                let dst_row = &mut panel.pixels[base + x0..base + x1];
                for (lx, dst_px) in dst_row.iter_mut().enumerate() {
                    let wx1 = lx as u32;
                    let wx0 = div - wx1;
                    let w00 = wx0 * wy0;
                    let w10 = wx1 * wy0;
                    let w01 = wx0 * wy1;
                    let w11 = wx1 * wy1;
                    let sr = (u32::from(c00[0]) * w00
                        + u32::from(c10[0]) * w10
                        + u32::from(c01[0]) * w01
                        + u32::from(c11[0]) * w11)
                        >> shift;
                    let sg = (u32::from(c00[1]) * w00
                        + u32::from(c10[1]) * w10
                        + u32::from(c01[1]) * w01
                        + u32::from(c11[1]) * w11)
                        >> shift;
                    let sb = (u32::from(c00[2]) * w00
                        + u32::from(c10[2]) * w10
                        + u32::from(c01[2]) * w01
                        + u32::from(c11[2]) * w11)
                        >> shift;
                    let r = bg_r + div255(sr * inv_bg_r);
                    let g = bg_g + div255(sg * inv_bg_g);
                    let b = bg_b + div255(sb * inv_bg_b);
                    *dst_px = bg_a | (r << 16) | (g << 8) | b;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_comet_bead(
    panel: &mut hud::Panel,
    clip: ClipRect,
    x: f32,
    y: f32,
    rgb: (u8, u8, u8),
    intensity: f32,
    head: bool,
    sf: f32,
) {
    let ix = x.round() as i32;
    let iy = y.round() as i32;
    if ix < clip.x0 - 8 || ix > clip.x1 + 8 || iy < clip.y0 - 8 || iy > clip.y1 + 8 {
        return;
    }
    if head {
        draw_radial_glow_step(
            panel,
            clip,
            x,
            y,
            (4.8 * sf).max(3.5),
            rgb,
            (0.62 * intensity).min(0.85),
            1,
        );
        let core_a = (intensity.clamp(0.0, 1.0) * 255.0) as u32;
        let core = (core_a << 24) | 0x00FF_FAEC;
        blend_pixel(panel, ix, iy, clip, core);
        if sf >= 1.5 {
            blend_pixel(panel, ix + 1, iy, clip, core);
            blend_pixel(panel, ix, iy + 1, clip, core);
            blend_pixel(panel, ix + 1, iy + 1, clip, core);
        }
    } else {
        let a = (intensity.clamp(0.0, 1.0) * 210.0) as u32;
        if a < 8 {
            return;
        }
        let col = (a << 24) | (u32::from(rgb.0) << 16) | (u32::from(rgb.1) << 8) | u32::from(rgb.2);
        blend_pixel(panel, ix, iy, clip, col);
        if sf >= 1.5 {
            let soft = ((a / 2) << 24) | (col & 0x00FF_FFFF);
            blend_pixel(panel, ix + 1, iy, clip, soft);
            blend_pixel(panel, ix, iy + 1, clip, soft);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_quad_pulse(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    head_t: f32,
    rgb: (u8, u8, u8),
    bright: f32,
    sf: f32,
) {
    let trail_len = 0.16f32;
    let samples = 7usize;
    for k in 0..samples {
        let frac = k as f32 / (samples - 1) as f32;
        let t = head_t - (1.0 - frac) * trail_len;
        if !(0.0..=1.0).contains(&t) {
            continue;
        }
        let u = 1.0 - t;
        let x = u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0;
        let y = u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1;
        let edge_fade = (t * 8.0).min(1.0) * ((1.0 - t) * 8.0).min(1.0);
        let intensity = bright * frac * frac * edge_fade;
        draw_comet_bead(panel, clip, x, y, rgb, intensity, k + 1 == samples, sf);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_cubic_pulse(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    head_t: f32,
    rgb: (u8, u8, u8),
    bright: f32,
    sf: f32,
) {
    let trail_len = 0.16f32;
    let samples = 7usize;
    for k in 0..samples {
        let frac = k as f32 / (samples - 1) as f32;
        let t = head_t - (1.0 - frac) * trail_len;
        if !(0.0..=1.0).contains(&t) {
            continue;
        }
        let u = 1.0 - t;
        let u2 = u * u;
        let t2 = t * t;
        let x = u2 * u * p0.0 + 3.0 * u2 * t * p1.0 + 3.0 * u * t2 * p2.0 + t2 * t * p3.0;
        let y = u2 * u * p0.1 + 3.0 * u2 * t * p1.1 + 3.0 * u * t2 * p2.1 + t2 * t * p3.1;
        let edge_fade = (t * 8.0).min(1.0) * ((1.0 - t) * 8.0).min(1.0);
        let intensity = bright * frac * frac * edge_fade;
        draw_comet_bead(panel, clip, x, y, rgb, intensity, k + 1 == samples, sf);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_quad_bezier(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    col: u32,
    thickness: f32,
    dashed: bool,
) {
    if !quad_intersects_clip(p0, p1, p2, clip, thickness + 2.0) {
        return;
    }
    let approx =
        ((p1.0 - p0.0).abs() + (p1.1 - p0.1).abs()) + ((p2.0 - p1.0).abs() + (p2.1 - p1.1).abs());
    let segs = ((approx / 22.0).ceil() as usize).clamp(6, 20);
    let inv = 1.0 / segs as f32;
    let mut prev = p0;
    for i in 1..=segs {
        let t = i as f32 * inv;
        let u = 1.0 - t;
        let x = u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0;
        let y = u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1;
        if !dashed || (i % 3 != 0) {
            draw_aa_segment(panel, clip, prev, (x, y), col, thickness);
        }
        prev = (x, y);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_cubic_bezier(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    col: u32,
    thickness: f32,
    dashed: bool,
) {
    if !cubic_intersects_clip(p0, p1, p2, p3, clip, thickness + 2.0) {
        return;
    }
    let approx = ((p1.0 - p0.0).abs() + (p1.1 - p0.1).abs())
        + ((p2.0 - p1.0).abs() + (p2.1 - p1.1).abs())
        + ((p3.0 - p2.0).abs() + (p3.1 - p2.1).abs());
    let segs = ((approx / 22.0).ceil() as usize).clamp(8, 22);
    let inv = 1.0 / segs as f32;
    let mut prev = p0;
    for i in 1..=segs {
        let t = i as f32 * inv;
        let u = 1.0 - t;
        let u2 = u * u;
        let t2 = t * t;
        let x = u2 * u * p0.0 + 3.0 * u2 * t * p1.0 + 3.0 * u * t2 * p2.0 + t2 * t * p3.0;
        let y = u2 * u * p0.1 + 3.0 * u2 * t * p1.1 + 3.0 * u * t2 * p2.1 + t2 * t * p3.1;
        if !dashed || (i % 3 != 0) {
            draw_aa_segment(panel, clip, prev, (x, y), col, thickness);
        }
        prev = (x, y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Arc;

    fn make_graph_session() -> Session {
        use entelechy_session::Store;
        let mem = Arc::new(entelechy_session::Memory::default());
        let root = PathBuf::from("/virtual/graph_canvas_test/scene.esn");
        let kern = PathBuf::from("/virtual/graph_canvas_test/kernels/sim.ent");
        mem.write(
            &kern,
            b"kernel gc.init@1 {\n\
              requires { field.write; }\n\
              output result: Image;\n\
              compute { return vec4(0.1, 0.2, 0.3, 1.0); }\n\
            }\n\
            kernel gc.sim@1 {\n\
              requires { field.read; field.write; }\n\
              input prev: Image;\n\
              param gain: Float = 1.0;\n\
              param damp: Float = 0.95;\n\
              output result: Image;\n\
              compute { return sample(prev) * gain * damp; }\n\
            }\n",
        )
        .unwrap();
        mem.write(
            &root,
            b"use \"kernels/sim.ent\";\n\
              param gain: Float = 1.5;\n\
              param side: Int = 8;\n\
              node init: gc.init@1 { domain = vec2(side, side); }\n\
              node sim: gc.sim@1 { prev <~ sim.result from init.result; gain = gain; domain = vec2(side, side); }\n\
              output result <- sim.result;\n",
        )
        .unwrap();
        let built = Session::build(
            "cpu",
            entelechy_session::Limits::default(),
            entelechy_session::Wait::blocking(),
        )
        .unwrap();
        let mut session = Session::open_in(mem, &root, None, built.runtime);
        let events = session.sync();
        assert!(
            session.graph().is_some(),
            "graph test scene failed: {:?} ({events:?})",
            session.why_no_scene()
        );
        session
    }

    #[test]
    fn lays_out_all_three_visual_modes_and_extracts_houdini_node_params() {
        let session = make_graph_session();
        let mut canvas = GraphCanvas::default();
        let mut panel = hud::Panel {
            width: 360,
            height: 240,
            pixels: vec![0xFF00_0000; 360 * 240],
            centered: false,
            origin: Some((0, 0)),
        };

        for mode in GraphLayoutMode::ALL {
            canvas.set_mode(mode);
            canvas.render_into(
                &mut panel,
                &session,
                0,
                0,
                360,
                240,
                1,
                Some("sim"),
                &[("sim".into(), 0.42)],
                1.25,
            );
            assert!(
                canvas.items().len() >= 3,
                "mode {mode:?} should render init, sim, and out:result"
            );
            assert!(
                canvas.edges().iter().any(|e| e.state),
                "mode {mode:?} should carry `<~` state edge"
            );
        }

        // Houdini node inspection extracts both `node.params` (`gain`) AND `node.domain` (`side`)
        // plus the unbound kernel manifest default (`damp`).
        let detail = canvas
            .inspect_node(&session, "sim", &[("sim".into(), 0.42)])
            .expect("sim node detail");
        assert!(detail.graph_params.contains(&"gain".to_owned()));
        assert!(detail.graph_params.contains(&"side".to_owned()));
        assert!(detail.literal_params.iter().any(|(k, _)| k == "damp"));
        assert_eq!(detail.gpu_ms, Some(0.42));
        assert!(detail.is_state_holder);

        // Hit-testing a rendered node card finds it, and pan/zoom stay finite.
        let hit = canvas.hits.first().cloned().expect("rendered node hit");
        let found = canvas.hit_test_node(hit.rect.0 + 2, hit.rect.1 + 2);
        assert_eq!(found.map(|h| h.id.as_str()), Some(hit.id.as_str()));
        canvas.pan_by(24.0, -16.0, 1);
        canvas.zoom_at(180.0, 120.0, 1.0, 1);
        // Verify bottom-to-top Seed ordering: input/init sits lower (larger Y) than out:result.
        canvas.set_mode(GraphLayoutMode::Seed);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[],
            1.5,
        );
        let init_y = canvas
            .items()
            .iter()
            .find(|i| i.id == "init")
            .expect("init node")
            .y;
        let out_y = canvas
            .items()
            .iter()
            .find(|i| i.id == "out:result")
            .expect("out:result node")
            .y;
        assert!(
            init_y > out_y,
            "Seed mode should rise bottom-to-top (init.y={init_y} > out.y={out_y})"
        );
        assert_eq!(GraphLayoutMode::parse("seed"), Some(GraphLayoutMode::Seed));
        assert_eq!(GraphLayoutMode::parse("up"), Some(GraphLayoutMode::Seed));
        assert_eq!(GraphLayoutMode::parse("rise"), Some(GraphLayoutMode::Seed));
        assert_eq!(
            GraphLayoutMode::parse("houdini"),
            Some(GraphLayoutMode::Seed)
        );

        // Zooming far out in Nebula mode transitions nodes into celestial stars while keeping hits clickable.
        canvas.set_mode(GraphLayoutMode::Nebula);
        for _ in 0..8 {
            canvas.zoom_at(180.0, 120.0, -1.0, 1);
        }
        assert!(canvas.zoom < 0.56);
        canvas.render_into(
            &mut panel,
            &session,
            0,
            0,
            360,
            240,
            1,
            Some("sim"),
            &[],
            2.5,
        );
        assert!(
            canvas.hits.len() >= 3,
            "celestial star LOD should keep generous clickable hit rects for every star"
        );
    }
}
