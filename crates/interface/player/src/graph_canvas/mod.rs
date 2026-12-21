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

mod layout;
mod raster;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use entelechy_graph::{Binding, Graph, ParamValue, Source};
use entelechy_session::Session;
use entelechy_session::play::{PreviewKind, hud};

use crate::theme::InspectorTheme;
use layout::{
    collect_node_graph_params, compute_positions, edge_phase, fnv1a_step, short_kernel_name,
    str_phase, subgraph_prefix,
};
use raster::{
    ClipRect, accum_nebula_glow, blend_pixel, composite_nebula_backdrop, cubic_intersects_clip,
    draw_celestial_star, draw_cubic_bezier, draw_cubic_pulse, draw_quad_bezier, draw_quad_pulse,
    draw_radial_glow, draw_radial_glow_step, fill_clipped_rect, quad_intersects_clip,
    stroke_clipped_rect,
};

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

pub(super) const CARD_H: f32 = 34.0;
const AI_NODE_FLASH: Duration = Duration::from_millis(2400);
const MAX_AMBIENT_PULSES: usize = 42;
const MAX_AMBIENT_TWINKLES: usize = 28;

#[derive(Clone, Debug, PartialEq, Eq)]
struct StaticLayerKey {
    vw: u32,
    vh: u32,
    scale: u32,
    mode: GraphLayoutMode,
    theme: InspectorTheme,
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
    theme: InspectorTheme,
}

/// Stateful interactive 4-mode visual Node Graph canvas owned by [`crate::inspector::Inspector`].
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
    /// Active visual layout mode (`Nebula`, `Ring`, `Flow`, or `Seed`).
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

    /// Current camera world-space center `(cam_x, cam_y)`.
    pub fn camera_center(&self) -> (f32, f32) {
        (self.cam_x, self.cam_y)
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

    /// Renders the interactive 4-mode Node Graph into panel-local viewport `(vx, vy, vw, vh)`.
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
        theme: InspectorTheme,
    ) {
        self.viewport = (vx, vy, vw, vh);
        self.hits.clear();
        if vw < 24 * s || vh < 24 * s {
            self.static_cache.key = None;
            return;
        }
        self.sync_layout(session);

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
            theme,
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
            self.rebuild_static_layer(vw, vh, s, preview_node, gpu_timings, now, theme, key);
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
        let pal = self.static_cache.theme.palette();
        self.blit_static_layer(panel, vx, vy);
        self.render_dynamic_layer(panel, vx, vy, vw, vh, s, time_s);
        hud::stroke_rect_argb(panel, vx, vy, vw, vh, s, pal.border_subtle);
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
        theme: InspectorTheme,
        key: StaticLayerKey,
    ) {
        let pal = theme.palette();
        let active_ai_kernels: HashSet<&str> = self
            .ai_kernel_flash
            .iter()
            .filter(|(_, at)| now.duration_since(**at) < AI_NODE_FLASH)
            .map(|(k, _)| k.as_str())
            .collect();
        let bg = match self.mode {
            GraphLayoutMode::Flow | GraphLayoutMode::Seed => pal.flow_bg,
            GraphLayoutMode::Nebula | GraphLayoutMode::Ring => pal.cosmos_bg,
        };
        self.static_cache.local_hits.clear();
        self.static_cache.pulses.clear();
        self.static_cache.twinkles.clear();
        self.static_cache.tooltips.clear();
        self.static_cache.core_glow = None;
        self.static_cache.scale = s;
        self.static_cache.theme = theme;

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
                            blend_pixel(panel, ix, gy as i32, clip, pal.grid_dot);
                            gy += step;
                        }
                        gx += step;
                    }
                }
            }
            GraphLayoutMode::Nebula | GraphLayoutMode::Ring => {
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
                    pal.core_rgb1,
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
                    pal.core_rgb2,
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
                        pal.wisp_accent
                    } else {
                        match it.kind {
                            GraphNodeKind::Input => pal.wisp_input,
                            GraphNodeKind::Output => pal.wisp_output,
                            GraphNodeKind::Subgraph => pal.wisp_accent,
                            GraphNodeKind::Node if it.is_image => pal.wisp_image,
                            GraphNodeKind::Node => pal.wisp_normal,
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
                            let halo = pal.star_halo_col;
                            blend_pixel(panel, sx - 1, sy, clip, halo);
                            blend_pixel(panel, sx + 1, sy, clip, halo);
                            blend_pixel(panel, sx, sy - 1, clip, halo);
                            blend_pixel(panel, sx, sy + 1, clip, halo);
                            blend_pixel(panel, sx, sy, clip, 0xD200_0000 | pal.star_bg_rgb);
                        } else {
                            let alpha = ((0.18 + u * 0.42) * 255.0) as u32;
                            blend_pixel(panel, sx, sy, clip, (alpha << 24) | pal.star_bg_rgb);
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
                pal.muted,
            );
            self.static_cache.text_scale = s;
            self.static_cache.key = Some(key);
            return;
        }

        let focus_id = self.selected.as_deref().or(self.hovered.as_deref());
        let star_lod = matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring)
            && self.zoom < 0.56;
        let dense_edges = self.edges.len() > 60;
        let ambient_pulse_stride = (self.edges.len() / MAX_AMBIENT_PULSES).max(1);

        // 2. Anti-aliased Bezier edges + cache visible edge curves for 24 Hz living pulses.
        for (edge_idx, e) in self.edges.iter().enumerate() {
            let (Some(a), Some(b)) = (self.items.get(e.from_idx), self.items.get(e.to_idx)) else {
                continue;
            };
            let is_in = focus_id == Some(e.to.as_str());
            let is_out = focus_id == Some(e.from.as_str());
            let is_connected = is_in || is_out;
            let ai_edge = (!a.kernel.is_empty() && active_ai_kernels.contains(a.kernel.as_str()))
                || (!b.kernel.is_empty() && active_ai_kernels.contains(b.kernel.as_str()));
            let hero_edge = is_connected || e.state || ai_edge;

            let col = if e.state {
                if is_connected || focus_id.is_none() {
                    pal.wire_state
                } else {
                    pal.wire_state_dim
                }
            } else if ai_edge {
                pal.wire_ai
            } else if is_in {
                pal.wire_in
            } else if is_out {
                pal.wire_out
            } else if focus_id.is_some() {
                pal.wire_dim
            } else {
                pal.wire_normal
            };

            let thickness = if hero_edge || e.count > 1 {
                (1.4 * sf).max(1.0)
            } else {
                (1.0 * sf).max(1.0)
            };
            // On large 60-200+ node games (or zoomed-out Star-LOD), render ambient wires via
            // zero-sqrt Xiaolin-Wu fast lines so panning stays <2ms while hero wires keep full polish.
            let fast_wire = (dense_edges || star_lod) && !hero_edge;

            let pulse_rgb = if e.state {
                pal.pulse_state
            } else if ai_edge {
                pal.pulse_ai
            } else if is_in {
                pal.pulse_in
            } else if is_out {
                pal.pulse_out
            } else {
                pal.pulse_normal
            };
            let show_pulse =
                hero_edge || (focus_id.is_none() && edge_idx % ambient_pulse_stride == 0);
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
                    draw_cubic_bezier(panel, clip, p0, c1, c2, p3, col, thickness, true, false);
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
                            fast_wire,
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
                            fast_wire,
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
                            fast_wire,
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
                            fast_wire,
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
        let twinkle_stride = (self.items.len() / MAX_AMBIENT_TWINKLES).max(1);

        for (item_idx, it) in self.items.iter().enumerate() {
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
                pal.accent
            } else if is_pv {
                pal.ok
            } else {
                match it.kind {
                    GraphNodeKind::Input => pal.node_input,
                    GraphNodeKind::Output => pal.node_output,
                    GraphNodeKind::Subgraph => pal.accent,
                    GraphNodeKind::Node => pal.node_normal,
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
                if focused || major || item_idx % twinkle_stride == 0 {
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
                }

                if is_hov || is_sel || is_ai {
                    let lbl_col = if is_sel || is_ai {
                        pal.accent
                    } else {
                        pal.ivory
                    };
                    let border_col = if is_sel || is_ai {
                        pal.accent
                    } else if is_pv {
                        pal.ok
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
                pal.graph_card_sel
            } else if is_hov {
                pal.graph_card_hover
            } else {
                pal.graph_card_fill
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
                    pal.wisp_image
                } else {
                    pal.wisp_accent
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
                if is_sel || is_pv || is_ai || item_idx % twinkle_stride == 0 {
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

            // Tiny status indicator pips on top-right corner (pv = ok, state <~ = accent).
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
                    pal.ok,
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
                    pal.accent,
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
                    (pal.ok & 0x00FF_FFFF) | 0x9900_0000,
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
                    pal.accent
                } else if is_pv || is_hov {
                    pal.ivory
                } else {
                    pal.text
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
                    let sub_col = if is_pv { pal.ok } else { pal.muted };
                    if let Some((_, ms)) = gpu_timings.iter().find(|(n, _)| n == &it.id) {
                        let sub_txt = format!("{:.2}ms · {}", ms, it.sub);
                        hud::draw_text_argb(
                            panel,
                            &sub_txt,
                            tx,
                            ty2_i as u32,
                            text_scale,
                            avail_cols,
                            sub_col,
                        );
                    } else {
                        hud::draw_text_argb(
                            panel,
                            &it.sub,
                            tx,
                            ty2_i as u32,
                            text_scale,
                            avail_cols,
                            sub_col,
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
        let pal = self.static_cache.theme.palette();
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
                    pal.core_pulse_rgb,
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
                        pal.tooltip_bg,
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
