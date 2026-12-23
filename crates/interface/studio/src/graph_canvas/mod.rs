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

mod layout;
mod raster;
mod render;
mod sync;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Weak;
use std::time::Duration;

use entelechy_kernel::clock::{Moment, now as clock_now};

use entelechy_graph::Graph;
use entelechy_session::play::{PreviewKind, hud};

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
    pub(super) phase: f32,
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

/// L0 backdrop cache key (camera/viewport/theme/layout invariant to hover, select, pv, and timings).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BackdropKey {
    pub(super) vw: u32,
    pub(super) vh: u32,
    pub(super) scale: u32,
    pub(super) mode: GraphLayoutMode,
    pub(super) theme: InspectorTheme,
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
    pub(super) selected: Option<String>,
    pub(super) hovered: Option<String>,
    pub(super) preview_node: Option<String>,
    pub(super) ai_active_sig: u64,
    pub(super) timings_sig: u64,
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
    pub(super) hovered: Option<String>,
    pub(super) collapsed_groups: BTreeSet<String>,
    pub(super) collapsed_rev: u64,
    pub(super) auto_folded_sig: Option<u64>,
    pub(super) node_offsets: BTreeMap<(GraphLayoutMode, String), (f32, f32)>,
    pub(super) drag_rev: u64,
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
    /// 3-tier pixel cache (L0 Backdrop -> L1 Static Graph -> L2 24 Hz Dynamic).
    pub(super) static_cache: StaticLayerCache,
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
            ai_kernel_flash: BTreeMap::new(),
            search_query: String::new(),
            show_labels: true,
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
            self.invalidate_caches();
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

    /// Prunes expired AI node pulse highlights; returns `true` if any expired.
    pub fn tick(&mut self) -> bool {
        if self.ai_kernel_flash.is_empty() {
            return false;
        }
        let Some(now) = clock_now() else {
            return false;
        };
        let before = self.ai_kernel_flash.len();
        self.ai_kernel_flash
            .retain(|_, at| now.since(*at) < AI_NODE_FLASH);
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
        self.search_query.clear();
        self.last_click = None;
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

    /// Hit-tests a panel-local point `(lx, ly)` directly against cached
    /// canvas-local node hit boxes with zero per-frame allocations.
    pub fn hit_test_node(&self, lx: u32, ly: u32) -> Option<&GraphHit> {
        let (vx, vy, vw, vh) = self.viewport;
        if lx < vx || ly < vy || lx >= vx.saturating_add(vw) || ly >= vy.saturating_add(vh) {
            return None;
        }
        let cx = lx - vx;
        let cy = ly - vy;
        self.static_cache.local_hits.iter().rev().find(|h| {
            let (rx, ry, rw, rh) = h.rect;
            cx >= rx && cy >= ry && cx < rx.saturating_add(rw) && cy < ry.saturating_add(rh)
        })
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
