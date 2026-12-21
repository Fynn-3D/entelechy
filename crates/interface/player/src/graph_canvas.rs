//! Native 3-mode visual Node Graph canvas (`nebula`, `ring`, `flow`) and
//! Houdini-style node-to-parameter inspector queries for the Player Studio
//! Inspector.
//!
//! Layout algorithms (sunflower golden-angle spiral + spatial-grid cluster
//! force solver + differential spiral arm twist for `nebula`; concentric
//! topological rings for `ring`; barycenter-sorted left-to-right DAG flow for
//! `flow`) mirror Entelechy's self-hosted `graphview` organ and Web Studio
//! constellation view while rendering directly into the Player's `hud::Panel`
//! with zero external UI dependencies.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::{Duration, Instant};

use entelechy_graph::{Binding, DomainExpr, DomainSpec, Node, ParamValue, Source};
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
}

impl GraphLayoutMode {
    /// All supported layout modes in toolbar display order.
    pub const ALL: [Self; 3] = [Self::Nebula, Self::Ring, Self::Flow];

    /// Parses a command argument (`nebula`, `ring`, `flow`, `lr`, ...).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "nebula" | "cosmos" | "galaxy" | "n" => Some(Self::Nebula),
            "ring" | "orbit" | "radial" | "o" => Some(Self::Ring),
            "flow" | "lr" | "river" | "dag" | "tree" => Some(Self::Flow),
            _ => None,
        }
    }

    /// Short lowercase display label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Nebula => "nebula",
            Self::Ring => "ring",
            Self::Flow => "flow",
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
const GOLD: u32 = 0xFFFF_B000;
const IVORY: u32 = 0xFFFF_F6E0;
const TEXT: u32 = 0xFFD8_DCE6;
const MUTED: u32 = 0xFF83_8A9C;
const CYAN: u32 = 0xFF38_BDF8;
const INDIGO: u32 = 0xFF8D_A2FF;
const VIOLET: u32 = 0xFFD9_77F8;
const EMERALD: u32 = 0xFF56_E39F;

/// Stateful interactive 3-mode visual Node Graph canvas owned by [`crate::inspector::Inspector`].
#[derive(Debug)]
pub struct GraphCanvas {
    mode: GraphLayoutMode,
    selected: Option<String>,
    hovered: Option<String>,
    collapsed_groups: BTreeSet<String>,
    auto_folded_sig: Option<u64>,
    node_offsets: BTreeMap<(GraphLayoutMode, String), (f32, f32)>,
    cam_x: f32,
    cam_y: f32,
    zoom: f32,
    needs_fit: bool,
    layout_sig: u64,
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
}

impl Default for GraphCanvas {
    fn default() -> Self {
        Self {
            mode: GraphLayoutMode::Nebula,
            selected: None,
            hovered: None,
            collapsed_groups: BTreeSet::new(),
            auto_folded_sig: None,
            node_offsets: BTreeMap::new(),
            cam_x: 0.0,
            cam_y: 0.0,
            zoom: 1.0,
            needs_fit: true,
            layout_sig: 0,
            items: Vec::new(),
            edges: Vec::new(),
            foldable_groups: Vec::new(),
            viewport: (0, 0, 0, 0),
            hits: Vec::new(),
            ai_kernel_flash: BTreeMap::new(),
            last_click: None,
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
            self.needs_fit = true;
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
        self.layout_sig = 0;
        self.needs_fit = true;
    }

    /// Expands one folded subgraph prefix (`kept`, `raster`, ...).
    pub fn expand_group(&mut self, prefix: &str) {
        if self.collapsed_groups.remove(prefix) {
            if self.selected.as_deref() == Some(&format!("grp:{prefix}")) {
                self.selected = None;
            }
            self.layout_sig = 0;
            self.needs_fit = true;
        }
    }

    /// Collapses one foldable subgraph prefix (`kept`, `raster`, ...).
    pub fn collapse_group(&mut self, prefix: &str) {
        if self.collapsed_groups.insert(prefix.to_owned()) {
            self.selected = Some(format!("grp:{prefix}"));
            self.layout_sig = 0;
            self.needs_fit = true;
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
        self.auto_folded_sig = None;
        self.node_offsets.clear();
        self.layout_sig = 0;
        self.needs_fit = true;
        self.ai_kernel_flash.clear();
        self.last_click = None;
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
        let Some(graph) = session.graph() else {
            self.items.clear();
            self.edges.clear();
            self.foldable_groups.clear();
            self.selected = None;
            self.layout_sig = 0;
            return;
        };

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
            return;
        }
        self.layout_sig = full_sig;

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
                },
            );
        }

        for pfx in &self.collapsed_groups {
            if let Some(&cnt) = prefix_counts.get(pfx) {
                let id = format!("grp:{pfx}");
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
                },
            );
        }

        for (out_name, _) in &graph.outputs {
            let id = format!("out:{out_name}");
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
                edge_map.insert(
                    key,
                    GraphEdge {
                        from,
                        to,
                        state: is_state,
                        count: 1,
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

        let edges: Vec<GraphEdge> = edge_map.into_values().collect();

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
            return;
        }
        self.sync_layout(session);

        // Auto-frame the whole constellation neatly when requested.
        if self.needs_fit {
            self.fit_to_viewport(vw, vh, s);
            self.needs_fit = false;
        }

        let clip = ClipRect {
            x0: vx as i32,
            y0: vy as i32,
            x1: (vx + vw) as i32,
            y1: (vy + vh) as i32,
        };

        // 1. Backdrop (Deep Cosmos + Nebula Clouds + Parallax Starfield OR Flow Dot-Grid).
        let bg = match self.mode {
            GraphLayoutMode::Flow => FLOW_BG,
            GraphLayoutMode::Nebula | GraphLayoutMode::Ring => COSMOS_BG,
        };
        hud::fill_rect_argb(panel, vx, vy, vw, vh, bg);

        let sf = s as f32;
        let cx = vx as f32 + vw as f32 * 0.5;
        let cy = vy as f32 + vh as f32 * 0.5;
        let eff_scale = (self.zoom * sf).max(0.05);
        let to_screen = |wx: f32, wy: f32| -> (f32, f32) {
            (
                cx + (wx - self.cam_x) * eff_scale,
                cy + (wy - self.cam_y) * eff_scale,
            )
        };

        let now = Instant::now();
        let active_ai_kernels: HashSet<&str> = self
            .ai_kernel_flash
            .iter()
            .filter(|(_, at)| now.duration_since(**at) < AI_NODE_FLASH)
            .map(|(k, _)| k.as_str())
            .collect();

        match self.mode {
            GraphLayoutMode::Flow => {
                let step = (24.0 * eff_scale).max(10.0 * sf);
                if step >= 8.0 {
                    let ox = (cx - self.cam_x * eff_scale).rem_euclid(step);
                    let oy = (cy - self.cam_y * eff_scale).rem_euclid(step);
                    let mut gx = vx as f32 + ox;
                    while gx < (vx + vw) as f32 {
                        let mut gy = vy as f32 + oy;
                        while gy < (vy + vh) as f32 {
                            blend_pixel(panel, gx as i32, gy as i32, clip, 0x26C4_CEF5);
                            gy += step;
                        }
                        gx += step;
                    }
                }
            }
            GraphLayoutMode::Nebula | GraphLayoutMode::Ring => {
                // Soft breathing galaxy core radial glow.
                let core_breath = 0.88 + 0.16 * (time_s * 1.35).sin();
                let (core_x, core_y) = to_screen(0.0, 0.0);
                let core_r = (210.0 * eff_scale).clamp(64.0 * sf, 280.0 * sf);
                draw_radial_glow(
                    panel,
                    clip,
                    core_x,
                    core_y,
                    core_r,
                    (104, 132, 248),
                    0.14 * core_breath,
                );
                draw_radial_glow(
                    panel,
                    clip,
                    core_x + core_r * 0.14,
                    core_y - core_r * 0.1,
                    core_r * 0.72,
                    (146, 68, 178),
                    0.09 * core_breath,
                );

                // Per-cluster soft nebula wisps (capped stride for <0.2ms speed).
                let stride = (self.items.len() / 20).max(1);
                for it in self.items.iter().step_by(stride) {
                    let (sx, sy) = to_screen(it.x + it.w * 0.5, it.y + it.h * 0.5);
                    let r = (76.0 * eff_scale).clamp(28.0 * sf, 120.0 * sf);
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
                    draw_radial_glow(
                        panel,
                        clip,
                        sx,
                        sy,
                        r,
                        rgb,
                        if ai_hot { 0.18 } else { 0.09 },
                    );
                }

                // Deterministic parallax starfield.
                let px_off = -self.cam_x * eff_scale * 0.12;
                let py_off = -self.cam_y * eff_scale * 0.12;
                let cell = 64.0 * sf;
                let c0x = ((vx as f32 - px_off) / cell).floor() as i32 - 1;
                let c1x = (((vx + vw) as f32 - px_off) / cell).ceil() as i32 + 1;
                let c0y = ((vy as f32 - py_off) / cell).floor() as i32 - 1;
                let c1y = (((vy + vh) as f32 - py_off) / cell).ceil() as i32 + 1;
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

        if self.items.is_empty() {
            let msg = "no graph loaded";
            let (cell_w, _) = hud::glyph_cell();
            let mw = msg.len() as u32 * cell_w * s;
            hud::draw_text_argb(
                panel,
                msg,
                vx + vw.saturating_sub(mw) / 2,
                vy + vh / 2,
                s,
                msg.len(),
                MUTED,
            );
            return;
        }

        // Lookup table for edge endpoints.
        let pos_map: HashMap<&str, &GraphItem> =
            self.items.iter().map(|i| (i.id.as_str(), i)).collect();
        let focus_id = self.selected.as_deref().or(self.hovered.as_deref());

        // 2. Anti-aliased Bezier edges (dim unrelated when focusing a node so topology pops).
        for e in &self.edges {
            let (Some(a), Some(b)) = (pos_map.get(e.from.as_str()), pos_map.get(e.to.as_str()))
            else {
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
            let base_phase = edge_phase(&e.from, &e.to);
            let pulse_speed = if ai_edge {
                0.92
            } else if is_connected {
                0.62
            } else if e.state {
                0.44
            } else {
                0.30
            };
            let pulse_t = (time_s * pulse_speed + base_phase).rem_euclid(1.0);
            let dual_pulse = is_connected || ai_edge;
            let pulse_bright = if is_connected || ai_edge {
                1.0
            } else if e.state {
                0.85
            } else {
                0.56
            };

            if e.from == e.to {
                // Crisp Solar-Gold `<~` self-loop arc above the state node with breathing heartbeat comet.
                let (x1, y1) = to_screen(a.x + a.w * 0.72, a.y);
                let (x2, y2) = to_screen(a.x + a.w * 0.28, a.y);
                let arch = (24.0 * eff_scale).clamp(10.0 * sf, 38.0 * sf);
                let c1 = (x1 + arch * 0.6, y1 - arch);
                let c2 = (x2 - arch * 0.6, y2 - arch);
                draw_cubic_bezier(
                    panel,
                    clip,
                    (x1, y1),
                    c1,
                    c2,
                    (x2, y2),
                    col,
                    thickness,
                    true,
                );
                if show_pulse {
                    draw_cubic_pulse(
                        panel,
                        clip,
                        (x1, y1),
                        c1,
                        c2,
                        (x2, y2),
                        pulse_t,
                        pulse_rgb,
                        pulse_bright,
                        sf,
                    );
                }
                continue;
            }

            match self.mode {
                GraphLayoutMode::Nebula => {
                    let (ax, ay) = to_screen(a.x + a.w * 0.5, a.y + a.h * 0.5);
                    let (bx, by) = to_screen(b.x + b.w * 0.5, b.y + b.h * 0.5);
                    let qx = (ax + bx) * 0.5 + (ay - by) * 0.18;
                    let qy = (ay + by) * 0.5 + (bx - ax) * 0.18;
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
                        draw_quad_pulse(
                            panel,
                            clip,
                            (ax, ay),
                            (qx, qy),
                            (bx, by),
                            pulse_t,
                            pulse_rgb,
                            pulse_bright,
                            sf,
                        );
                        if dual_pulse {
                            draw_quad_pulse(
                                panel,
                                clip,
                                (ax, ay),
                                (qx, qy),
                                (bx, by),
                                (pulse_t + 0.5).fract(),
                                pulse_rgb,
                                pulse_bright * 0.82,
                                sf,
                            );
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
                        draw_quad_pulse(
                            panel,
                            clip,
                            (ax, ay),
                            (qx, qy),
                            (bx, by),
                            pulse_t,
                            pulse_rgb,
                            pulse_bright,
                            sf,
                        );
                        if dual_pulse {
                            draw_quad_pulse(
                                panel,
                                clip,
                                (ax, ay),
                                (qx, qy),
                                (bx, by),
                                (pulse_t + 0.5).fract(),
                                pulse_rgb,
                                pulse_bright * 0.82,
                                sf,
                            );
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
                        draw_cubic_pulse(
                            panel,
                            clip,
                            (x1, y1),
                            c1,
                            c2,
                            (x2, y2),
                            pulse_t,
                            pulse_rgb,
                            pulse_bright,
                            sf,
                        );
                        if dual_pulse {
                            draw_cubic_pulse(
                                panel,
                                clip,
                                (x1, y1),
                                c1,
                                c2,
                                (x2, y2),
                                (pulse_t + 0.5).fract(),
                                pulse_rgb,
                                pulse_bright * 0.82,
                                sf,
                            );
                        }
                    }
                }
            }
        }

        // 3. Node rendering: true celestial stars with diffraction spikes when zoomed out
        // in Nebula/Ring mode, smoothly resolving into crisp labeled cards up close.
        let (cell_w, _) = hud::glyph_cell();
        let text_scale = if eff_scale >= 1.35 * sf { s } else { s.min(1) };
        let t_char_w = cell_w * text_scale;
        let star_lod = self.mode != GraphLayoutMode::Flow && self.zoom < 0.56;
        let mut star_tooltips: Vec<(f32, f32, f32, String, u32, u32)> = Vec::new();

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
                self.hits.push(GraphHit {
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
                let star_breath =
                    0.82 + 0.22 * (time_s * 1.9 + str_phase(&it.id) * std::f32::consts::TAU).sin();
                draw_celestial_star(
                    panel,
                    clip,
                    star_cx,
                    star_cy,
                    base_r,
                    rgb,
                    is_sel || is_hov || is_pv || is_ai,
                    major,
                    star_breath,
                    sf,
                );

                // Pure starry sky at rest: show crisp floating pill ONLY for hovered/selected/AI star
                // in Pass 4 on top of all stars (zero patchy half-labeled clutter!).
                if is_hov || is_sel || is_ai {
                    let lbl_col = if is_sel || is_ai { GOLD } else { IVORY };
                    let border_col = if is_sel || is_ai {
                        GOLD
                    } else if is_pv {
                        EMERALD
                    } else {
                        accent
                    };
                    star_tooltips.push((
                        star_cx,
                        star_cy,
                        base_r,
                        it.label.clone(),
                        lbl_col,
                        border_col,
                    ));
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

            // Clipped screen rect for hit testing.
            let hx0 = rx0.max(clip.x0) as u32;
            let hy0 = ry0.max(clip.y0) as u32;
            let hx1 = rx1.min(clip.x1) as u32;
            let hy1 = ry1.min(clip.y1) as u32;
            if hx1 > hx0 && hy1 > hy0 {
                self.hits.push(GraphHit {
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
                let card_breath =
                    0.78 + 0.28 * (time_s * 2.2 + str_phase(&it.id) * std::f32::consts::TAU).sin();
                let base_int = if is_sel || is_ai {
                    0.24
                } else if is_pv {
                    0.18
                } else {
                    0.10
                };
                draw_radial_glow(
                    panel,
                    clip,
                    sx0 + sw * 0.5,
                    sy0 + sh * 0.5,
                    (sw.max(sh) * 0.72).max(20.0 * sf),
                    glow_rgb,
                    base_int * card_breath,
                );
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
                    let sub_txt =
                        if let Some((_, ms)) = gpu_timings.iter().find(|(n, _)| n == &it.id) {
                            format!("{:.2}ms · {}", ms, it.sub)
                        } else {
                            it.sub.clone()
                        };
                    hud::draw_text_argb(
                        panel,
                        &sub_txt,
                        tx,
                        ty2_i as u32,
                        text_scale,
                        avail_cols,
                        if is_pv { EMERALD } else { MUTED },
                    );
                }
            }
        }

        // 4. Pass 4: Crisp topmost floating pill badges for hovered/selected/AI stars in Star-LOD.
        for (star_cx, star_cy, base_r, label, lbl_col, border_col) in star_tooltips {
            let lbl_cols = label.chars().count().min(20);
            let pad_h = 4 * text_scale;
            let pad_v = 2 * text_scale;
            let lw = lbl_cols as u32 * t_char_w;
            let pill_w = lw + pad_h * 2;
            let pill_h = 7 * text_scale + pad_v * 2;
            let px = (star_cx.round() as i32 - (pill_w / 2) as i32).clamp(
                clip.x0 + 2 * s as i32,
                (clip.x1 - pill_w as i32 - 2 * s as i32).max(clip.x0),
            );
            let mut py = (star_cy + base_r * 1.65 + 4.0 * sf).round() as i32;
            if py + pill_h as i32 + 2 * s as i32 > clip.y1 {
                py = (star_cy - base_r * 1.65 - pill_h as f32 - 4.0 * sf).round() as i32;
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
                    (border_col & 0x00FF_FFFF) | 0xCC00_0000,
                );
                hud::draw_text_argb(
                    panel,
                    &label,
                    (px as u32) + pad_h,
                    (py as u32) + pad_v,
                    text_scale,
                    lbl_cols,
                    lbl_col,
                );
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
    let a = (src >> 24) & 0xFF;
    if a == 0 {
        return;
    }
    if a == 255 {
        panel.pixels[idx] = src;
        return;
    }
    let dst = panel.pixels[idx];
    let inv = 255 - a;
    let r = ((((src >> 16) & 0xFF) * a + ((dst >> 16) & 0xFF) * inv) / 255).min(255);
    let g = ((((src >> 8) & 0xFF) * a + ((dst >> 8) & 0xFF) * inv) / 255).min(255);
    let b = (((src & 0xFF) * a + (dst & 0xFF) * inv) / 255).min(255);
    let da = (dst >> 24) & 0xFF;
    let oa = (a + (da * inv) / 255).min(255);
    panel.pixels[idx] = (oa << 24) | (r << 16) | (g << 8) | b;
}

#[inline]
fn screen_add_pixel(
    panel: &mut hud::Panel,
    x: i32,
    y: i32,
    clip: ClipRect,
    rgb: (u8, u8, u8),
    strength: f32,
) {
    if x < clip.x0 || y < clip.y0 || x >= clip.x1 || y >= clip.y1 {
        return;
    }
    let ux = x as u32;
    let uy = y as u32;
    if ux >= panel.width || uy >= panel.height {
        return;
    }
    let idx = (uy as usize) * (panel.width as usize) + (ux as usize);
    let dst = panel.pixels[idx];
    let da = (dst >> 24) & 0xFF;
    let dr = ((dst >> 16) & 0xFF) as f32;
    let dg = ((dst >> 8) & 0xFF) as f32;
    let db = (dst & 0xFF) as f32;
    let sr = f32::from(rgb.0) * strength;
    let sg = f32::from(rgb.1) * strength;
    let sb = f32::from(rgb.2) * strength;
    // Screen blend: 1 - (1 - d)(1 - s) ≈ d + s * (1 - d/255)
    let r = (dr + sr * (1.0 - dr / 255.0)).clamp(0.0, 255.0) as u32;
    let g = (dg + sg * (1.0 - dg / 255.0)).clamp(0.0, 255.0) as u32;
    let b = (db + sb * (1.0 - db / 255.0)).clamp(0.0, 255.0) as u32;
    panel.pixels[idx] = (da << 24) | (r << 16) | (g << 8) | b;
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
    // 1. Soft breathing colored nebula corona.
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
    for d in 1..=spike_steps {
        let t = 1.0 - d as f32 * inv;
        let falloff = t * t * if focused { 0.95 } else { 0.72 };
        let col = (((falloff * 235.0) as u32) << 24)
            | (u32::from(rgb.0.saturating_add(45)) << 16)
            | (u32::from(rgb.1.saturating_add(45)) << 8)
            | u32::from(rgb.2.saturating_add(45));
        blend_pixel(panel, ix - d, iy, clip, col);
        blend_pixel(panel, ix + d, iy, clip, col);
        blend_pixel(panel, ix, iy - d, clip, col);
        blend_pixel(panel, ix, iy + d, clip, col);
        if major && d <= (spike_steps * 6 / 10).max(2) {
            let diag_col = (((falloff * 145.0) as u32) << 24)
                | (u32::from(rgb.0) << 16)
                | (u32::from(rgb.1) << 8)
                | u32::from(rgb.2);
            blend_pixel(panel, ix - d, iy - d, clip, diag_col);
            blend_pixel(panel, ix + d, iy - d, clip, diag_col);
            blend_pixel(panel, ix - d, iy + d, clip, diag_col);
            blend_pixel(panel, ix + d, iy + d, clip, diag_col);
        }
    }

    // 3. Luminous colored star disc + incandescent ivory-white core.
    let disc_r = r.max(2.0 * sf);
    let core_r = (disc_r * 0.56).max(1.1 * sf);
    let rad = disc_r.ceil() as i32 + 1;
    let rgb_u = (u32::from(rgb.0) << 16) | (u32::from(rgb.1) << 8) | u32::from(rgb.2);
    for oy in -rad..=rad {
        for ox in -rad..=rad {
            let px = ix + ox;
            let py = iy + oy;
            let d = (px as f32 - cx).hypot(py as f32 - cy);
            if d <= core_r {
                blend_pixel(panel, px, py, clip, 0xFFFF_FAEC);
            } else if d <= disc_r + 0.8 {
                let w = ((disc_r + 0.8 - d) / (disc_r - core_r + 0.8)).clamp(0.0, 1.0);
                let a = (w * 245.0) as u32;
                if a >= 8 {
                    blend_pixel(panel, px, py, clip, (a << 24) | rgb_u);
                }
            }
        }
    }

    // 4. Crisp orbital ring when selected, hovered, previewed, or AI-touched.
    if focused {
        let ring_r = (disc_r * 1.9 + 2.5 * sf).max(6.0 * sf);
        let segs = 28usize;
        let ring_col = 0xCC00_0000 | rgb_u;
        for i in 0..segs {
            let a = std::f32::consts::TAU * i as f32 / segs as f32;
            let px = (cx + a.cos() * ring_r).round() as i32;
            let py = (cy + a.sin() * ring_r).round() as i32;
            blend_pixel(panel, px, py, clip, ring_col);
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
    if radius <= 2.0 || intensity <= 0.005 {
        return;
    }
    let x0 = ((cx - radius).floor() as i32).max(clip.x0);
    let y0 = ((cy - radius).floor() as i32).max(clip.y0);
    let x1 = ((cx + radius).ceil() as i32).min(clip.x1);
    let y1 = ((cy + radius).ceil() as i32).min(clip.y1);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let inv_r2 = 1.0 / (radius * radius);
    let step = if radius > 90.0 { 2 } else { 1 };
    let mut y = y0;
    while y < y1 {
        let dy = y as f32 - cy;
        let dy2 = dy * dy;
        let mut x = x0;
        while x < x1 {
            let dx = x as f32 - cx;
            let d2 = dx * dx + dy2;
            let t = 1.0 - d2 * inv_r2;
            if t > 0.0 {
                let s = intensity * t * t;
                screen_add_pixel(panel, x, y, clip, rgb, s);
                if step == 2 {
                    screen_add_pixel(panel, x + 1, y, clip, rgb, s);
                    screen_add_pixel(panel, x, y + 1, clip, rgb, s);
                    screen_add_pixel(panel, x + 1, y + 1, clip, rgb, s);
                }
            }
            x += step;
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
    let len = dx.hypot(dy);
    if len < 0.25 {
        return;
    }
    let base_a = ((col >> 24) & 0xFF) as f32;
    let rgb = col & 0x00FF_FFFF;
    let steps = len.ceil() as i32;
    let inv = 1.0 / steps as f32;
    let half = (thickness * 0.5).max(0.5);
    for i in 0..=steps {
        let t = i as f32 * inv;
        let x = p0.0 + dx * t;
        let y = p0.1 + dy * t;
        let ix = x.floor() as i32;
        let iy = y.floor() as i32;
        if half <= 0.75 {
            let fx = x - ix as f32;
            let fy = y - iy as f32;
            let weights = [
                (ix, iy, (1.0 - fx) * (1.0 - fy)),
                (ix + 1, iy, fx * (1.0 - fy)),
                (ix, iy + 1, (1.0 - fx) * fy),
                (ix + 1, iy + 1, fx * fy),
            ];
            for (px, py, w) in weights {
                let a = (base_a * w).clamp(0.0, 255.0) as u32;
                if a >= 6 {
                    blend_pixel(panel, px, py, clip, (a << 24) | rgb);
                }
            }
        } else {
            let rad = half.ceil() as i32;
            for oy in -rad..=rad {
                for ox in -rad..=rad {
                    let px = ix + ox;
                    let py = iy + oy;
                    let d = (px as f32 + 0.5 - x).hypot(py as f32 + 0.5 - y);
                    let w = (half + 0.65 - d).clamp(0.0, 1.0);
                    let a = (base_a * w).clamp(0.0, 255.0) as u32;
                    if a >= 6 {
                        blend_pixel(panel, px, py, clip, (a << 24) | rgb);
                    }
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
        draw_radial_glow(
            panel,
            clip,
            x,
            y,
            (4.8 * sf).max(3.5),
            rgb,
            (0.62 * intensity).min(0.85),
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
    let approx = (p1.0 - p0.0).hypot(p1.1 - p0.1) + (p2.0 - p1.0).hypot(p2.1 - p1.1);
    let segs = ((approx / 10.0).ceil() as usize).clamp(8, 36);
    let mut prev = p0;
    for i in 1..=segs {
        let t = i as f32 / segs as f32;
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
    let approx = (p1.0 - p0.0).hypot(p1.1 - p0.1)
        + (p2.0 - p1.0).hypot(p2.1 - p1.1)
        + (p3.0 - p2.0).hypot(p3.1 - p2.1);
    let segs = ((approx / 10.0).ceil() as usize).clamp(10, 40);
    let mut prev = p0;
    for i in 1..=segs {
        let t = i as f32 / segs as f32;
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
