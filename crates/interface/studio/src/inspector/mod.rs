//! Unified Minimalist Soul collapsible, draggable, and 4-way dockable Studio
//! Inspector (`F12`, `Cmd/Ctrl+\`, `F1`/`Cmd+K` -> `SESSION`, `F10` -> `DEBUG`,
//! or edge pill) for `entelechy-player`.
//!
//! Consolidates the Houdini-style live Node Graph + Contextual Parameter Pane,
//! upgraded F10 telemetry, and Human × AI co-creation console into one
//! translucent multi-theme (`soul`, `void`, `anime`, `blender`) glass surface
//! with zero external GUI dependencies (`0` bytes in standalone
//! `entelechy-runner`).

mod capsule_tab;
mod code_editor;
mod code_view;
mod debug_tab;
mod graph_tab;
mod helpers;
mod hints;
mod icons;
mod input;
mod keyboard;
pub use keyboard::is_global_console_command;
mod param_math_popovers;
mod param_popovers;
mod proof_cache;
pub(crate) mod render;
mod session_tab;
mod syntax;
#[cfg(test)]
mod tests;
mod tool_tab;
mod types;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use entelechy_kernel::clock::{Moment, now as clock_now};

use crate::graph_canvas::{GraphCanvas, GraphLayoutMode};
pub use crate::theme::InspectorTheme;
use capsule_tab::{CapsuleSnapshotCache, CapsuleTreeSearchCache};
use code_view::{CodeLayoutCache, CodeSearchCache};
use graph_tab::KernelViewCache;
use param_popovers::ParamPopover;
use types::{
    BreathingSeam, BreathingSeamKind, CollapsedEdgeSide, ConsoleLine, FooterMetrics, GraphDrag,
    HitTarget, InspectorLayout, MotionTargets, PaneCollapse, PanelDrag, PanelResize,
    ParamInlineEdit, Rect, ResizeEdge, ScrollKind, ScrollbarDrag, ScrollbarMetrics, ScrubDrag,
    SplitterDrag, SplitterKind, StreamEntry, UiMotion,
};
pub use types::{
    ConsoleLineKind, DockBlend, GraphPaneMode, InspectorAction, InspectorCursor, InspectorDock,
    InspectorFrameInfo, InspectorMouseButton, InspectorTab, ProtocolEvent, ProtocolStatus,
};

const MAX_PROTOCOL_EVENTS: usize = 96;
const MAX_CONSOLE_LINES: usize = 160;
const MAX_CMD_HISTORY: usize = 64;
const AI_TOUCH_FLASH: Duration = Duration::from_millis(2500);
const GRAPH_WHEEL_COOLDOWN: Duration = Duration::from_millis(120);

const PEN_SWATCH_RGB: [u32; 4] = [0x00FF_4B5C, 0x00FF_B000, 0x0038_D8FF, 0x003F_E08A];
pub(crate) const DEFAULT_GLASS_OPACITY: f32 = 0.20;
pub(super) const MIN_GLASS_OPACITY: f32 = 0.0;

pub(super) type SceneParamUiMap =
    Arc<std::collections::HashMap<String, entelechy_session::ParamUiMeta>>;

/// Interactive collapsible, draggable, and multi-dockable Studio Inspector
/// owned by `WindowRunner`.
#[derive(Debug)]
pub struct Inspector {
    open: bool,
    tab: InspectorTab,
    dock: InspectorDock,
    dock_blend: DockBlend,
    glass_opacity: f32,
    opacity_drag: Option<(u32, u32)>,
    theme: InspectorTheme,
    maximized: bool,
    side_w_logical: f32,
    bottom_h_logical: Option<f32>,
    float_w_logical: f32,
    float_h_logical: f32,
    float_pos_logical: Option<(f32, f32)>,
    panel_drag: Option<PanelDrag>,
    panel_resize: Option<PanelResize>,
    splitter_drag: Option<SplitterDrag>,
    capsule_split_ratio: f32,
    graph_split_ratio: f32,
    debug_split_ratio: f32,
    session_split_ratio: f32,
    graph_params_collapsed: bool,
    graph_canvas_collapsed: bool,
    graph_tool_solo: bool,
    prev_dock_before_solo: Option<InspectorDock>,
    last_splitter_click: Option<Moment>,
    last_header_click: Option<Moment>,
    last_graph_wheel: Option<Moment>,
    last_win: (u32, u32),
    revision: u64,
    chrome_revision: u64,
    canvas_revision: u64,
    layout: InspectorLayout,
    hover_pos: Option<(u32, u32)>,
    scroll_drag: Option<ScrollbarDrag>,
    // Graph + Houdini Params / Kernel tab state
    graph: GraphCanvas,
    graph_drag: Option<GraphDrag>,
    space_held: bool,
    shift_held: bool,
    ctrl_held: bool,
    alt_held: bool,
    touch_mode: bool,
    portrait_auto_folded: bool,
    last_preview_node: Option<String>,
    graph_pane_mode: GraphPaneMode,
    param_scroll: usize,
    kernel_scroll: usize,
    kernel_view_cache: Option<Arc<KernelViewCache>>,
    proof_cache: proof_cache::ProofCache,
    scene_param_ui_cache: Option<(usize, u64, SceneParamUiMap)>,
    scrub: Option<ScrubDrag>,
    param_edit: Option<ParamInlineEdit>,
    param_popover: Option<ParamPopover>,
    folded_param_groups: BTreeSet<String>,
    expanded_records: BTreeSet<String>,
    param_ai_touch: BTreeMap<String, Moment>,
    // Living Capsule X-Ray tab state
    selected_capsule_item: Option<String>,
    capsule_universe: Option<String>,
    capsule_tree_scroll: usize,
    capsule_view_scroll: usize,
    capsule_tree_collapsed: bool,
    capsule_view_collapsed: bool,
    debug_collapse: PaneCollapse,
    session_collapse: PaneCollapse,
    capsule_folded_groups: BTreeSet<u8>,
    capsule_cache: Option<Arc<CapsuleSnapshotCache>>,
    capsule_editor: Option<code_editor::CodeEditor>,
    /// Per-file unsaved editor drafts preserved while peeking at other capsule files.
    capsule_drafts: BTreeMap<String, code_editor::CodeEditor>,
    /// True while dragging with left mouse button inside `CodeEditor` to select text.
    capsule_editor_selecting: bool,
    /// Click streak tracker `(moment, x, y, count)` for double/triple-click selection.
    last_editor_click: Option<(Moment, u32, u32, u8)>,
    /// Double-click tracker on read-only `CAPSULE` source pane to enter live edit at that line.
    last_code_view_click: Option<(Moment, u32, u32)>,
    /// Double-click tracker on writable `CAPSULE` file-tree rows.
    last_tree_click: Option<(Moment, String)>,
    capsule_tree_search_cache: Option<Arc<CapsuleTreeSearchCache>>,
    code_layout_cache: Option<Arc<CodeLayoutCache>>,
    code_search_cache: Option<Arc<CodeSearchCache>>,
    /// Per-document (`content_hash`) set of folded top-level block `start_line`s.
    folded_blocks: BTreeMap<u64, BTreeSet<usize>>,
    capsule_count_cache: usize,
    // Unified Studio Search state (`Ctrl/Cmd+F`)
    search_open: bool,
    search_focused: bool,
    search_query: String,
    search_cursor: usize,
    search_match_idx: usize,
    // Debug tab state
    debug_preview_scroll: usize,
    debug_preview_images_only: bool,
    frame_wave: crate::probe::FrameWave,
    // Unified Session tab state (AI Protocol + Human Console co-creation stream)
    protocol_events: VecDeque<ProtocolEvent>,
    protocol_seq: u64,
    protocol_ok_count: u64,
    protocol_err_count: u64,
    selected_event: Option<u64>,
    selected_mention: Option<u64>,
    detail_scroll: usize,
    mention_cache: Vec<entelechy_stage::attention::MentionRecord>,
    stream: VecDeque<StreamEntry>,
    cmd_focused: bool,
    cmd_input: String,
    cmd_cursor: usize,
    cmd_history: Vec<String>,
    cmd_history_pos: Option<usize>,
    cmd_lines: VecDeque<ConsoleLine>,
    cmd_scroll_from_bottom: usize,
    cmd_selected: usize,
    cmd_suggest_scroll: usize,
    cmd_navigated: bool,
    cmd_catalog_forced: bool,
    cmd_popup_dismissed: bool,
    cmd_suggestions: Vec<crate::cmd::CommandSuggestion>,
    seen_mention_ids: Vec<u64>,
    cached_online_agents: Vec<String>,
    has_working_agent: bool,
    /// Focused Multiverse branch currently mirrored by `SESSION`.
    session_universe: Option<String>,
    /// When false (default), multi-universe `SESSION` follows the focused
    /// universe just like `GRAPH` and `DEBUG`; when true, shows all universes.
    session_scope_all: bool,
    /// Latest live `:solve` or MCP `op: "solve"` Multiverse × Adjoint snapshot.
    solve_snapshot: Option<crate::solve_ui::SolveSnapshot>,
    /// Whether the frosted Solve Basin Card is folded to a single header strip.
    solve_card_collapsed: bool,
    /// Self-settling damped micro-motion envelopes (0% CPU when resting).
    motion: UiMotion,
    /// Latest host animation clock mirrored into seam breathing helpers.
    last_anim_time: f32,
    /// Cached pre-overlay pixel strips for sub-0.05ms ambient seam breathing.
    breathing_seams: Vec<BreathingSeam>,
}

impl Default for Inspector {
    fn default() -> Self {
        let greeting = ConsoleLine {
            kind: ConsoleLineKind::Info,
            text: "human x ai session · @agent <msg>, cmd, { json, or tab".to_owned(),
            universe: None,
        };
        let mut lines = VecDeque::with_capacity(MAX_CONSOLE_LINES);
        lines.push_back(greeting.clone());
        let mut stream = VecDeque::with_capacity(MAX_CONSOLE_LINES + MAX_PROTOCOL_EVENTS);
        stream.push_back(StreamEntry::Console(greeting));
        Self {
            open: false,
            tab: InspectorTab::Graph,
            dock: InspectorDock::Bottom,
            dock_blend: DockBlend::Overlay,
            glass_opacity: DEFAULT_GLASS_OPACITY,
            opacity_drag: None,
            theme: InspectorTheme::Soul,
            maximized: false,
            side_w_logical: 364.0,
            bottom_h_logical: None,
            float_w_logical: 384.0,
            float_h_logical: 460.0,
            float_pos_logical: None,
            panel_drag: None,
            panel_resize: None,
            splitter_drag: None,
            capsule_split_ratio: 0.31,
            graph_split_ratio: 0.54,
            debug_split_ratio: 0.52,
            session_split_ratio: 0.52,
            graph_params_collapsed: false,
            graph_canvas_collapsed: false,
            graph_tool_solo: false,
            prev_dock_before_solo: None,
            last_splitter_click: None,
            last_header_click: None,
            last_graph_wheel: None,
            last_win: (1280, 720),
            revision: 1,
            chrome_revision: 1,
            canvas_revision: 1,
            layout: InspectorLayout::default(),
            hover_pos: None,
            scroll_drag: None,
            graph: GraphCanvas::default(),
            graph_drag: None,
            space_held: false,
            shift_held: false,
            ctrl_held: false,
            alt_held: false,
            touch_mode: false,
            portrait_auto_folded: false,
            last_preview_node: None,
            graph_pane_mode: GraphPaneMode::Params,
            param_scroll: 0,
            kernel_scroll: 0,
            kernel_view_cache: None,
            proof_cache: proof_cache::ProofCache::default(),
            scene_param_ui_cache: None,
            scrub: None,
            param_edit: None,
            param_popover: None,
            folded_param_groups: BTreeSet::new(),
            expanded_records: BTreeSet::new(),
            param_ai_touch: BTreeMap::new(),
            selected_capsule_item: None,
            capsule_universe: None,
            capsule_tree_scroll: 0,
            capsule_view_scroll: 0,
            capsule_tree_collapsed: false,
            capsule_view_collapsed: false,
            debug_collapse: PaneCollapse::None,
            session_collapse: PaneCollapse::None,
            capsule_folded_groups: BTreeSet::new(),
            capsule_cache: None,
            capsule_editor: None,
            capsule_drafts: BTreeMap::new(),
            capsule_editor_selecting: false,
            last_editor_click: None,
            last_code_view_click: None,
            last_tree_click: None,
            capsule_tree_search_cache: None,
            code_layout_cache: None,
            code_search_cache: None,
            folded_blocks: BTreeMap::new(),
            capsule_count_cache: 0,
            search_open: false,
            search_focused: false,
            search_query: String::new(),
            search_cursor: 0,
            search_match_idx: 0,
            debug_preview_scroll: 0,
            debug_preview_images_only: false,
            frame_wave: crate::probe::FrameWave::default(),
            protocol_events: VecDeque::with_capacity(MAX_PROTOCOL_EVENTS),
            protocol_seq: 0,
            protocol_ok_count: 0,
            protocol_err_count: 0,
            selected_event: None,
            selected_mention: None,
            detail_scroll: 0,
            mention_cache: Vec::new(),
            stream,
            cmd_focused: false,
            cmd_input: String::new(),
            cmd_cursor: 0,
            cmd_history: Vec::new(),
            cmd_history_pos: None,
            cmd_lines: lines,
            cmd_scroll_from_bottom: 0,
            cmd_selected: 0,
            cmd_suggest_scroll: 0,
            cmd_navigated: false,
            cmd_catalog_forced: false,
            cmd_popup_dismissed: false,
            cmd_suggestions: Vec::new(),
            seen_mention_ids: Vec::new(),
            cached_online_agents: Vec::new(),
            has_working_agent: false,
            session_universe: None,
            session_scope_all: false,
            solve_snapshot: None,
            solve_card_collapsed: false,
            motion: UiMotion::default(),
            last_anim_time: 0.0,
            breathing_seams: Vec::new(),
        }
    }
}

impl Inspector {
    /// Whether the Studio Inspector drawer is currently expanded.
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Active Inspector tab.
    pub fn active_tab(&self) -> InspectorTab {
        self.tab
    }

    /// Current docking placement (`Right`, `Left`, `Bottom`, or `Float`).
    pub fn dock(&self) -> InspectorDock {
        self.dock
    }

    /// How docked panels integrate with the Player viewport (`Overlay` full-viewport
    /// by default, or `Split` 2-pane inset).
    pub fn dock_blend(&self) -> DockBlend {
        self.dock_blend
    }

    /// Sets how docked panels integrate with the Player viewport (`Overlay` or `Split`).
    pub fn set_dock_blend(&mut self, blend: DockBlend) {
        let changed = self.dock_blend != blend || !self.open || self.maximized;
        self.open = true;
        self.dock_blend = blend;
        self.maximized = false;
        self.panel_drag = None;
        self.panel_resize = None;
        self.splitter_drag = None;
        self.opacity_drag = None;
        if self.dock == InspectorDock::Float {
            self.dock = InspectorDock::Bottom;
        }
        self.graph.request_fit();
        if changed {
            self.bump();
        }
    }

    /// Toggles between integrated full-viewport [`DockBlend::Overlay`] and
    /// 2-pane [`DockBlend::Split`] docking.
    pub fn toggle_dock_blend(&mut self) -> DockBlend {
        let next = self.dock_blend.toggle();
        self.set_dock_blend(next);
        next
    }

    /// Active Studio visual skin (`Soul`, `Void`, `Anime`, or `Blender`).
    pub fn theme(&self) -> InspectorTheme {
        self.theme
    }

    /// Switches the visual skin across both Inspector chrome and Node Graph.
    pub fn set_theme(&mut self, theme: InspectorTheme) {
        if self.theme != theme {
            self.theme = theme;
            self.bump();
        }
    }

    /// Cycles to the next visual skin (`soul` -> `void` -> `anime` -> `blender` -> `soul`).
    pub fn cycle_theme(&mut self) -> InspectorTheme {
        let next = self.theme.next();
        self.theme = next;
        self.bump();
        next
    }

    /// Current Studio glass opacity multiplier in `0.0..=1.0` (default `0.20`).
    pub fn glass_opacity(&self) -> f32 {
        self.glass_opacity
    }

    /// Scales inner chrome mist opacity (`tracks`, `chips`, `hover washes`,
    /// `active tabs`) smoothly with `glass_opacity` so controls dissolve
    /// seamlessly into sheer 0%–20% glass instead of floating as opaque bricks,
    /// while staying richly grounded at 100% / maximized.
    #[inline]
    pub(super) fn mist_alpha(&self, min_alpha: f32, max_alpha: f32) -> f32 {
        if self.maximized {
            max_alpha
        } else {
            min_alpha + (max_alpha - min_alpha) * self.glass_opacity
        }
    }

    /// Adjusts Studio glass translucency live (`0.0..=1.0`) across drawer,
    /// header, footer, node graph canvas, and collapsed corner pill.
    pub fn set_glass_opacity(&mut self, opacity: f32) {
        let clamped = if opacity.is_finite() {
            opacity.clamp(MIN_GLASS_OPACITY, 1.0)
        } else {
            DEFAULT_GLASS_OPACITY
        };
        if (self.glass_opacity - clamped).abs() > 0.001 {
            self.glass_opacity = clamped;
            self.bump();
        }
    }

    /// Maps horizontal pointer position `px` across the header opacity track
    /// `(rx, rw)` into `MIN_GLASS_OPACITY..=1.0`.
    pub(super) fn opacity_from_x(&self, px: f64, rx: u32, rw: u32) -> f32 {
        let pad = 2.0 * self.layout.scale.max(1) as f64;
        let span = (rw as f64 - pad * 2.0).max(1.0);
        let t = ((px - (rx as f64 + pad)) / span).clamp(0.0, 1.0) as f32;
        MIN_GLASS_OPACITY + t * (1.0 - MIN_GLASS_OPACITY)
    }

    /// Whether the Houdini contextual Parameter Pane inside the `GRAPH` tab is
    /// currently folded to the panel edge so the Node Graph fills the full drawer.
    pub fn is_graph_params_collapsed(&self) -> bool {
        self.graph_params_collapsed
    }

    /// Folds or unfolds the contextual Parameter Pane inside the `GRAPH` tab.
    pub fn toggle_graph_params(&mut self) {
        self.set_graph_params_collapsed(!self.graph_params_collapsed);
    }

    /// Whether the `GRAPH` canvas is collapsed so the `TOOL` / `PARAMS` pane
    /// runs as a sleek compact side palette without occluding the live artwork.
    pub fn is_graph_canvas_solo(&self) -> bool {
        self.graph_canvas_collapsed
    }

    /// Toggles compact Tool-Solo mode: hides the Node Graph canvas and docks a
    /// narrow right-edge tool palette (restoring the previous dock on exit).
    pub fn toggle_graph_canvas_solo(&mut self) {
        self.param_popover = None;
        self.graph_canvas_collapsed = !self.graph_canvas_collapsed;
        self.graph_tool_solo = self.graph_canvas_collapsed;
        if self.graph_canvas_collapsed {
            self.graph_params_collapsed = false;
            self.maximized = false;
            self.graph.clear_viewport();
            self.graph_drag = None;
            if self.dock == InspectorDock::Bottom {
                self.prev_dock_before_solo = Some(self.dock);
                self.dock = InspectorDock::Right;
            }
        } else {
            if let Some(prev) = self.prev_dock_before_solo.take() {
                self.dock = prev;
            }
            self.graph.request_fit();
        }
        self.bump();
    }

    /// Returns the bidirectional collapse state of an internal 2-pane splitter.
    fn splitter_collapse(&self, kind: SplitterKind) -> PaneCollapse {
        match kind {
            SplitterKind::Graph => {
                if self.graph_canvas_collapsed {
                    PaneCollapse::First
                } else if self.graph_params_collapsed {
                    PaneCollapse::Second
                } else {
                    PaneCollapse::None
                }
            }
            SplitterKind::Capsule => {
                if self.capsule_tree_collapsed {
                    PaneCollapse::First
                } else if self.capsule_view_collapsed {
                    PaneCollapse::Second
                } else {
                    PaneCollapse::None
                }
            }
            SplitterKind::Debug => self.debug_collapse,
            SplitterKind::Session => self.session_collapse,
        }
    }

    /// Sets the bidirectional collapse state of an internal 2-pane splitter
    /// (`First`, `Second`, or `None` to restore both panes at the saved ratio).
    fn set_splitter_collapse(&mut self, kind: SplitterKind, side: PaneCollapse) {
        if self.splitter_collapse(kind) == side {
            return;
        }
        match kind {
            SplitterKind::Graph => {
                self.graph_canvas_collapsed = side == PaneCollapse::First;
                self.graph_params_collapsed = side == PaneCollapse::Second;
                if self.graph_canvas_collapsed {
                    self.graph.clear_viewport();
                    self.graph_drag = None;
                }
                if side != PaneCollapse::First {
                    self.graph_tool_solo = false;
                    if let Some(prev) = self.prev_dock_before_solo.take() {
                        self.dock = prev;
                    }
                }
                if self.graph_params_collapsed {
                    self.param_edit = None;
                    self.param_popover = None;
                    self.scrub = None;
                }
                self.graph.request_fit();
            }
            SplitterKind::Capsule => {
                self.capsule_tree_collapsed = side == PaneCollapse::First;
                self.capsule_view_collapsed = side == PaneCollapse::Second;
            }
            SplitterKind::Debug => {
                self.debug_collapse = side;
            }
            SplitterKind::Session => {
                self.session_collapse = side;
            }
        }
        self.bump();
    }

    /// Automatically focuses the `TOOL` workbench when the user selects a node
    /// (or folded subgraph) whose Kernel carries an explicit `@tool` annotation.
    pub(super) fn auto_focus_tool_for_node(
        &mut self,
        session: &entelechy_session::Session,
        node_id: &str,
    ) {
        let Some(graph) = session.graph() else {
            return;
        };
        let is_tool = if let Some(pfx) = node_id.strip_prefix("grp:") {
            let dot_pfx = format!("{pfx}.");
            graph
                .nodes
                .iter()
                .filter(|n| n.id.0.starts_with(&dot_pfx))
                .any(|n| session.kernel_ui_meta(&n.kernel).is_tool)
        } else {
            graph
                .nodes
                .iter()
                .find(|n| &*n.id.0 == node_id)
                .is_some_and(|n| session.kernel_ui_meta(&n.kernel).is_tool)
        };
        if is_tool {
            self.graph_pane_mode = GraphPaneMode::Tool;
            self.graph_params_collapsed = false;
        }
    }

    /// Active contextual right-pane mode inside `GRAPH` (`Params` or `Kernel`).
    pub fn graph_pane_mode(&self) -> GraphPaneMode {
        self.graph_pane_mode
    }

    /// Switches the `GRAPH` right pane between live `Params` and read-only `Kernel` source.
    pub fn set_graph_pane_mode(&mut self, mode: GraphPaneMode) {
        let changed = self.graph_pane_mode != mode || self.graph_params_collapsed;
        self.graph_pane_mode = mode;
        self.graph_params_collapsed = false;
        if mode == GraphPaneMode::Kernel {
            self.param_edit = None;
            self.param_popover = None;
            self.scrub = None;
        } else if mode == GraphPaneMode::Tool {
            self.param_popover = None;
        }
        if changed {
            self.bump();
        }
    }

    /// Explicitly sets whether the `GRAPH` Parameter Pane is folded to the edge.
    pub fn set_graph_params_collapsed(&mut self, collapsed: bool) {
        if self.graph_params_collapsed != collapsed {
            self.graph_params_collapsed = collapsed;
            if collapsed {
                self.graph_canvas_collapsed = false;
                self.graph_tool_solo = false;
                self.param_edit = None;
                self.param_popover = None;
                self.scrub = None;
                self.splitter_drag = None;
            }
            self.graph.request_fit();
            self.bump();
        }
    }

    /// Whether the Studio Inspector is currently maximized to fill the window.
    pub fn is_maximized(&self) -> bool {
        self.open && self.maximized
    }

    /// Whether the user is actively dragging a split-docked panel's resize edge
    /// (in [`DockBlend::Overlay`] mode the scene viewport stays full-window so
    /// no resize dimension freezing is needed).
    pub fn is_resizing_dock(&self) -> bool {
        self.open
            && self.panel_resize.is_some()
            && self.dock != InspectorDock::Float
            && self.dock_blend == DockBlend::Split
            && !self.maximized
    }

    /// Whether the user is actively scrubbing a live scene parameter slider.
    pub fn is_param_scrubbing(&self) -> bool {
        self.scrub.is_some()
    }

    /// Synchronizes modifier key states (`Shift`, `Ctrl/Cmd`) from the host shell.
    pub fn set_modifiers(&mut self, shift: bool, ctrl_or_meta: bool) {
        self.shift_held = shift;
        self.ctrl_held = ctrl_or_meta;
    }

    /// Synchronizes `Alt/Option` modifier state for opt-in `Alt+wheel` param nudging
    /// (keeping plain wheel strictly scroll-first over long parameter lists).
    pub fn set_alt_held(&mut self, held: bool) {
        self.alt_held = held;
    }

    /// Synchronizes `Space` pan-mode hold state for Blender/Pixel-Composer canvas panning.
    pub fn set_space_held(&mut self, held: bool) {
        if self.space_held != held {
            self.space_held = held;
            if self.open && self.tab == InspectorTab::Graph && !self.graph_canvas_collapsed {
                self.bump_canvas();
            }
        }
    }

    /// Enables or disables touch-ergonomic mode (wider finger hit targets,
    /// single-finger empty-canvas pan, portrait-friendly drawer sizing).
    pub fn set_touch_mode(&mut self, touch: bool) {
        if self.touch_mode != touch {
            self.touch_mode = touch;
            self.graph.set_touch_mode(touch);
            self.bump();
        }
    }

    /// Whether touch-ergonomic mode is currently active.
    pub fn is_touch_mode(&self) -> bool {
        self.touch_mode
    }

    /// Pans the active `GRAPH` canvas by `(dx_px, dy_px)` physical pixels
    /// (for two-finger touch panning without mutating node selection).
    pub fn pan_graph_by(&mut self, dx_px: f64, dy_px: f64) -> bool {
        if !self.open || self.tab != InspectorTab::Graph || self.graph_canvas_collapsed {
            return false;
        }
        let s = self.layout.scale.max(1);
        self.last_graph_wheel = clock_now();
        self.graph.pan_by(dx_px, dy_px, s);
        self.bump_canvas();
        true
    }

    /// Smoothly zooms the active `GRAPH` canvas around physical window
    /// coordinates `(px, py)` by multiplicative `factor` (two-finger pinch or
    /// trackpad pinch-to-zoom).
    pub fn zoom_graph_by(&mut self, px: f64, py: f64, factor: f32) -> bool {
        if !self.open
            || self.tab != InspectorTab::Graph
            || self.graph_canvas_collapsed
            || !self.contains_point(px, py)
        {
            return false;
        }
        let Some(bounds) = self.layout.bounds else {
            return false;
        };
        let lx = (px - bounds.x as f64).max(0.0);
        let ly = (py - bounds.y as f64).max(0.0);
        self.last_graph_wheel = clock_now();
        self.graph
            .zoom_by_factor(lx, ly, factor, self.layout.scale.max(1));
        self.bump_canvas();
        true
    }

    /// Whether a pure UI-geometry gesture is actively in flight (graph pan or
    /// node drag, box selection, wire drag/cut, recent graph zoom wheel, panel
    /// drag/resize, splitter drag, or scrollbar drag — explicitly excluding
    /// live parameter scrubs so scene parameter edits always render live).
    pub fn is_ui_gesture_active(&self) -> bool {
        self.graph_drag.is_some()
            || self.graph.wire_drag().is_some()
            || self.graph.box_select().is_some()
            || self.graph.wire_cut().is_some()
            || self.panel_drag.is_some()
            || self.panel_resize.is_some()
            || self.splitter_drag.is_some()
            || self.scroll_drag.is_some()
            || self.opacity_drag.is_some()
            || self.capsule_editor_selecting
            || self
                .last_graph_wheel
                .is_some_and(|at| at.elapsed() < GRAPH_WHEEL_COOLDOWN)
    }

    /// Toggles full-window maximized Studio mode.
    pub fn toggle_maximize(&mut self) {
        self.open = true;
        self.maximized = !self.maximized;
        self.panel_drag = None;
        self.panel_resize = None;
        self.splitter_drag = None;
        self.opacity_drag = None;
        self.graph.request_fit();
        self.bump();
    }

    /// Explicitly sets maximized mode and ensures the panel is open.
    pub fn set_maximized(&mut self, max: bool) {
        self.open = true;
        if self.maximized != max {
            self.maximized = max;
            self.panel_drag = None;
            self.panel_resize = None;
            self.splitter_drag = None;
            self.graph.request_fit();
        }
        self.bump();
    }

    /// Computes the exact physical pixel `(ox, oy, width, height)` of the expanded
    /// Inspector panel inside a `(win_w, win_h)` window at `scale`.
    pub fn drawer_rect(&self, win_w: u32, win_h: u32, scale: u32) -> (u32, u32, u32, u32) {
        let s = scale.max(1);
        let active_drag = self.panel_drag.filter(|d| d.moved);
        if self.maximized && active_drag.is_none() {
            return (0, 0, win_w, win_h);
        }
        let visual_dock = if active_drag.is_some() {
            InspectorDock::Float
        } else {
            self.dock
        };
        let compact_tool =
            self.tab == InspectorTab::Graph && self.graph_canvas_collapsed && self.graph_tool_solo;
        let active_resize = self.panel_resize.is_some();
        match visual_dock {
            InspectorDock::Right => {
                let min_w = if active_resize { 155 * s } else { 200 * s };
                let max_w = win_w.max(min_w);
                let w = if compact_tool {
                    (246 * s).min(win_w)
                } else {
                    ((self.side_w_logical * s as f32).round() as u32)
                        .clamp(min_w, max_w)
                        .min(win_w)
                };
                (win_w.saturating_sub(w), 0, w, win_h)
            }
            InspectorDock::Left => {
                let min_w = if active_resize { 155 * s } else { 200 * s };
                let max_w = win_w.max(min_w);
                let w = if compact_tool {
                    (246 * s).min(win_w)
                } else {
                    ((self.side_w_logical * s as f32).round() as u32)
                        .clamp(min_w, max_w)
                        .min(win_w)
                };
                (0, 0, w, win_h)
            }
            InspectorDock::Bottom => {
                let portrait_phone = win_w < 520 * s && win_h > win_w;
                let min_h = if active_resize { 92 * s } else { 120 * s };
                let max_h = win_h.max(min_h);
                let default_h =
                    ((win_h as f32) * if portrait_phone { 0.54 } else { 0.40 }).round() as u32;
                let desired = self
                    .bottom_h_logical
                    .map(|lh| (lh * s as f32).round() as u32)
                    .unwrap_or_else(|| default_h.max(192 * s));
                let h = desired.clamp(min_h, max_h).min(win_h);
                (0, win_h.saturating_sub(h), win_w, h)
            }
            InspectorDock::Float => {
                let max_w = win_w.max(240 * s).min(win_w);
                let max_h = win_h.max(200 * s).min(win_h);
                let w = ((self.float_w_logical * s as f32).round() as u32)
                    .clamp(280 * s, max_w)
                    .min(win_w);
                let h = ((self.float_h_logical * s as f32).round() as u32)
                    .clamp(200 * s, max_h)
                    .min(win_h);
                let (fx, fy) = self
                    .float_pos_logical
                    .map(|(lx, ly)| {
                        (
                            (lx * s as f32).round().max(0.0) as u32,
                            (ly * s as f32).round().max(0.0) as u32,
                        )
                    })
                    .unwrap_or_else(|| (win_w.saturating_sub(w + 24 * s), 28 * s));
                let cx = fx.min(win_w.saturating_sub(w));
                let cy = fy.min(win_h.saturating_sub(h));
                (cx, cy, w, h)
            }
        }
    }

    /// Returns the viewport rectangle reserved for the live 3D scene inside
    /// `(win_w, win_h)`.
    ///
    /// In [`DockBlend::Overlay`] (default) or [`InspectorDock::Float`], the
    /// live Player fills 100% of `(win_w, win_h)` behind the translucent docked
    /// Studio drawer with zero letterboxing, zero `window()` dimension jumps,
    /// and zero `<~` stateful buffer reallocation.
    ///
    /// In [`DockBlend::Split`], docked edges inset the scene into a non-overlapping
    /// 2-pane layout; when bottom-docked, the top pane preserves the window's
    /// natural aspect ratio centered horizontally so fixed-height 3D render
    /// pipelines never get squashed into ultra-wide strips.
    pub fn scene_viewport(&self, win_w: u32, win_h: u32, scale: u32) -> entelechy_stage::Placement {
        let full = entelechy_stage::Placement {
            x: 0,
            y: 0,
            width: win_w,
            height: win_h,
        };
        if !self.open || win_w == 0 || win_h == 0 {
            return full;
        }
        let active_drag = self.panel_drag.filter(|d| d.moved);
        if active_drag.is_some() {
            return full;
        }
        if self.maximized {
            return entelechy_stage::Placement::default();
        }
        if self.dock_blend == DockBlend::Overlay || self.dock == InspectorDock::Float {
            return full;
        }
        let (_, _, w, h) = self.drawer_rect(win_w, win_h, scale);
        match self.dock {
            InspectorDock::Right => entelechy_stage::Placement {
                x: 0,
                y: 0,
                width: win_w.saturating_sub(w),
                height: win_h,
            },
            InspectorDock::Left => entelechy_stage::Placement {
                x: w,
                y: 0,
                width: win_w.saturating_sub(w),
                height: win_h,
            },
            InspectorDock::Bottom => {
                let avail_h = win_h.saturating_sub(h);
                if avail_h == 0 {
                    return entelechy_stage::Placement::default();
                }
                let fit_w = ((u64::from(win_w) * u64::from(avail_h) + u64::from(win_h) / 2)
                    / u64::from(win_h))
                .clamp(1, u64::from(win_w)) as u32;
                let fit_x = win_w.saturating_sub(fit_w) / 2;
                entelechy_stage::Placement {
                    x: fit_x,
                    y: 0,
                    width: fit_w,
                    height: avail_h,
                }
            }
            InspectorDock::Float => full,
        }
    }

    /// Returns the unobstructed pane rectangle for multi-universe Stage tile
    /// grids: full window in [`DockBlend::Overlay`], or full-width top band
    /// when bottom-docked in [`DockBlend::Split`].
    pub fn stage_viewport(&self, win_w: u32, win_h: u32, scale: u32) -> entelechy_stage::Placement {
        if self.open
            && !self.maximized
            && self.dock_blend == DockBlend::Split
            && self.dock == InspectorDock::Bottom
            && self.panel_drag.filter(|d| d.moved).is_none()
            && win_w > 0
            && win_h > 0
        {
            let (_, _, _, h) = self.drawer_rect(win_w, win_h, scale);
            return entelechy_stage::Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h.saturating_sub(h),
            };
        }
        self.scene_viewport(win_w, win_h, scale)
    }

    /// Active visual layout mode inside the `GRAPH` tab (`Nebula`, `Ring`, `Flow`, or `Seed`).
    pub fn graph_mode(&self) -> GraphLayoutMode {
        self.graph.mode()
    }

    /// Switches the `GRAPH` visual layout mode and opens `GRAPH`.
    pub fn set_graph_mode(&mut self, mode: GraphLayoutMode) {
        self.open = true;
        self.tab = InspectorTab::Graph;
        self.cmd_focused = false;
        self.graph.set_mode(mode);
        self.bump();
    }

    /// Re-frames the whole Node Graph inside its canvas viewport.
    pub fn fit_graph(&mut self) {
        self.graph.request_fit();
        self.bump();
    }

    /// Whether node labels are currently displayed across all 4 graph layout modes.
    pub fn graph_labels_visible(&self) -> bool {
        self.graph.show_labels()
    }

    /// Toggles node names on or off across all 4 graph layout modes (hover always shows).
    pub fn toggle_graph_labels(&mut self) -> bool {
        let on = self.graph.toggle_labels();
        self.bump();
        on
    }

    /// Currently selected visible node ID in the Houdini Graph inspector.
    pub fn selected_graph_node(&self) -> Option<&str> {
        self.graph.selected()
    }

    /// Pulses node stars matching `kernel_id` when AI publishes or composes a kernel.
    pub fn mark_kernel_touched(&mut self, kernel_id: impl Into<String>) {
        self.graph.mark_kernel_touched(kernel_id);
        self.motion.pulse_ai(true);
        self.bump();
    }

    /// Switches the Inspector docking placement and ensures the panel is open.
    pub fn set_dock(&mut self, dock: InspectorDock) {
        self.open = true;
        self.dock = dock;
        self.maximized = false;
        self.panel_drag = None;
        self.panel_resize = None;
        self.splitter_drag = None;
        self.opacity_drag = None;
        self.graph.request_fit();
        if self.tab == InspectorTab::Session {
            self.cmd_focused = true;
        }
        self.bump();
    }

    /// Desired OS pointer cursor for the current hover or drag state.
    pub fn cursor_hint(&self) -> InspectorCursor {
        if self.opacity_drag.is_some() || self.scrub.is_some() {
            return InspectorCursor::ResizeEW;
        }
        if self.popover_is_dragging() {
            return InspectorCursor::Crosshair;
        }
        if let Some(sp) = self.splitter_drag {
            return if sp.wide {
                InspectorCursor::ResizeEW
            } else {
                InspectorCursor::ResizeNS
            };
        }
        if let Some(resize) = self.panel_resize {
            return match resize.edge {
                ResizeEdge::Left | ResizeEdge::Right => InspectorCursor::ResizeEW,
                ResizeEdge::Top => InspectorCursor::ResizeNS,
                ResizeEdge::BottomRight => InspectorCursor::ResizeNWSE,
            };
        }
        if self.graph.wire_drag().is_some() || self.graph.wire_cut().is_some() {
            return InspectorCursor::Crosshair;
        }
        if self.panel_drag.is_some() || self.graph_drag.is_some() {
            return InspectorCursor::Grabbing;
        }
        if self.capsule_editor_selecting {
            return InspectorCursor::Text;
        }
        if self.graph.box_select().is_some() {
            return InspectorCursor::Default;
        }
        if !self.open {
            return InspectorCursor::Default;
        }
        if self.tab == InspectorTab::Graph && !self.graph_canvas_collapsed {
            if self.graph.picker().is_some() || self.graph.context_menu().is_some() {
                return InspectorCursor::Default;
            }
            if self.graph.hovered_port().is_some() {
                return InspectorCursor::Crosshair;
            }
        }
        let Some((hx, hy)) = self.hover_pos else {
            return InspectorCursor::Default;
        };
        if let Some(pop_cursor) = self.popover_cursor_hint(hx, hy) {
            return pop_cursor;
        }
        match self.layout.hit_test(hx, hy) {
            Some(HitTarget::ResizeEdge(ResizeEdge::Left | ResizeEdge::Right))
            | Some(HitTarget::PaneSplitter { wide: true, .. })
            | Some(HitTarget::GlassOpacity)
            | Some(HitTarget::ParamScrub { .. })
            | Some(HitTarget::NodeParamScrub { .. })
            | Some(HitTarget::RecordFieldScrub { .. }) => InspectorCursor::ResizeEW,
            Some(HitTarget::ResizeEdge(ResizeEdge::Top))
            | Some(HitTarget::PaneSplitter { wide: false, .. }) => InspectorCursor::ResizeNS,
            Some(HitTarget::ResizeEdge(ResizeEdge::BottomRight)) => InspectorCursor::ResizeNWSE,
            Some(HitTarget::HeaderDrag) => InspectorCursor::Grab,
            Some(HitTarget::CapsuleEditorArea) => {
                if self.tab == InspectorTab::Capsule && self.capsule_editor.is_some() {
                    InspectorCursor::Text
                } else {
                    InspectorCursor::Default
                }
            }
            Some(HitTarget::SearchInputBox) => {
                if self.search_open {
                    InspectorCursor::Text
                } else {
                    InspectorCursor::Default
                }
            }
            Some(HitTarget::CmdInputBox) => {
                if self.tab == InspectorTab::Session {
                    InspectorCursor::Text
                } else {
                    InspectorCursor::Default
                }
            }
            Some(HitTarget::GraphCanvas) => {
                if self.tab == InspectorTab::Graph
                    && !self.graph_canvas_collapsed
                    && (self.space_held || self.graph.hovered().is_some())
                {
                    InspectorCursor::Grab
                } else {
                    InspectorCursor::Default
                }
            }
            _ => InspectorCursor::Default,
        }
    }

    /// Clears pointer hover state (e.g. when the pointer leaves the host window
    /// or the window loses focus) so hover highlights and custom cursors never stick.
    pub fn clear_hover(&mut self) -> bool {
        let mut changed = self.hover_pos.take().is_some();
        changed |= self.graph.set_hovered_port(None);
        changed |= self.graph.set_hovered(None);
        changed |= self.graph.set_hovered_edge(None);
        if changed {
            self.bump();
        }
        changed
    }

    /// Whether the upgraded `DEBUG` telemetry tab is currently visible.
    pub fn wants_debug_telemetry(&self) -> bool {
        self.open && self.tab == InspectorTab::Debug
    }

    /// Whether the living `GRAPH` dataflow breathing animation should tick.
    pub fn wants_graph_animation(&self) -> bool {
        self.open
            && self.tab == InspectorTab::Graph
            && !self.graph_canvas_collapsed
            && self.param_popover.is_none()
            && self.splitter_drag.is_none()
            && self.panel_resize.is_none()
    }

    /// Whether any idle Studio seam (dock edge, splitter, or collapsed pane
    /// edge + fold chevron) is ready for lightweight ambient breathing updates.
    pub fn wants_seam_breathing(&self) -> bool {
        self.open
            && !self.breathing_seams.is_empty()
            && self.param_popover.is_none()
            && self.splitter_drag.is_none()
            && self.panel_resize.is_none()
    }

    /// Whether the pointer is currently hovering a scrubbable or stepped
    /// parameter control (so `Alt+Wheel` continues nudging that parameter while
    /// `Alt+Wheel` everywhere else zooms the Player Backdrop).
    pub fn is_hovering_param_row(&self) -> bool {
        if !self.open || self.param_popover.is_some() {
            return self.param_popover.is_some();
        }
        let Some((hx, hy)) = self.hover_pos else {
            return false;
        };
        matches!(
            self.layout.hit_test(hx, hy),
            Some(
                HitTarget::ParamScrub { .. }
                    | HitTarget::NodeParamScrub { .. }
                    | HitTarget::RecordFieldScrub { .. }
                    | HitTarget::ParamStepInt { .. }
                    | HitTarget::NodeParamStepInt { .. }
                    | HitTarget::RecordFieldStepInt { .. }
                    | HitTarget::ParamOpenDropdown { .. }
                    | HitTarget::ParamOpenColor { .. }
                    | HitTarget::ParamOpenXyPad { .. }
                    | HitTarget::ParamOpenDirSphere { .. }
                    | HitTarget::ParamOpenMatrix { .. }
            )
        )
    }

    /// Whether the Inspector currently owns keyboard focus.
    pub fn wants_keyboard(&self) -> bool {
        self.open
            && (self.search_focused
                || self.cmd_focused
                || self.param_edit.is_some()
                || self.popover_wants_keyboard()
                || (self.tab == InspectorTab::Capsule && self.capsule_editor.is_some())
                || (self.tab == InspectorTab::Graph
                    && !self.graph_canvas_collapsed
                    && self.graph.picker().is_some()))
    }

    /// Whether the unified Studio Search bar (`Ctrl/Cmd+F`) is currently visible.
    pub fn is_search_open(&self) -> bool {
        self.open && self.search_open
    }

    /// Current Studio Search query text.
    pub fn search_query(&self) -> &str {
        &self.search_query
    }

    /// Opens the Inspector (if collapsed) and focuses the unified Studio Search
    /// bar (`Ctrl/Cmd+F`). When editing code with a single-line selection,
    /// seeds the search query from that selection automatically.
    pub fn open_search(&mut self) {
        self.open = true;
        self.search_open = true;
        self.search_focused = true;
        self.cmd_focused = false;
        self.param_edit = None;
        self.scrub = None;
        if self.tab == InspectorTab::Capsule
            && let Some(ed) = &self.capsule_editor
            && let Some(sel) = ed.selected_text()
            && !sel.contains('\n')
            && !sel.trim().is_empty()
            && sel.chars().count() <= 64
        {
            self.search_query = sel;
            self.search_match_idx = 0;
        }
        self.search_cursor = self.search_query.chars().count();
        self.bump();
    }

    /// Closes the unified Studio Search bar and clears its active filter.
    pub fn close_search(&mut self) {
        if self.search_open || self.search_focused || !self.search_query.is_empty() {
            self.search_open = false;
            self.search_focused = false;
            self.search_query.clear();
            self.search_cursor = 0;
            self.search_match_idx = 0;
            self.graph.set_search_query("");
            self.bump();
        }
    }

    /// Toggles the unified Studio Search bar open/closed.
    pub fn toggle_search(&mut self) {
        if self.search_open {
            self.close_search();
        } else {
            self.open_search();
        }
    }

    /// Collapses or expands the left file tree pane inside `CAPSULE`.
    pub fn toggle_capsule_tree(&mut self) {
        let next = if self.capsule_tree_collapsed {
            PaneCollapse::None
        } else {
            PaneCollapse::First
        };
        if next != PaneCollapse::None {
            self.splitter_drag = None;
        }
        self.set_splitter_collapse(SplitterKind::Capsule, next);
    }

    /// Collapses or expands one category group inside the `CAPSULE` file tree.
    pub(super) fn toggle_capsule_group(&mut self, group_id: u8) {
        if !self.capsule_folded_groups.remove(&group_id) {
            self.capsule_folded_groups.insert(group_id);
        }
        self.bump();
    }

    /// Steps to the next or previous search match for the active Studio tab.
    pub(super) fn step_search(
        &mut self,
        session: &entelechy_session::Session,
        forward: bool,
        advance: bool,
    ) {
        match self.tab {
            InspectorTab::Capsule => self.step_capsule_search(forward, advance),
            InspectorTab::Graph => self.step_graph_search(session, forward, advance),
            InspectorTab::Debug => {
                self.debug_preview_scroll = 0;
            }
            InspectorTab::Session => {
                self.cmd_scroll_from_bottom = 0;
            }
        }
        self.bump();
    }

    /// Whether an active parameter scrub, splitter drag, graph drag, or scrollbar drag is in progress.
    pub fn is_scrubbing(&self) -> bool {
        self.scrub.is_some()
            || self.popover_is_dragging()
            || self.scroll_drag.is_some()
            || self.graph_drag.is_some()
            || self.graph.wire_drag().is_some()
            || self.graph.box_select().is_some()
            || self.graph.wire_cut().is_some()
            || self.splitter_drag.is_some()
            || self.opacity_drag.is_some()
    }

    pub(super) fn cmd_popup_visible(&self) -> bool {
        (!self.cmd_input.is_empty() && !self.cmd_popup_dismissed) || self.cmd_catalog_forced
    }

    /// Monotonic visual revision counter covering all Inspector & Graph changes.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Monotonic revision counter bumped only when outer chrome/tabs/params change
    /// (unchanged during pure graph canvas pan/zoom/node-drag/hover).
    pub fn chrome_revision(&self) -> u64 {
        self.chrome_revision
    }

    /// Monotonic revision counter bumped when the inner `GRAPH` canvas changes.
    pub fn canvas_revision(&self) -> u64 {
        self.canvas_revision
    }

    fn motion_targets(&self) -> MotionTargets {
        let now = clock_now();
        let hover_edge = self.hover_pos.is_some_and(|(hx, hy)| {
            self.layout
                .hits
                .iter()
                .any(|(r, t)| matches!(t, HitTarget::ResizeEdge(_)) && r.contains(hx, hy))
        });
        let hover_splitter = self.hover_pos.is_some_and(|(hx, hy)| {
            self.layout
                .hits
                .iter()
                .any(|(r, t)| matches!(t, HitTarget::PaneSplitter { .. }) && r.contains(hx, hy))
        });
        let hover_scroll = self.hover_pos.is_some_and(|(hx, hy)| {
            self.layout
                .hits
                .iter()
                .any(|(r, t)| matches!(t, HitTarget::Scrollbar(_)) && r.contains(hx, hy))
        });
        let hover_pill = !self.open
            && self
                .layout
                .bounds
                .is_some_and(|b| self.hover_pos.is_some_and(|(hx, hy)| b.contains(hx, hy)));
        let drag_edge = self.panel_resize.is_some();
        let drag_splitter = self.splitter_drag.is_some();
        let drag_scroll = self.scroll_drag.is_some();
        let hold_scroll = self.motion.scroll_hold_active(now);
        MotionTargets {
            open: self.open,
            edge_hover: if self.open && (hover_edge || drag_edge) {
                1.0
            } else {
                0.0
            },
            edge_drag: if self.open && drag_edge { 1.0 } else { 0.0 },
            splitter_hot: if self.open && (hover_splitter || drag_splitter) {
                1.0
            } else {
                0.0
            },
            scroll_vis: if self.open && (hover_scroll || drag_scroll || hold_scroll) {
                1.0
            } else {
                0.0
            },
            pill_hover: if hover_pill { 1.0 } else { 0.0 },
            agent_working: self.has_working_agent,
        }
    }

    /// Whether any AI-touched param, node flash, or micro-motion envelope is still active.
    pub fn has_active_flash(&self) -> bool {
        let now = clock_now();
        (!self.graph_canvas_collapsed && self.graph.has_active_flash())
            || self.motion.is_active(self.motion_targets(), now)
            || now.is_some_and(|now| {
                self.param_ai_touch
                    .values()
                    .any(|t| now.since(*t) < AI_TOUCH_FLASH)
            })
    }

    /// Advances damped UI micro-motion, prunes expired AI-touch flashes, and
    /// bumps revisions only when visual state actually changed.
    pub fn tick(&mut self) {
        let now = clock_now();
        let targets = self.motion_targets();
        let dt_s = match (self.motion.last_tick, now) {
            (Some(prev), Some(curr)) => curr.since(prev).as_secs_f32(),
            _ => 1.0 / 60.0,
        };
        self.motion.last_tick = now;
        self.motion.ticked_by_host = true;
        let motion_changed = self.motion.advance(targets, dt_s);

        let graph_changed = self.graph.tick();
        let mut param_changed = false;
        if !self.param_ai_touch.is_empty()
            && let Some(now) = now
        {
            let before = self.param_ai_touch.len();
            self.param_ai_touch
                .retain(|_, at| now.since(*at) < AI_TOUCH_FLASH);
            param_changed = self.param_ai_touch.len() != before;
        }
        if param_changed || motion_changed {
            self.bump();
        } else if graph_changed
            && self.open
            && self.tab == InspectorTab::Graph
            && !self.graph_canvas_collapsed
        {
            self.bump_canvas();
        }
    }

    /// Toggles the Inspector drawer open or collapsed.
    pub fn toggle(&mut self) {
        if self.open {
            self.close();
        } else {
            self.open = true;
            if self.tab == InspectorTab::Session {
                self.cmd_focused = true;
            }
            self.bump();
        }
    }

    /// Expands the Inspector drawer onto `tab`.
    pub fn open_tab(&mut self, tab: InspectorTab) {
        if tab == InspectorTab::Capsule && (!self.open || self.tab != InspectorTab::Capsule) {
            self.invalidate_disk_capsule_cache();
        }
        self.open = true;
        self.tab = tab;
        self.param_edit = None;
        self.param_popover = None;
        self.scrub = None;
        self.search_focused = false;
        self.search_match_idx = 0;
        self.cmd_focused = tab == InspectorTab::Session;
        self.bump();
    }

    /// Opens `tab`, or collapses if already open on `tab`.
    pub fn toggle_tab(&mut self, tab: InspectorTab) {
        if self.open && self.tab == tab {
            self.close();
        } else {
            self.open_tab(tab);
        }
    }

    /// Collapses the Inspector drawer and releases keyboard/drag captures.
    pub fn close(&mut self) {
        if self.open
            || self.search_focused
            || self.cmd_focused
            || self.param_edit.is_some()
            || self.param_popover.is_some()
            || self.scrub.is_some()
            || self.scroll_drag.is_some()
            || self.opacity_drag.is_some()
            || self.capsule_editor_selecting
            || self.panel_drag.is_some()
            || self.panel_resize.is_some()
            || self.splitter_drag.is_some()
            || self.graph_drag.is_some()
        {
            self.open = false;
            self.search_focused = false;
            self.cmd_focused = false;
            self.param_edit = None;
            self.param_popover = None;
            self.scrub = None;
            self.scroll_drag = None;
            self.opacity_drag = None;
            self.motion.scroll_active_at = None;
            self.panel_drag = None;
            self.panel_resize = None;
            self.splitter_drag = None;
            self.graph_drag = None;
            self.cmd_catalog_forced = false;
            self.cmd_popup_dismissed = false;
            self.bump();
        }
    }

    /// Releases keyboard focus back to the 3D scene while keeping the drawer open.
    pub fn blur_keyboard(&mut self) {
        let closed_picker = self.graph.close_picker();
        let closed_menu = self.graph.close_context_menu();
        if self.search_focused
            || self.cmd_focused
            || self.param_edit.is_some()
            || self.param_popover.is_some()
            || closed_picker
            || closed_menu
        {
            self.search_focused = false;
            self.cmd_focused = false;
            self.param_edit = None;
            self.param_popover = None;
            self.cmd_catalog_forced = false;
            self.bump();
        }
    }

    /// Cancels any active drags (e.g. on window focus loss).
    pub fn cancel_drags(&mut self) {
        let mut changed = false;
        changed |= self.scrub.take().is_some();
        match &mut self.param_popover {
            Some(ParamPopover::Color(cp)) => {
                changed |= cp.drag.take().is_some();
            }
            Some(ParamPopover::XyPad(xy)) => {
                changed |= std::mem::take(&mut xy.dragging);
            }
            Some(ParamPopover::DirSphere(ds)) => {
                changed |= std::mem::take(&mut ds.dragging);
            }
            Some(ParamPopover::Matrix(mp)) => {
                changed |= mp.drag.take().is_some();
            }
            _ => {}
        }
        changed |= self.opacity_drag.take().is_some();
        changed |= self.scroll_drag.take().is_some();
        if self.capsule_editor_selecting {
            self.capsule_editor_selecting = false;
            changed = true;
        }
        changed |= self.panel_drag.take().is_some();
        changed |= self.panel_resize.take().is_some();
        changed |= self.splitter_drag.take().is_some();
        changed |= self.graph_drag.take().is_some();
        self.graph.set_node_dragging(false);
        changed |= self.graph.cancel_wire_drag();
        changed |= self.graph.cancel_box_select();
        changed |= self.graph.cancel_wire_cut();
        let _ = self.graph.take_splice_target();
        self.space_held = false;
        self.shift_held = false;
        self.ctrl_held = false;
        self.alt_held = false;
        if changed {
            self.bump();
        }
    }

    /// Records one evaluated frame duration (in ms) into the `DEBUG`
    /// zero-allocation oscilloscope ring buffer.
    #[inline]
    pub fn record_frame_sample(&mut self, ms: f32) {
        self.frame_wave.push(ms);
    }

    /// Monotonic revision of the `DEBUG` frame-time oscilloscope buffer.
    #[inline]
    pub fn frame_wave_rev(&self) -> u64 {
        self.frame_wave.rev()
    }

    /// Opens the live in-place `.ent` / `.esn` code editor on the active
    /// `CAPSULE` document when writable.
    pub fn open_capsule_editor(&mut self, session: &entelechy_session::Session) -> bool {
        self.start_capsule_edit(session)
    }

    /// Replaces the open `CAPSULE` live editor buffer text (used by tests & tools).
    pub fn replace_capsule_editor_text(&mut self, text: &str) {
        if let Some(ed) = &mut self.capsule_editor {
            ed.lines = text
                .split('\n')
                .map(|l| l.trim_end_matches('\r').to_owned())
                .collect();
            if ed.lines.is_empty() {
                ed.lines.push(String::new());
            }
            ed.cursor_line = 0;
            ed.cursor_col = 0;
            ed.anchor = None;
            ed.follow_cursor = true;
            ed.break_undo_group();
            ed.mark_diff_stale();
            self.bump();
        }
    }

    #[cfg(test)]
    pub(crate) fn capsule_editor_text(&self) -> Option<String> {
        self.capsule_editor.as_ref().map(|ed| ed.text())
    }

    #[cfg(test)]
    pub(crate) fn capsule_editor_relative(&self) -> Option<&str> {
        self.capsule_editor.as_ref().map(|ed| ed.relative.as_str())
    }

    #[cfg(test)]
    pub(crate) fn capsule_editor_scroll_y(&self) -> Option<usize> {
        self.capsule_editor.as_ref().map(|ed| ed.scroll_y)
    }

    #[cfg(test)]
    pub(crate) fn test_hit_center_scene_capsule(&self, rel: &str) -> Option<(u32, u32)> {
        self.layout.hits.iter().find_map(|(r, t)| match t {
            HitTarget::SelectCapsuleItem(path) if path == rel => {
                Some((r.x + r.w / 2, r.y + r.h / 2))
            }
            _ => None,
        })
    }

    #[cfg(test)]
    pub(crate) fn test_hit_center_capsule_editor(&self) -> Option<(u32, u32)> {
        self.layout.hits.iter().find_map(|(r, t)| {
            matches!(t, HitTarget::CapsuleEditorArea).then_some((r.x + r.w / 2, r.y + r.h / 2))
        })
    }

    /// Commits the open `CAPSULE` editor together with any other dirty stashed
    /// file drafts in one atomic all-or-nothing Session transaction (`Ctrl+S` / `[apply]`).
    pub(super) fn apply_capsule_edits(
        &mut self,
        session: &mut entelechy_session::Session,
    ) -> InspectorAction {
        let Some(mut active) = self.capsule_editor.take() else {
            return InspectorAction::Consumed;
        };
        let extra_dirty: Vec<String> = self
            .capsule_drafts
            .iter()
            .filter(|(k, ed)| *k != &active.relative && ed.is_dirty())
            .map(|(k, _)| k.clone())
            .collect();

        if extra_dirty.is_empty() {
            let res = active.apply_to_session(session);
            let rel = active.relative.clone();
            if res.is_ok() {
                self.capsule_drafts.remove(&rel);
            }
            self.capsule_editor = Some(active);
            self.capsule_cache = None;
            self.kernel_view_cache = None;
            self.bump();
            return match res {
                Ok(summary) => InspectorAction::GraphEdited {
                    summary,
                    committed: true,
                },
                Err(err) => InspectorAction::GraphEditRejected(err),
            };
        }

        // Atomic multi-file batch commit across all dirty drafts + active buffer.
        #[cfg(feature = "documents")]
        {
            let started = clock_now();
            let mut batch: Vec<(std::path::PathBuf, String)> = Vec::new();
            let mut batch_rels: Vec<(std::path::PathBuf, String)> = Vec::new();
            if active.is_dirty() {
                let p = active.target_path(session);
                batch.push((p.clone(), active.text()));
                batch_rels.push((p, active.relative.clone()));
            }
            for key in &extra_dirty {
                if let Some(draft) = self.capsule_drafts.get(key) {
                    let p = draft.target_path(session);
                    batch.push((p.clone(), draft.text()));
                    batch_rels.push((p, draft.relative.clone()));
                }
            }
            let count = batch.len();
            if count == 0 {
                let msg = format!("{} already up to date", active.relative);
                active.status_ok = Some(msg.clone());
                active.status_warn = false;
                self.capsule_editor = Some(active);
                self.bump();
                return InspectorAction::GraphEdited {
                    summary: msg,
                    committed: false,
                };
            }
            match session.apply_documents_batch(&batch) {
                Ok(()) => {
                    let ms_tag = started
                        .map(|t| format!(" · {:.1} ms", t.elapsed().as_secs_f32() * 1000.0))
                        .unwrap_or_default();
                    let noun = if count == 1 { "file" } else { "files" };
                    let summary = format!("hot-swapped {count} {noun}{ms_tag}");
                    active.mark_committed(summary.clone());
                    self.capsule_drafts.clear();
                    self.capsule_editor = Some(active);
                    self.capsule_cache = None;
                    self.kernel_view_cache = None;
                    self.bump();
                    InspectorAction::GraphEdited {
                        summary,
                        committed: true,
                    }
                }
                Err((offending_path, diag)) => {
                    // If a stashed draft caused the compiler refusal, switch straight to it.
                    let offending_rel = offending_path.as_deref().and_then(|op| {
                        let op_norm = op.to_string_lossy().replace('\\', "/");
                        batch_rels.iter().find_map(|(bp, rel)| {
                            let bp_norm = bp.to_string_lossy().replace('\\', "/");
                            (bp == op || op_norm.ends_with(rel) || bp_norm == op_norm)
                                .then(|| rel.clone())
                        })
                    });
                    if let Some(bad_rel) = offending_rel
                        && bad_rel != active.relative
                        && let Some(mut bad_ed) = self.capsule_drafts.remove(&bad_rel)
                    {
                        if active.is_dirty() {
                            self.capsule_drafts.insert(active.relative.clone(), active);
                        }
                        bad_ed.set_error(diag.clone());
                        self.selected_capsule_item = Some(bad_rel);
                        self.capsule_editor = Some(bad_ed);
                    } else {
                        active.set_error(diag.clone());
                        self.capsule_editor = Some(active);
                    }
                    self.bump();
                    InspectorAction::GraphEditRejected(diag)
                }
            }
        }
        #[cfg(not(feature = "documents"))]
        {
            let msg = "live document editing is unavailable in bundle-only builds".to_owned();
            active.set_error(msg.clone());
            self.capsule_editor = Some(active);
            self.bump();
            InspectorAction::GraphEditRejected(msg)
        }
    }

    /// Returns the cached [`crate::graph_canvas::ProofBadge`] for `node_id`.
    #[inline]
    pub fn proof_badge(&self, node_id: &str) -> crate::graph_canvas::ProofBadge {
        self.graph.proof_badge(node_id)
    }

    /// Selects or clears the active node in the Node Graph canvas.
    pub fn select_graph_node(&mut self, node_id: Option<&str>) {
        self.graph.select(node_id.map(str::to_owned));
        self.bump();
    }

    /// Runs static proof-carrying interval analysis on one named node (or every
    /// compute node in the active graph when `target` is `None`), caching
    /// [`ProofCertificate`] summaries and lighting up Node Graph proof jewels.
    pub fn prove_nodes(
        &mut self,
        session: &entelechy_session::Session,
        target: Option<&str>,
    ) -> Result<String, String> {
        let graph = session
            .graph()
            .ok_or_else(|| "no active graph loaded".to_owned())?;
        if let Some(name) = target {
            let node = graph
                .nodes
                .iter()
                .find(|n| n.id.0.as_str() == name)
                .ok_or_else(|| format!("node `{name}` not found in graph"))?;
            let cert = self.proof_cache.prove(session, &node.kernel)?.clone();
            for other in &graph.nodes {
                if other.kernel == node.kernel {
                    self.graph
                        .set_proof_badge(&other.id.0, cert.generation, cert.badge);
                }
            }
            self.bump();
            return Ok(format!(
                "{}: {} · {}",
                node.id, cert.detail_line, cert.bounds_line
            ));
        }

        let mut proved_ok = 0usize;
        let mut caution = 0usize;
        let mut total = 0usize;
        for node in &graph.nodes {
            if session.runtime().kernel(&node.kernel).is_none() {
                continue;
            }
            if let Ok(cert) = self.proof_cache.prove(session, &node.kernel) {
                let badge = cert.badge;
                let generation = cert.generation;
                self.graph.set_proof_badge(&node.id.0, generation, badge);
                total += 1;
                match badge {
                    crate::graph_canvas::ProofBadge::Proved => proved_ok += 1,
                    crate::graph_canvas::ProofBadge::Caution => caution += 1,
                    crate::graph_canvas::ProofBadge::Unchecked => {}
                }
            }
        }
        self.bump();
        if total == 0 {
            Err("no provable IR kernels in active graph".to_owned())
        } else {
            Ok(format!(
                "proved {total} node(s): {proved_ok} safe · {caution} caution"
            ))
        }
    }

    /// Runs E-Graph equality-saturation optimization with formal equivalence
    /// proof and atomic hot-swap on `target` (or the currently selected node).
    pub fn optimize_node_egraph(
        &mut self,
        session: &mut entelechy_session::Session,
        target: Option<&str>,
    ) -> Result<String, String> {
        let node_name = target
            .map(str::to_owned)
            .or_else(|| self.graph.selected().map(str::to_owned))
            .ok_or_else(|| "select a compute node or pass `:opt <node>`".to_owned())?;
        let (kernel_id, siblings): (entelechy_kernel::KernelId, Vec<String>) = {
            let graph = session
                .graph()
                .ok_or_else(|| "no active graph loaded".to_owned())?;
            let node = graph
                .nodes
                .iter()
                .find(|n| n.id.0 == node_name)
                .ok_or_else(|| format!("node `{node_name}` not found in graph"))?;
            let k = node.kernel.clone();
            let sibs = graph
                .nodes
                .iter()
                .filter(|n| n.kernel == k)
                .map(|n| n.id.to_string())
                .collect();
            (k, sibs)
        };
        let (summary, badge) = self.proof_cache.optimize(session, &kernel_id)?;
        let new_gen = session
            .runtime()
            .kernel(&kernel_id)
            .map(|kv| kv.generation().0)
            .unwrap_or(0);
        for id in &siblings {
            self.graph.set_proof_badge(id, new_gen, badge);
        }
        self.kernel_view_cache = None;
        self.bump();
        Ok(format!("{node_name}: {summary}"))
    }

    /// Stores the latest `:solve` or MCP `op: "solve"` telemetry snapshot and
    /// expands the frosted Solve Basin Card in `SESSION`.
    pub fn set_solve_snapshot(&mut self, snap: crate::solve_ui::SolveSnapshot) {
        self.solve_snapshot = Some(snap);
        self.solve_card_collapsed = false;
        self.bump();
    }

    /// Dismisses the active Solve Basin Card. Returns `true` if one was visible.
    pub fn clear_solve_snapshot(&mut self) -> bool {
        if self.solve_snapshot.take().is_some() {
            self.solve_card_collapsed = false;
            self.bump();
            true
        } else {
            false
        }
    }

    /// Latest live `:solve` or MCP `op: "solve"` snapshot, if any.
    pub fn solve_snapshot(&self) -> Option<&crate::solve_ui::SolveSnapshot> {
        self.solve_snapshot.as_ref()
    }

    /// Clears transient drag/edit/scene-cache state after a scene or capsule switch
    /// while preserving the human's workspace layout (dock, splits, and collapsed panes).
    pub fn on_scene_switch(&mut self) {
        self.param_scroll = 0;
        self.kernel_scroll = 0;
        self.kernel_view_cache = None;
        self.proof_cache.clear();
        self.scene_param_ui_cache = None;
        self.selected_capsule_item = None;
        self.capsule_universe = None;
        self.capsule_tree_scroll = 0;
        self.capsule_view_scroll = 0;
        self.capsule_cache = None;
        self.capsule_editor = None;
        self.capsule_drafts.clear();
        self.capsule_editor_selecting = false;
        self.last_editor_click = None;
        self.last_code_view_click = None;
        self.last_tree_click = None;
        self.capsule_tree_search_cache = None;
        self.code_layout_cache = None;
        self.code_search_cache = None;
        self.folded_blocks.clear();
        self.capsule_count_cache = 0;
        self.search_open = false;
        self.search_focused = false;
        self.search_query.clear();
        self.search_cursor = 0;
        self.search_match_idx = 0;
        self.debug_preview_scroll = 0;
        self.frame_wave.clear();
        self.solve_snapshot = None;
        self.solve_card_collapsed = false;
        self.scrub = None;
        self.scroll_drag = None;
        self.panel_drag = None;
        self.panel_resize = None;
        self.splitter_drag = None;
        self.opacity_drag = None;
        self.graph_drag = None;
        self.last_graph_wheel = None;
        self.graph.on_scene_switch();
        self.param_edit = None;
        self.param_popover = None;
        self.folded_param_groups.clear();
        self.expanded_records.clear();
        self.param_ai_touch.clear();
        self.cmd_selected = 0;
        self.cmd_suggest_scroll = 0;
        self.cmd_navigated = false;
        self.cmd_catalog_forced = false;
        self.cmd_popup_dismissed = false;
        self.cmd_suggestions.clear();
        self.seen_mention_ids.clear();
        self.bump();
    }

    /// Opens `SESSION` with keyboard focus and prefills `prefix` (such as `"@agent "`)
    /// when the input box is currently empty.
    pub fn focus_session_mention(&mut self, prefix: &str) {
        self.open = true;
        self.tab = InspectorTab::Session;
        self.param_edit = None;
        self.scrub = None;
        self.cmd_focused = true;
        if self.cmd_input.trim().is_empty() {
            self.cmd_input = prefix.to_owned();
            self.cmd_cursor = self.cmd_input.chars().count();
        }
        self.cmd_catalog_forced = false;
        self.cmd_popup_dismissed = false;
        self.bump();
    }

    /// Appends any newly arrived shared-memory `@agent` mentions or AI replies
    /// into the unified `SESSION` stream in chronological order.
    pub fn sync_mentions(
        &mut self,
        mentions: &VecDeque<entelechy_stage::attention::MentionRecord>,
    ) {
        use entelechy_stage::attention::{MentionRole, MentionStatus};
        self.has_working_agent = mentions.iter().any(|m| {
            m.role == MentionRole::Human
                && matches!(m.status, MentionStatus::Pending | MentionStatus::Working)
        });
        self.mention_cache = mentions.iter().cloned().collect();
        let mut added = false;
        let mut newest_human_active = None;
        let mut newest_agent_reply: Option<(u64, Option<u64>)> = None;
        for m in mentions {
            if !self.seen_mention_ids.contains(&m.id) {
                self.seen_mention_ids.push(m.id);
                if self.seen_mention_ids.len() > 64 {
                    self.seen_mention_ids.remove(0);
                }
                self.stream.push_back(StreamEntry::Mention(m.id));
                while self.stream.len() > MAX_CONSOLE_LINES + MAX_PROTOCOL_EVENTS {
                    self.stream.pop_front();
                }
                if m.role == MentionRole::Human
                    && matches!(m.status, MentionStatus::Pending | MentionStatus::Working)
                {
                    newest_human_active = Some(m.id);
                } else if m.role == MentionRole::Agent {
                    newest_agent_reply = Some((m.id, m.reply_to));
                }
                added = true;
            }
        }
        if self.cmd_input.is_empty() && !self.cmd_popup_visible() {
            let matches_scope = |u: Option<&str>| -> bool {
                if self.session_scope_all {
                    return true;
                }
                let Some(active) = self.session_universe.as_deref() else {
                    return true;
                };
                u.unwrap_or("main").eq_ignore_ascii_case(active)
            };
            if let Some(hid) = newest_human_active {
                let u = mentions
                    .iter()
                    .find(|m| m.id == hid)
                    .and_then(|m| m.universe.as_deref());
                if matches_scope(u) {
                    // Immediately open the live streaming workbench for the prompt just sent.
                    self.selected_event = None;
                    self.selected_mention = Some(hid);
                    self.detail_scroll = 0;
                }
            } else if let Some((reply_id, reply_to)) = newest_agent_reply {
                let u = mentions
                    .iter()
                    .find(|m| m.id == reply_id)
                    .and_then(|m| m.universe.as_deref());
                // Seamlessly hand off from the live stream (or an idle detail pane)
                // to the finished reply without hijacking a manual older selection
                // or stealing focus from another universe.
                let follow_reply = matches_scope(u)
                    && self.selected_event.is_none()
                    && (self.selected_mention.is_none() || self.selected_mention == reply_to);
                if follow_reply {
                    self.selected_event = None;
                    self.selected_mention = Some(reply_id);
                    self.detail_scroll = 0;
                }
            }
        }
        if added {
            self.cmd_scroll_from_bottom = 0;
            self.bump();
        }
    }

    /// Active universe mirrored by `SESSION`, if set.
    pub fn session_universe(&self) -> Option<&str> {
        self.session_universe.as_deref()
    }

    /// Serializes the human's Studio workspace layout (open/maximized state,
    /// dock side & dimensions, floating geometry, active tab, skin theme, pane
    /// split ratios, collapsed rails, graph layout mode, and label toggle) into
    /// a compact key-value text payload so hosts that recreate sessions on drop
    /// (such as Web Player) preserve layout 1:1 with Native Rust Player.
    pub fn export_layout_state(&self) -> String {
        let dock = match self.dock {
            InspectorDock::Left => "left",
            InspectorDock::Bottom => "bottom",
            InspectorDock::Right => "right",
            InspectorDock::Float => "float",
        };
        let tab = match self.tab {
            InspectorTab::Capsule => "capsule",
            InspectorTab::Graph => "graph",
            InspectorTab::Debug => "debug",
            InspectorTab::Session => "session",
        };
        let pane = match self.graph_pane_mode {
            GraphPaneMode::Params => "params",
            GraphPaneMode::Tool => "tool",
            GraphPaneMode::Kernel => "kernel",
        };
        let mut out = format!(
            "open={}\n\
             maximized={}\n\
             dock={dock}\n\
             dock_blend={}\n\
             glass_opacity={:.3}\n\
             theme={}\n\
             tab={tab}\n\
             side_w={:.2}\n\
             float_w={:.2}\n\
             float_h={:.2}\n\
             capsule_split={:.4}\n\
             graph_split={:.4}\n\
             debug_split={:.4}\n\
             session_split={:.4}\n\
             capsule_tree_collapsed={}\n\
             capsule_view_collapsed={}\n\
             graph_canvas_collapsed={}\n\
             graph_tool_solo={}\n\
             graph_params_collapsed={}\n\
             debug_collapse={}\n\
             session_collapse={}\n\
             graph_pane={pane}\n\
             graph_mode={}\n\
             graph_labels={}\n\
             debug_images_only={}\n\
             session_scope_all={}\n",
            u8::from(self.open),
            u8::from(self.maximized),
            self.dock_blend.label(),
            self.glass_opacity,
            self.theme.label(),
            self.side_w_logical,
            self.float_w_logical,
            self.float_h_logical,
            self.capsule_split_ratio,
            self.graph_split_ratio,
            self.debug_split_ratio,
            self.session_split_ratio,
            u8::from(self.capsule_tree_collapsed),
            u8::from(self.capsule_view_collapsed),
            u8::from(self.graph_canvas_collapsed),
            u8::from(self.graph_tool_solo),
            u8::from(self.graph_params_collapsed),
            self.debug_collapse.label(),
            self.session_collapse.label(),
            self.graph.mode().label(),
            u8::from(self.graph.show_labels()),
            u8::from(self.debug_preview_images_only),
            u8::from(self.session_scope_all),
        );
        if let Some(bh) = self.bottom_h_logical {
            out.push_str(&format!("bottom_h={bh:.2}\n"));
        }
        if let Some((fx, fy)) = self.float_pos_logical {
            out.push_str(&format!("float_x={fx:.2}\nfloat_y={fy:.2}\n"));
        }
        out
    }

    /// Restores workspace layout previously produced by [`Self::export_layout_state`],
    /// preserving every dock, split, skin, tab, and graph preference across a
    /// scene or capsule switch without carrying over stale scene data.
    pub fn import_layout_state(&mut self, text: &str) {
        let mut float_x: Option<f32> = None;
        let mut float_y: Option<f32> = None;
        let mut changed = false;
        let parse_bool = |v: &str| matches!(v.trim(), "1" | "true");

        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let v = v.trim();
            match k.trim() {
                "open" => {
                    self.open = parse_bool(v);
                    changed = true;
                }
                "maximized" => {
                    self.maximized = parse_bool(v);
                    changed = true;
                }
                "dock" => {
                    if let Some(d) = InspectorDock::parse(v) {
                        self.dock = d;
                        changed = true;
                    }
                }
                "dock_blend" => {
                    if let Some(b) = DockBlend::parse(v) {
                        self.dock_blend = b;
                        changed = true;
                    }
                }
                "theme" => {
                    if let Some(t) = InspectorTheme::parse(v) {
                        self.theme = t;
                        changed = true;
                    }
                }
                "tab" => {
                    if let Some(t) = InspectorTab::parse(v) {
                        self.tab = t;
                        changed = true;
                    }
                }
                "side_w" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        self.side_w_logical = x.clamp(200.0, 2400.0);
                        changed = true;
                    }
                }
                "glass_opacity" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        self.glass_opacity = x.clamp(MIN_GLASS_OPACITY, 1.0);
                        changed = true;
                    }
                }
                "bottom_h" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        self.bottom_h_logical = Some(x.clamp(120.0, 1600.0));
                        changed = true;
                    }
                }
                "float_w" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        self.float_w_logical = x.clamp(280.0, 2400.0);
                        changed = true;
                    }
                }
                "float_h" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        self.float_h_logical = x.clamp(200.0, 1600.0);
                        changed = true;
                    }
                }
                "float_x" => {
                    if let Ok(x) = v.parse::<f32>()
                        && x.is_finite()
                    {
                        float_x = Some(x.max(0.0));
                    }
                }
                "float_y" => {
                    if let Ok(y) = v.parse::<f32>()
                        && y.is_finite()
                    {
                        float_y = Some(y.max(0.0));
                    }
                }
                "capsule_split" => {
                    if let Ok(r) = v.parse::<f32>()
                        && r.is_finite()
                    {
                        self.capsule_split_ratio = r.clamp(0.16, 0.65);
                        changed = true;
                    }
                }
                "graph_split" => {
                    if let Ok(r) = v.parse::<f32>()
                        && r.is_finite()
                    {
                        self.graph_split_ratio = r.clamp(0.22, 0.80);
                        changed = true;
                    }
                }
                "debug_split" => {
                    if let Ok(r) = v.parse::<f32>()
                        && r.is_finite()
                    {
                        self.debug_split_ratio = r.clamp(0.30, 0.72);
                        changed = true;
                    }
                }
                "session_split" => {
                    if let Ok(r) = v.parse::<f32>()
                        && r.is_finite()
                    {
                        self.session_split_ratio = r.clamp(0.28, 0.75);
                        changed = true;
                    }
                }
                "capsule_tree_collapsed" => {
                    self.capsule_tree_collapsed = parse_bool(v);
                    if self.capsule_tree_collapsed {
                        self.capsule_view_collapsed = false;
                    }
                    changed = true;
                }
                "capsule_view_collapsed" => {
                    self.capsule_view_collapsed = parse_bool(v);
                    if self.capsule_view_collapsed {
                        self.capsule_tree_collapsed = false;
                    }
                    changed = true;
                }
                "graph_canvas_collapsed" => {
                    self.graph_canvas_collapsed = parse_bool(v);
                    if self.graph_canvas_collapsed {
                        self.graph_params_collapsed = false;
                        self.graph.clear_viewport();
                    }
                    changed = true;
                }
                "graph_tool_solo" => {
                    self.graph_tool_solo = parse_bool(v) && self.graph_canvas_collapsed;
                    changed = true;
                }
                "graph_params_collapsed" => {
                    self.graph_params_collapsed = parse_bool(v);
                    if self.graph_params_collapsed {
                        self.graph_canvas_collapsed = false;
                        self.graph_tool_solo = false;
                    }
                    changed = true;
                }
                "debug_collapse" => {
                    if let Some(c) = PaneCollapse::parse(v) {
                        self.debug_collapse = c;
                        changed = true;
                    }
                }
                "session_collapse" => {
                    if let Some(c) = PaneCollapse::parse(v) {
                        self.session_collapse = c;
                        changed = true;
                    }
                }
                "graph_pane" => {
                    self.graph_pane_mode = if v.eq_ignore_ascii_case("kernel") {
                        GraphPaneMode::Kernel
                    } else if v.eq_ignore_ascii_case("tool") {
                        GraphPaneMode::Tool
                    } else {
                        GraphPaneMode::Params
                    };
                    changed = true;
                }
                "graph_mode" => {
                    if let Some(m) = crate::graph_canvas::GraphLayoutMode::parse(v) {
                        self.graph.set_mode(m);
                        changed = true;
                    }
                }
                "graph_labels" => {
                    self.graph.set_show_labels(parse_bool(v));
                    changed = true;
                }
                "debug_images_only" => {
                    self.debug_preview_images_only = parse_bool(v);
                    changed = true;
                }
                "session_scope_all" => {
                    self.session_scope_all = parse_bool(v);
                    changed = true;
                }
                _ => {}
            }
        }
        if let (Some(x), Some(y)) = (float_x, float_y) {
            self.float_pos_logical = Some((x, y));
            changed = true;
        }
        if changed {
            self.cmd_focused = self.open && self.tab == InspectorTab::Session;
            self.graph.request_fit();
            self.bump();
        }
    }

    /// Updates the focused universe mirrored by `SESSION`. When switching
    /// universes in scoped mode (default), smoothly switches scroll and detail
    /// selection to match the newly focused universe (auto-showing any live
    /// streaming workbench active on that universe).
    pub fn set_session_universe(&mut self, universe: Option<String>) {
        let next = universe
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        if self.session_universe == next {
            return;
        }
        self.session_universe = next;
        if !self.session_scope_all {
            let active = self.session_universe.as_deref().unwrap_or("main");
            self.cmd_scroll_from_bottom = 0;
            if let Some(ev_seq) = self.selected_event {
                let keep = self
                    .protocol_events
                    .iter()
                    .find(|e| e.seq == ev_seq)
                    .is_some_and(|e| {
                        e.universe
                            .as_deref()
                            .is_none_or(|u| u.eq_ignore_ascii_case(active))
                    });
                if !keep {
                    self.selected_event = None;
                }
            }
            if let Some(mid) = self.selected_mention {
                let keep = self
                    .mention_cache
                    .iter()
                    .find(|m| m.id == mid)
                    .is_some_and(|m| {
                        m.universe
                            .as_deref()
                            .unwrap_or("main")
                            .eq_ignore_ascii_case(active)
                    });
                if !keep {
                    self.selected_mention = None;
                }
            }
            if self.selected_event.is_none()
                && self.selected_mention.is_none()
                && let Some(live) = self.mention_cache.iter().rev().find(|m| {
                    m.role == entelechy_stage::attention::MentionRole::Human
                        && matches!(
                            m.status,
                            entelechy_stage::attention::MentionStatus::Working
                                | entelechy_stage::attention::MentionStatus::Pending
                        )
                        && m.universe
                            .as_deref()
                            .unwrap_or("main")
                            .eq_ignore_ascii_case(active)
                })
            {
                self.selected_mention = Some(live.id);
                self.detail_scroll = 0;
            }
            self.bump();
        }
    }

    /// Highlights a parameter row briefly when changed over the Creation Protocol.
    pub fn mark_param_touched(&mut self, name: impl Into<String>) {
        if let Some(now) = clock_now() {
            self.param_ai_touch.insert(name.into(), now);
        }
        self.motion.pulse_ai(true);
        self.bump();
    }

    /// Records a completed Creation Protocol operation into the unified `SESSION` stream.
    pub fn push_protocol_event(
        &mut self,
        op: impl Into<String>,
        from: impl Into<String>,
        detail: impl Into<String>,
        ok: bool,
        summary: impl Into<String>,
        elapsed_ms: f32,
    ) {
        let u = self.session_universe.clone();
        self.push_protocol_event_in(op, from, detail, ok, summary, elapsed_ms, u);
    }

    /// Records a completed Creation Protocol operation tagged with an explicit
    /// Multiverse branch (`None` for global cross-universe operations).
    #[allow(clippy::too_many_arguments)]
    pub fn push_protocol_event_in(
        &mut self,
        op: impl Into<String>,
        from: impl Into<String>,
        detail: impl Into<String>,
        ok: bool,
        summary: impl Into<String>,
        elapsed_ms: f32,
        universe: Option<String>,
    ) {
        self.protocol_seq = self.protocol_seq.wrapping_add(1);
        if ok {
            self.protocol_ok_count += 1;
        } else {
            self.protocol_err_count += 1;
        }
        let from = from.into();
        let ev = ProtocolEvent {
            seq: self.protocol_seq,
            op: op.into(),
            from: from.clone(),
            detail: detail.into(),
            ok,
            summary: summary.into(),
            elapsed_ms,
            universe: universe.filter(|u| !u.trim().is_empty()),
        };
        if from != "cmd" {
            self.stream.push_back(StreamEntry::Protocol(ev.clone()));
            while self.stream.len() > MAX_CONSOLE_LINES + MAX_PROTOCOL_EVENTS {
                self.stream.pop_front();
            }
            self.cmd_scroll_from_bottom = 0;
            self.motion.pulse_ai(ok);
        }
        self.protocol_events.push_front(ev);
        while self.protocol_events.len() > MAX_PROTOCOL_EVENTS {
            self.protocol_events.pop_back();
        }
        self.bump();
    }

    /// Returns captured protocol events (newest first).
    pub fn protocol_events(&self) -> &VecDeque<ProtocolEvent> {
        &self.protocol_events
    }

    /// Appends a line to the unified `SESSION` stream scoped to the active universe.
    pub fn push_console_line(&mut self, kind: ConsoleLineKind, text: impl Into<String>) {
        let u = self.session_universe.clone();
        self.push_console_line_in(kind, text, u);
    }

    /// Appends a line to the unified `SESSION` stream with an explicit universe
    /// tag (`None` for global cross-universe commands).
    pub fn push_console_line_in(
        &mut self,
        kind: ConsoleLineKind,
        text: impl Into<String>,
        universe: Option<String>,
    ) {
        let raw = text.into();
        let tag = universe.filter(|u| !u.trim().is_empty());
        for piece in raw.lines() {
            let line = ConsoleLine {
                kind,
                text: piece.to_owned(),
                universe: tag.clone(),
            };
            self.cmd_lines.push_back(line.clone());
            while self.cmd_lines.len() > MAX_CONSOLE_LINES {
                self.cmd_lines.pop_front();
            }
            self.stream.push_back(StreamEntry::Console(line));
            while self.stream.len() > MAX_CONSOLE_LINES + MAX_PROTOCOL_EVENTS {
                self.stream.pop_front();
            }
        }
        self.cmd_scroll_from_bottom = 0;
        self.bump();
    }

    /// Returns the `SESSION` console output lines (oldest first).
    pub fn console_lines(&self) -> impl Iterator<Item = (&str, ConsoleLineKind)> {
        self.cmd_lines.iter().map(|l| (l.text.as_str(), l.kind))
    }

    /// Whether physical pixel `(px, py)` falls inside the visible Inspector UI.
    pub fn contains_point(&self, px: f64, py: f64) -> bool {
        let Some(bounds) = self.layout.bounds else {
            return false;
        };
        if px < 0.0 || py < 0.0 {
            return false;
        }
        bounds.contains(px as u32, py as u32)
    }

    pub(super) fn bump(&mut self) {
        self.revision = self.revision.wrapping_add(1).max(1);
        self.chrome_revision = self.chrome_revision.wrapping_add(1).max(1);
        self.canvas_revision = self.canvas_revision.wrapping_add(1).max(1);
    }

    pub(super) fn bump_canvas(&mut self) {
        self.revision = self.revision.wrapping_add(1).max(1);
        self.canvas_revision = self.canvas_revision.wrapping_add(1).max(1);
    }
}
