//! Unified Minimalist Soul collapsible, draggable, and 4-way dockable Studio
//! Inspector (`F12`, `Cmd/Ctrl+\`, `F1`/`Cmd+K` -> `SESSION`, `F10` -> `DEBUG`,
//! or edge pill) for `entelechy-player`.
//!
//! Consolidates the Houdini-style live Node Graph + Contextual Parameter Pane,
//! upgraded F10 telemetry, and Human × AI co-creation console into one
//! translucent multi-theme (`soul`, `void`, `anime`, `blender`) glass surface
//! with zero external GUI dependencies (`0` bytes in standalone
//! `entelechy-runner`).

mod actions;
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
mod persistence;
pub use keyboard::is_global_console_command;
mod param_math_popovers;
mod param_popovers;
mod proof_cache;
pub(crate) mod render;
mod session_tab;
mod state;
mod syntax;
#[cfg(test)]
mod tests;
mod tool_tab;
mod types;

use std::sync::Arc;
use std::time::Duration;

use entelechy_kernel::clock::{Moment, now as clock_now};

use crate::graph_canvas::{GraphCanvas, GraphLayoutMode};
pub use crate::theme::InspectorTheme;
use param_popovers::ParamPopover;
use state::{
    CapsuleUiState, DebugUiState, DockGeometryState, GraphUiState, SearchUiState, SessionUiState,
    SolveUiState,
};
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
    dock_geom: DockGeometryState,
    panel_drag: Option<PanelDrag>,
    panel_resize: Option<PanelResize>,
    splitter_drag: Option<SplitterDrag>,
    last_splitter_click: Option<Moment>,
    last_header_click: Option<Moment>,
    last_win: (u32, u32),
    revision: u64,
    chrome_revision: u64,
    canvas_revision: u64,
    layout: InspectorLayout,
    hover_pos: Option<(u32, u32)>,
    scroll_drag: Option<ScrollbarDrag>,
    space_held: bool,
    shift_held: bool,
    ctrl_held: bool,
    alt_held: bool,
    touch_mode: bool,
    /// Interactive 4-mode Node Graph canvas.
    graph: GraphCanvas,
    /// `GRAPH` Houdini parameter/kernel/tool pane state.
    graph_ui: GraphUiState,
    /// `CAPSULE` Living X-Ray tree, viewer, and live code editor state.
    capsule_ui: CapsuleUiState,
    /// Unified Studio Search bar (`Ctrl/Cmd+F`) state.
    search: SearchUiState,
    /// `DEBUG` telemetry & frame-wave state.
    debug_ui: DebugUiState,
    /// `SESSION` Human x AI co-creation stream & console state.
    session_ui: SessionUiState,
    /// Frosted Multiverse x Adjoint `:solve` Basin Card state.
    solve_ui: SolveUiState,
    /// Self-settling damped micro-motion envelopes (0% CPU when resting).
    motion: UiMotion,
    /// Latest host animation clock mirrored into seam breathing helpers.
    last_anim_time: f32,
    /// Cached pre-overlay pixel strips for sub-0.05ms ambient seam breathing.
    breathing_seams: Vec<BreathingSeam>,
}

impl Default for Inspector {
    fn default() -> Self {
        Self {
            open: false,
            tab: InspectorTab::Graph,
            dock: InspectorDock::Bottom,
            dock_blend: DockBlend::Overlay,
            glass_opacity: DEFAULT_GLASS_OPACITY,
            opacity_drag: None,
            theme: InspectorTheme::Soul,
            maximized: false,
            dock_geom: DockGeometryState::default(),
            panel_drag: None,
            panel_resize: None,
            splitter_drag: None,
            last_splitter_click: None,
            last_header_click: None,
            last_win: (1280, 720),
            revision: 1,
            chrome_revision: 1,
            canvas_revision: 1,
            layout: InspectorLayout::default(),
            hover_pos: None,
            scroll_drag: None,
            space_held: false,
            shift_held: false,
            ctrl_held: false,
            alt_held: false,
            touch_mode: false,
            graph: GraphCanvas::default(),
            graph_ui: GraphUiState::default(),
            capsule_ui: CapsuleUiState::default(),
            search: SearchUiState::default(),
            debug_ui: DebugUiState::default(),
            session_ui: SessionUiState::default(),
            solve_ui: SolveUiState::default(),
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
        self.graph_ui.params_collapsed
    }

    /// Folds or unfolds the contextual Parameter Pane inside the `GRAPH` tab.
    pub fn toggle_graph_params(&mut self) {
        self.set_graph_params_collapsed(!self.graph_ui.params_collapsed);
    }

    /// Whether the `GRAPH` canvas is collapsed so the `TOOL` / `PARAMS` pane
    /// runs as a sleek compact side palette without occluding the live artwork.
    pub fn is_graph_canvas_solo(&self) -> bool {
        self.graph_ui.canvas_collapsed
    }

    /// Toggles compact Tool-Solo mode: hides the Node Graph canvas and docks a
    /// narrow right-edge tool palette (restoring the previous dock on exit).
    pub fn toggle_graph_canvas_solo(&mut self) {
        self.graph_ui.param_popover = None;
        self.graph_ui.canvas_collapsed = !self.graph_ui.canvas_collapsed;
        self.graph_ui.tool_solo = self.graph_ui.canvas_collapsed;
        if self.graph_ui.canvas_collapsed {
            self.graph_ui.params_collapsed = false;
            self.maximized = false;
            self.graph.clear_viewport();
            self.graph_ui.drag = None;
            if self.dock == InspectorDock::Bottom {
                self.graph_ui.prev_dock_before_solo = Some(self.dock);
                self.dock = InspectorDock::Right;
            }
        } else {
            if let Some(prev) = self.graph_ui.prev_dock_before_solo.take() {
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
                if self.graph_ui.canvas_collapsed {
                    PaneCollapse::First
                } else if self.graph_ui.params_collapsed {
                    PaneCollapse::Second
                } else {
                    PaneCollapse::None
                }
            }
            SplitterKind::Capsule => {
                if self.capsule_ui.tree_collapsed {
                    PaneCollapse::First
                } else if self.capsule_ui.view_collapsed {
                    PaneCollapse::Second
                } else {
                    PaneCollapse::None
                }
            }
            SplitterKind::Debug => self.debug_ui.collapse,
            SplitterKind::Session => self.session_ui.collapse,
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
                self.graph_ui.canvas_collapsed = side == PaneCollapse::First;
                self.graph_ui.params_collapsed = side == PaneCollapse::Second;
                if self.graph_ui.canvas_collapsed {
                    self.graph.clear_viewport();
                    self.graph_ui.drag = None;
                }
                if side != PaneCollapse::First {
                    self.graph_ui.tool_solo = false;
                    if let Some(prev) = self.graph_ui.prev_dock_before_solo.take() {
                        self.dock = prev;
                    }
                }
                if self.graph_ui.params_collapsed {
                    let _ = self.stash_graph_kernel_edit();
                    self.graph_ui.param_edit = None;
                    self.graph_ui.param_popover = None;
                    self.graph_ui.scrub = None;
                }
                self.graph.request_fit();
            }
            SplitterKind::Capsule => {
                self.capsule_ui.tree_collapsed = side == PaneCollapse::First;
                self.capsule_ui.view_collapsed = side == PaneCollapse::Second;
            }
            SplitterKind::Debug => {
                self.debug_ui.collapse = side;
            }
            SplitterKind::Session => {
                self.session_ui.collapse = side;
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
            self.graph_ui.pane_mode = GraphPaneMode::Tool;
            self.graph_ui.params_collapsed = false;
        }
    }

    /// Active contextual right-pane mode inside `GRAPH` (`Params` or `Kernel`).
    pub fn graph_pane_mode(&self) -> GraphPaneMode {
        self.graph_ui.pane_mode
    }

    /// Switches the `GRAPH` right pane between live `Params`, `Tool`, and `Kernel` source.
    pub fn set_graph_pane_mode(&mut self, mode: GraphPaneMode) {
        let changed = self.graph_ui.pane_mode != mode || self.graph_ui.params_collapsed;
        self.graph_ui.pane_mode = mode;
        self.graph_ui.params_collapsed = false;
        if mode == GraphPaneMode::Kernel {
            self.invalidate_disk_capsule_cache();
            self.graph_ui.param_edit = None;
            self.graph_ui.param_popover = None;
            self.graph_ui.scrub = None;
        } else {
            let _ = self.stash_graph_kernel_edit();
            if mode == GraphPaneMode::Tool {
                self.graph_ui.param_popover = None;
            }
        }
        if changed {
            self.bump();
        }
    }

    /// Explicitly sets whether the `GRAPH` Parameter Pane is folded to the edge.
    pub fn set_graph_params_collapsed(&mut self, collapsed: bool) {
        if self.graph_ui.params_collapsed != collapsed {
            self.graph_ui.params_collapsed = collapsed;
            if collapsed {
                let _ = self.stash_graph_kernel_edit();
                self.graph_ui.canvas_collapsed = false;
                self.graph_ui.tool_solo = false;
                self.graph_ui.param_edit = None;
                self.graph_ui.param_popover = None;
                self.graph_ui.scrub = None;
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
        self.graph_ui.scrub.is_some()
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
            if self.open && self.tab == InspectorTab::Graph && !self.graph_ui.canvas_collapsed {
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
        if !self.open || self.tab != InspectorTab::Graph || self.graph_ui.canvas_collapsed {
            return false;
        }
        let s = self.layout.scale.max(1);
        self.graph_ui.last_wheel = clock_now();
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
            || self.graph_ui.canvas_collapsed
            || !self.contains_point(px, py)
        {
            return false;
        }
        let Some(bounds) = self.layout.bounds else {
            return false;
        };
        let lx = (px - bounds.x as f64).max(0.0);
        let ly = (py - bounds.y as f64).max(0.0);
        self.graph_ui.last_wheel = clock_now();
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
        self.graph_ui.drag.is_some()
            || self.graph.wire_drag().is_some()
            || self.graph.box_select().is_some()
            || self.graph.wire_cut().is_some()
            || self.panel_drag.is_some()
            || self.panel_resize.is_some()
            || self.splitter_drag.is_some()
            || self.scroll_drag.is_some()
            || self.opacity_drag.is_some()
            || self.capsule_ui.editor_selecting
            || self
                .graph_ui
                .last_wheel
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
        let compact_tool = self.tab == InspectorTab::Graph
            && self.graph_ui.canvas_collapsed
            && self.graph_ui.tool_solo;
        let active_resize = self.panel_resize.is_some();
        match visual_dock {
            InspectorDock::Right => {
                let min_w = if active_resize { 155 * s } else { 200 * s };
                let max_w = win_w.max(min_w);
                let w = if compact_tool {
                    (246 * s).min(win_w)
                } else {
                    ((self.dock_geom.side_w_logical * s as f32).round() as u32)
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
                    ((self.dock_geom.side_w_logical * s as f32).round() as u32)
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
                    .dock_geom
                    .bottom_h_logical
                    .map(|lh| (lh * s as f32).round() as u32)
                    .unwrap_or_else(|| default_h.max(192 * s));
                let h = desired.clamp(min_h, max_h).min(win_h);
                (0, win_h.saturating_sub(h), win_w, h)
            }
            InspectorDock::Float => {
                let max_w = win_w.max(240 * s).min(win_w);
                let max_h = win_h.max(200 * s).min(win_h);
                let w = ((self.dock_geom.float_w_logical * s as f32).round() as u32)
                    .clamp(280 * s, max_w)
                    .min(win_w);
                let h = ((self.dock_geom.float_h_logical * s as f32).round() as u32)
                    .clamp(200 * s, max_h)
                    .min(win_h);
                let (fx, fy) = self
                    .dock_geom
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
        self.session_ui.cmd_focused = false;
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
            self.session_ui.cmd_focused = true;
        }
        self.bump();
    }

    /// Desired OS pointer cursor for the current hover or drag state.
    pub fn cursor_hint(&self) -> InspectorCursor {
        if self.opacity_drag.is_some() || self.graph_ui.scrub.is_some() {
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
        if self.panel_drag.is_some() || self.graph_ui.drag.is_some() {
            return InspectorCursor::Grabbing;
        }
        if self.capsule_ui.editor_selecting {
            return InspectorCursor::Text;
        }
        if self.graph.box_select().is_some() {
            return InspectorCursor::Default;
        }
        if !self.open {
            return InspectorCursor::Default;
        }
        if self.tab == InspectorTab::Graph && !self.graph_ui.canvas_collapsed {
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
                if self.is_code_editor_active() {
                    InspectorCursor::Text
                } else {
                    InspectorCursor::Default
                }
            }
            Some(HitTarget::SearchInputBox) => {
                if self.search.open {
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
                    && !self.graph_ui.canvas_collapsed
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
            && !self.graph_ui.canvas_collapsed
            && self.graph_ui.param_popover.is_none()
            && self.splitter_drag.is_none()
            && self.panel_resize.is_none()
    }

    /// Whether any idle Studio seam (dock edge, splitter, or collapsed pane
    /// edge + fold chevron) is ready for lightweight ambient breathing updates.
    pub fn wants_seam_breathing(&self) -> bool {
        self.open
            && !self.breathing_seams.is_empty()
            && self.graph_ui.param_popover.is_none()
            && self.splitter_drag.is_none()
            && self.panel_resize.is_none()
    }

    /// Whether the pointer is currently hovering a scrubbable or stepped
    /// parameter control (so `Alt+Wheel` continues nudging that parameter while
    /// `Alt+Wheel` everywhere else zooms the Player Backdrop).
    pub fn is_hovering_param_row(&self) -> bool {
        if !self.open || self.graph_ui.param_popover.is_some() {
            return self.graph_ui.param_popover.is_some();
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

    /// Whether the shared live [`CodeEditor`] is actively mounted and visible
    /// in the current tab (`CAPSULE` source pane or `GRAPH -> [kernel]`).
    #[inline]
    pub(super) fn is_code_editor_active(&self) -> bool {
        if !self.open || self.capsule_ui.editor.is_none() {
            return false;
        }
        match self.tab {
            InspectorTab::Capsule => !self.capsule_ui.view_collapsed,
            InspectorTab::Graph => {
                self.graph_ui.kernel_editing
                    && !self.graph_ui.params_collapsed
                    && self.graph_ui.pane_mode == GraphPaneMode::Kernel
            }
            InspectorTab::Debug | InspectorTab::Session => false,
        }
    }

    /// Whether the Inspector currently owns keyboard focus.
    pub fn wants_keyboard(&self) -> bool {
        self.open
            && (self.search.focused
                || self.session_ui.cmd_focused
                || self.graph_ui.param_edit.is_some()
                || self.popover_wants_keyboard()
                || self.is_code_editor_active()
                || (self.tab == InspectorTab::Graph
                    && !self.graph_ui.canvas_collapsed
                    && self.graph.picker().is_some()))
    }

    /// Whether the unified Studio Search bar (`Ctrl/Cmd+F`) is currently visible.
    pub fn is_search_open(&self) -> bool {
        self.open && self.search.open
    }

    /// Current Studio Search query text.
    pub fn search_query(&self) -> &str {
        &self.search.query
    }

    /// Opens the Inspector (if collapsed) and focuses the unified Studio Search
    /// bar (`Ctrl/Cmd+F`). When editing code with a single-line selection,
    /// seeds the search query from that selection automatically.
    pub fn open_search(&mut self) {
        self.open = true;
        self.search.open = true;
        self.search.focused = true;
        self.session_ui.cmd_focused = false;
        self.graph_ui.param_edit = None;
        self.graph_ui.scrub = None;
        if self.is_code_editor_active()
            && let Some(ed) = &self.capsule_ui.editor
            && let Some(sel) = ed.selected_text()
            && !sel.contains('\n')
            && !sel.trim().is_empty()
            && sel.chars().count() <= 64
        {
            self.search.query = sel;
            self.search.match_idx = 0;
        }
        self.search.cursor = self.search.query.chars().count();
        self.bump();
    }

    /// Closes the unified Studio Search bar and clears its active filter.
    pub fn close_search(&mut self) {
        if self.search.open || self.search.focused || !self.search.query.is_empty() {
            self.search.open = false;
            self.search.focused = false;
            self.search.query.clear();
            self.search.cursor = 0;
            self.search.match_idx = 0;
            self.graph.set_search_query("");
            self.bump();
        }
    }

    /// Toggles the unified Studio Search bar open/closed.
    pub fn toggle_search(&mut self) {
        if self.search.open {
            self.close_search();
        } else {
            self.open_search();
        }
    }

    /// Collapses or expands the left file tree pane inside `CAPSULE`.
    pub fn toggle_capsule_tree(&mut self) {
        let next = if self.capsule_ui.tree_collapsed {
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
        if !self.capsule_ui.folded_groups.remove(&group_id) {
            self.capsule_ui.folded_groups.insert(group_id);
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
                self.debug_ui.preview_scroll = 0;
            }
            InspectorTab::Session => {
                self.session_ui.cmd_scroll_from_bottom = 0;
            }
        }
        self.bump();
    }

    /// Whether an active parameter scrub, splitter drag, graph drag, or scrollbar drag is in progress.
    pub fn is_scrubbing(&self) -> bool {
        self.graph_ui.scrub.is_some()
            || self.popover_is_dragging()
            || self.scroll_drag.is_some()
            || self.graph_ui.drag.is_some()
            || self.graph.wire_drag().is_some()
            || self.graph.box_select().is_some()
            || self.graph.wire_cut().is_some()
            || self.splitter_drag.is_some()
            || self.opacity_drag.is_some()
    }

    pub(super) fn cmd_popup_visible(&self) -> bool {
        (!self.session_ui.cmd_input.is_empty() && !self.session_ui.cmd_popup_dismissed)
            || self.session_ui.cmd_catalog_forced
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
            agent_working: self.session_ui.has_working_agent,
        }
    }

    /// Whether any AI-touched param, node flash, or micro-motion envelope is still active.
    pub fn has_active_flash(&self) -> bool {
        let now = clock_now();
        (!self.graph_ui.canvas_collapsed && self.graph.has_active_flash())
            || self.motion.is_active(self.motion_targets(), now)
            || now.is_some_and(|now| {
                self.graph_ui
                    .param_ai_touch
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
        if !self.graph_ui.param_ai_touch.is_empty()
            && let Some(now) = now
        {
            let before = self.graph_ui.param_ai_touch.len();
            self.graph_ui
                .param_ai_touch
                .retain(|_, at| now.since(*at) < AI_TOUCH_FLASH);
            param_changed = self.graph_ui.param_ai_touch.len() != before;
        }
        if param_changed || motion_changed {
            self.bump();
        } else if graph_changed
            && self.open
            && self.tab == InspectorTab::Graph
            && !self.graph_ui.canvas_collapsed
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
                self.session_ui.cmd_focused = true;
            }
            self.bump();
        }
    }

    /// Expands the Inspector drawer onto `tab`.
    pub fn open_tab(&mut self, tab: InspectorTab) {
        if tab == InspectorTab::Capsule && (!self.open || self.tab != InspectorTab::Capsule) {
            self.invalidate_disk_capsule_cache();
        }
        if self.graph_ui.kernel_editing && tab != InspectorTab::Graph {
            if tab == InspectorTab::Capsule {
                // Seamless handoff: keep the shared live editor active in CAPSULE.
                self.graph_ui.kernel_editing = false;
                self.graph_ui.kernel_edit_target = None;
                self.graph_ui.kernel_focus_cache = None;
                self.capsule_ui.editor_selecting = false;
                if let Some(ed) = &self.capsule_ui.editor {
                    self.capsule_ui.selected_item = Some(ed.relative.clone());
                }
            } else {
                let _ = self.stash_graph_kernel_edit();
            }
        }
        self.open = true;
        self.tab = tab;
        self.graph_ui.param_edit = None;
        self.graph_ui.param_popover = None;
        self.graph_ui.scrub = None;
        self.search.focused = false;
        self.search.match_idx = 0;
        self.session_ui.cmd_focused = tab == InspectorTab::Session;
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
        let stashed_kernel = self.stash_graph_kernel_edit();
        if self.open
            || stashed_kernel
            || self.search.focused
            || self.session_ui.cmd_focused
            || self.graph_ui.param_edit.is_some()
            || self.graph_ui.param_popover.is_some()
            || self.graph_ui.scrub.is_some()
            || self.scroll_drag.is_some()
            || self.opacity_drag.is_some()
            || self.capsule_ui.editor_selecting
            || self.panel_drag.is_some()
            || self.panel_resize.is_some()
            || self.splitter_drag.is_some()
            || self.graph_ui.drag.is_some()
        {
            self.open = false;
            self.search.focused = false;
            self.session_ui.cmd_focused = false;
            self.graph_ui.param_edit = None;
            self.graph_ui.param_popover = None;
            self.graph_ui.scrub = None;
            self.scroll_drag = None;
            self.opacity_drag = None;
            self.capsule_ui.editor_selecting = false;
            self.motion.scroll_active_at = None;
            self.panel_drag = None;
            self.panel_resize = None;
            self.splitter_drag = None;
            self.graph_ui.drag = None;
            self.session_ui.cmd_catalog_forced = false;
            self.session_ui.cmd_popup_dismissed = false;
            self.bump();
        }
    }

    /// Releases keyboard focus back to the 3D scene while keeping the drawer open.
    pub fn blur_keyboard(&mut self) {
        let closed_picker = self.graph.close_picker();
        let closed_menu = self.graph.close_context_menu();
        let stashed_kernel = self.stash_graph_kernel_edit();
        if self.search.focused
            || self.session_ui.cmd_focused
            || self.graph_ui.param_edit.is_some()
            || self.graph_ui.param_popover.is_some()
            || closed_picker
            || closed_menu
            || stashed_kernel
        {
            self.search.focused = false;
            self.session_ui.cmd_focused = false;
            self.graph_ui.param_edit = None;
            self.graph_ui.param_popover = None;
            self.session_ui.cmd_catalog_forced = false;
            self.bump();
        }
    }

    /// Cancels any active drags (e.g. on window focus loss).
    pub fn cancel_drags(&mut self) {
        let mut changed = false;
        changed |= self.graph_ui.scrub.take().is_some();
        match &mut self.graph_ui.param_popover {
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
        if self.capsule_ui.editor_selecting {
            self.capsule_ui.editor_selecting = false;
            changed = true;
        }
        changed |= self.panel_drag.take().is_some();
        changed |= self.panel_resize.take().is_some();
        changed |= self.splitter_drag.take().is_some();
        changed |= self.graph_ui.drag.take().is_some();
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
        self.debug_ui.frame_wave.push(ms);
    }

    /// Monotonic revision of the `DEBUG` frame-time oscilloscope buffer.
    #[inline]
    pub fn frame_wave_rev(&self) -> u64 {
        self.debug_ui.frame_wave.rev()
    }
}
