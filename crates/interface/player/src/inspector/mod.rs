//! Unified Minimalist Soul collapsible, draggable, and 4-way dockable Studio
//! Inspector (`F12`, `Cmd/Ctrl+\`, `F1`/`Cmd+K` -> `SESSION`, `F10` -> `DEBUG`,
//! or edge pill) for `entelechy-player`.
//!
//! Consolidates the Houdini-style live Node Graph + Contextual Parameter Pane,
//! upgraded F10 telemetry, and Human × AI co-creation console into one
//! translucent multi-theme (`soul`, `void`, `anime`, `blender`) glass surface
//! with zero external GUI dependencies (`0` bytes in standalone
//! `entelechy-runner`):
//!
//! - **GRAPH** (Houdini Network × Parameter Pane): interactive 4-mode visual
//!   node graph (`nebula`, `ring`, `flow`, `seed`) with left/middle-mouse pan,
//!   cursor zoom, single-node drag, subgraph folding, AI live pulse, and
//!   double-click GPU preview flag. Clicking any node scopes the parameter pane
//!   to that node's bound live parameters, kernel manifest defaults, ports,
//!   generation, and `[pv]` toggle; clicking empty canvas returns to all
//!   scene-level parameters.
//! - **DEBUG** (upgraded F10 + F6): live FPS & CPU/GPU/Wait/Present metrics,
//!   clickable GPU per-node hotspot bars, Host/GPU VRAM map, and direct Node
//!   Preview picker with `all`/`img` filter.
//! - **SESSION** (unified Human × AI co-creation stream): live Creation
//!   Protocol / MCP door, clickable AI op stream with concrete multi-line
//!   payloads & code excerpts, and persistent command / raw JSON console with
//!   on-typing autocomplete and inline ghost completions.

mod debug_tab;
mod graph_tab;
mod helpers;
mod input;
mod render;
mod session_tab;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use entelechy_kernel::Value;
use entelechy_session::play::hud;

use crate::graph_canvas::{GraphCanvas, GraphLayoutMode};
pub use crate::theme::InspectorTheme;

const MAX_PROTOCOL_EVENTS: usize = 96;
const MAX_CONSOLE_LINES: usize = 160;
const MAX_CMD_HISTORY: usize = 64;
const AI_TOUCH_FLASH: Duration = Duration::from_millis(2500);
const GRAPH_WHEEL_COOLDOWN: Duration = Duration::from_millis(120);

const PEN_SWATCH_RGB: [u32; 4] = [0x00FF_4B5C, 0x00FF_B000, 0x0038_D8FF, 0x003F_E08A];

/// Mouse button classification forwarded from the window loop into [`Inspector::on_mouse_button`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectorMouseButton {
    /// Primary left mouse button (select, drag node, click controls, scrub params).
    Left,
    /// Middle mouse button / scroll-wheel click (pure graph canvas pan anywhere, Houdini/Blender style).
    Middle,
    /// Secondary right mouse button.
    Right,
}

/// Docking placement of the collapsible Studio Inspector panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InspectorDock {
    /// Full-height drawer docked to the right edge.
    Right,
    /// Full-height drawer docked to the left edge.
    Left,
    /// Full-width drawer docked to the bottom edge (default).
    #[default]
    Bottom,
    /// Freely movable, corner-resizable floating panel.
    Float,
}

impl InspectorDock {
    /// Parses a command argument (`right`, `left`, `bottom`, `float`, ...).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "right" | "r" => Some(Self::Right),
            "left" | "l" => Some(Self::Left),
            "bottom" | "bot" | "b" => Some(Self::Bottom),
            "float" | "floating" | "free" | "window" | "f" => Some(Self::Float),
            _ => None,
        }
    }

    /// Short lowercase label for UI hints and commands.
    pub fn label(self) -> &'static str {
        match self {
            Self::Right => "right",
            Self::Left => "left",
            Self::Bottom => "bottom",
            Self::Float => "float",
        }
    }
}

/// Desired OS pointer cursor while hovering or dragging Inspector handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InspectorCursor {
    /// Normal pointer cursor.
    #[default]
    Default,
    /// Hovering over the draggable Inspector header bar or graph canvas.
    Grab,
    /// Actively dragging the Inspector panel or panning/dragging the graph.
    Grabbing,
    /// Hovering or dragging a horizontal (left/right) resize edge.
    ResizeEW,
    /// Hovering or dragging a vertical (top) resize edge.
    ResizeNS,
    /// Hovering or dragging a floating corner resize grip.
    ResizeNWSE,
}

/// Active tab inside the unified 3-tab Studio Inspector drawer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InspectorTab {
    /// Houdini-style 4-mode Node Graph (`nebula`, `ring`, `flow`, `seed`) fused
    /// with contextual node & scene live parameters.
    #[default]
    Graph,
    /// Upgraded F10 telemetry, clickable GPU node hotspots, VRAM, and F6 Preview picker.
    Debug,
    /// Unified Human × AI co-creation stream (MCP/Creation Protocol door + live timeline + CMD/JSON input).
    Session,
}

impl InspectorTab {
    /// Short lowercase tab label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Graph => "graph",
            Self::Debug => "debug",
            Self::Session => "session",
        }
    }

    /// Parses a tab name from `:inspector <tab>`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "graph" | "nodes" | "node" | "nebula" | "ring" | "flow" | "seed" | "rise" | "up"
            | "houdini" | "param" | "params" | "g" | "p" => Some(Self::Graph),
            "debug" | "dbg" | "hud" | "f10" | "perf" | "d" => Some(Self::Debug),
            "session" | "live" | "proto" | "protocol" | "mcp" | "serve" | "cmd" | "console"
            | "cli" | "s" | "c" => Some(Self::Session),
            _ => None,
        }
    }
}

/// Live Creation Protocol / MCP server state displayed in the Inspector.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProtocolStatus {
    /// Whether the Creation Protocol server is active (`--serve` or hot-started).
    pub serving: bool,
    /// Bound TCP/WebSocket listen address (`127.0.0.1:7788`), when listening.
    pub listen_addr: Option<String>,
    /// Whether stdin/stdout JSON-lines serving is active.
    pub stdio: bool,
}

impl ProtocolStatus {
    /// Returns the exact CLI command to attach an MCP client to this Player.
    pub fn attach_command(&self) -> Option<String> {
        self.listen_addr
            .as_ref()
            .map(|addr| format!("entelechy mcp --attach {addr}"))
    }
}

/// One captured Creation Protocol request/response event for the `SESSION` tab.
#[derive(Clone, Debug)]
pub struct ProtocolEvent {
    /// Monotonic event sequence number.
    pub seq: u64,
    /// Operation name (`publish`, `compose`, `param`, `frame`, `open`, ...).
    pub op: String,
    /// Transport source (`socket 1`, `websocket 2`, `stdin`, `cmd`).
    pub from: String,
    /// Short target/argument summary (`sky.ent`, `gain=2.0`, ...).
    pub detail: String,
    /// Whether the operation succeeded (`ok`) or returned an error.
    pub ok: bool,
    /// Compact human-readable result or error message.
    pub summary: String,
    /// Wall-clock duration in milliseconds.
    pub elapsed_ms: f32,
}

/// Visual tone for one line in the persistent `SESSION` console log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleLineKind {
    /// User-entered command echo (`: ...`).
    Prompt,
    /// Standard informational output line.
    Info,
    /// Success confirmation line.
    Ok,
    /// Error diagnostic line.
    Err,
}

#[derive(Clone, Debug)]
struct ConsoleLine {
    kind: ConsoleLineKind,
    text: String,
}

#[derive(Clone, Debug)]
enum StreamEntry {
    Console(ConsoleLine),
    Protocol(ProtocolEvent),
}

/// Per-frame runtime context passed into [`Inspector::render_panel`].
#[derive(Clone, Debug, Default)]
pub struct InspectorFrameInfo {
    /// Short scene or capsule display title.
    pub title: String,
    /// Active backend name (`gpu`, `jit`, `cpu`).
    pub backend: String,
    /// Smoothed frame time in milliseconds, when available.
    pub frame_ms: Option<f32>,
    /// Whether the scene clock is currently paused.
    pub paused: bool,
    /// Live Creation Protocol status.
    pub protocol: ProtocolStatus,
    /// Upgraded F10 telemetry snapshot (populated while `DEBUG` tab is active).
    pub stats: hud::StatsSnapshot,
    /// Currently previewed intermediate graph node, or `None` for final output.
    pub preview_node: Option<String>,
    /// Whether Atom Pen annotation mode (`F4`) is armed.
    pub pen_active: bool,
    /// Active Atom Pen ink color index (`0=crimson, 1=gold, 2=cyan, 3=emerald`).
    pub pen_color_idx: u8,
    /// Active Multiverse branch label.
    pub stage_branch: String,
    /// Total live universes in the Multiverse DAG.
    pub stage_worlds: usize,
    /// Continuous animation clock in seconds for living dataflow pulses and star breathing.
    pub anim_time: f32,
}

/// Host-level action emitted by mouse/keyboard interaction with the Inspector.
#[derive(Clone, Debug, PartialEq)]
pub enum InspectorAction {
    /// Event occurred outside the Inspector; forward normally to the scene.
    PassThrough,
    /// Event was consumed inside the Inspector; do not forward to the scene.
    Consumed,
    /// Directly preview a specific graph node, or `None` for final output (upgraded `F6`).
    SelectPreviewNode(Option<String>),
    /// Fork the currently loaded PQ capsule into an editable live overlay.
    ForkCapsule,
    /// Hot-start the local Creation Protocol / MCP listener (`addr` defaults to `127.0.0.1:7788`).
    StartServe(Option<String>),
    /// Copy the `entelechy mcp --attach <host:port>` command to the system clipboard.
    CopyAttachCommand(String),
    /// Copy arbitrary Inspector text (e.g. a `SESSION` event summary) to the clipboard.
    CopyText(String),
    /// Execute a command or raw JSON protocol line entered in the `SESSION` console.
    SubmitCommand(String),
    /// A scene parameter was changed directly through the `GRAPH` param pane.
    ParamChanged {
        /// Parameter name.
        name: String,
        /// Newly committed value.
        value: Value,
    },
    /// All overridden scene parameters were reset to their declared defaults.
    ParamsReset(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl Rect {
    fn contains(self, px: u32, py: u32) -> bool {
        px >= self.x
            && py >= self.y
            && px < self.x.saturating_add(self.w)
            && py < self.y.saturating_add(self.h)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScrollKind {
    Params,
    DebugNodes,
    SessionStream,
    CmdSuggestions,
}

#[derive(Clone, Copy, Debug)]
struct ScrollbarMetrics {
    kind: ScrollKind,
    track: Rect,
    thumb_y: u32,
    thumb_h: u32,
    max_scroll: usize,
    inverted: bool,
}

#[derive(Clone, Copy, Debug)]
struct ScrollbarDrag {
    kind: ScrollKind,
    grab_offset_y: f64,
    track_y: u32,
    track_h: u32,
    thumb_h: u32,
    max_scroll: usize,
    inverted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResizeEdge {
    Left,
    Right,
    Top,
    BottomRight,
}

#[derive(Clone, Copy, Debug)]
struct PanelDrag {
    start_px: f64,
    start_py: f64,
    grab_offset_x: f64,
    grab_offset_y: f64,
    moved: bool,
    snap_preview: Option<InspectorDock>,
}

#[derive(Clone, Copy, Debug)]
struct PanelResize {
    edge: ResizeEdge,
    start_px: f64,
    start_py: f64,
    start_w_logical: f32,
    start_h_logical: f32,
}

#[derive(Clone, Debug)]
struct GraphDrag {
    node_id: Option<String>,
    middle_pan: bool,
    start_px: f64,
    start_py: f64,
    last_px: f64,
    last_py: f64,
    moved: bool,
}

#[derive(Clone, Copy, Debug)]
struct SplitterDrag {
    wide: bool,
    start_px: f64,
    start_py: f64,
    start_ratio: f32,
    span_px: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum HitTarget {
    ToggleCollapsed,
    ToggleMaximize,
    CycleTheme,
    SetDock(InspectorDock),
    HeaderDrag,
    ResizeEdge(ResizeEdge),
    Tab(InspectorTab),
    ActionFork,
    GraphCanvas,
    GraphSplitter {
        wide: bool,
    },
    GraphLayout(GraphLayoutMode),
    GraphFit,
    GraphToggleGroups,
    GraphSelectNode(Option<String>),
    GraphExpandGroup(String),
    TogglePreviewFilter,
    SelectPreviewNode(Option<String>),
    StartServe,
    CopyMcp,
    SelectProtocolEvent(u64),
    CopyProtocolEvent(u64),
    ParamToggleBool(String),
    ParamReset(String),
    ParamResetAll,
    ParamScrub {
        name: String,
        component: Option<usize>,
    },
    ParamEditBox,
    CmdInputBox,
    CmdHelp,
    CmdClear,
    CmdLogArea,
    CmdSuggestionRow(usize),
    Scrollbar(ScrollKind),
    DrawerBody,
}

#[derive(Clone, Debug, Default)]
struct InspectorLayout {
    bounds: Option<Rect>,
    /// Hit zones in priority order (most specific first).
    hits: Vec<(Rect, HitTarget)>,
    scrollbars: Vec<ScrollbarMetrics>,
    scale: u32,
    graph_split_span: u32,
    visible_param_rows: usize,
    param_total_count: usize,
    visible_debug_nodes: usize,
    debug_preview_count: usize,
    visible_cmd_lines: usize,
    total_cmd_visual_lines: usize,
    visible_cmd_suggestions: usize,
}

impl InspectorLayout {
    fn hit_test(&self, px: u32, py: u32) -> Option<&HitTarget> {
        for (rect, target) in &self.hits {
            if rect.contains(px, py) {
                return Some(target);
            }
        }
        None
    }
}

#[derive(Clone, Debug)]
struct ScrubDrag {
    name: String,
    component: Option<usize>,
    start_x: f64,
    start_value: Value,
    moved: bool,
}

#[derive(Clone, Debug)]
struct ParamInlineEdit {
    name: String,
    component: Option<usize>,
    input: String,
    cursor: usize,
}

/// Interactive collapsible, draggable, and multi-dockable Studio Inspector
/// owned by [`crate::window::WindowRunner`].
#[derive(Debug)]
pub struct Inspector {
    open: bool,
    tab: InspectorTab,
    dock: InspectorDock,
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
    graph_split_ratio: f32,
    last_header_click: Option<Instant>,
    last_graph_wheel: Option<Instant>,
    last_win: (u32, u32),
    revision: u64,
    layout: InspectorLayout,
    hover_pos: Option<(u32, u32)>,
    scroll_drag: Option<ScrollbarDrag>,
    // Graph + Houdini Params tab state
    graph: GraphCanvas,
    graph_drag: Option<GraphDrag>,
    last_preview_node: Option<String>,
    param_scroll: usize,
    scrub: Option<ScrubDrag>,
    param_edit: Option<ParamInlineEdit>,
    param_ai_touch: BTreeMap<String, Instant>,
    // Debug tab state
    debug_preview_scroll: usize,
    debug_preview_images_only: bool,
    // Unified Session tab state (AI Protocol + Human Console co-creation stream)
    protocol_events: VecDeque<ProtocolEvent>,
    protocol_seq: u64,
    protocol_ok_count: u64,
    protocol_err_count: u64,
    selected_event: Option<u64>,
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
}

impl Default for Inspector {
    fn default() -> Self {
        let greeting = ConsoleLine {
            kind: ConsoleLineKind::Info,
            text: "human × ai session · type cmd, { json, or press tab".to_owned(),
        };
        let mut lines = VecDeque::with_capacity(MAX_CONSOLE_LINES);
        lines.push_back(greeting.clone());
        let mut stream = VecDeque::with_capacity(MAX_CONSOLE_LINES + MAX_PROTOCOL_EVENTS);
        stream.push_back(StreamEntry::Console(greeting));
        Self {
            open: false,
            tab: InspectorTab::Graph,
            dock: InspectorDock::Bottom,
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
            graph_split_ratio: 0.54,
            last_header_click: None,
            last_graph_wheel: None,
            last_win: (1280, 720),
            revision: 1,
            layout: InspectorLayout::default(),
            hover_pos: None,
            scroll_drag: None,
            graph: GraphCanvas::default(),
            graph_drag: None,
            last_preview_node: None,
            param_scroll: 0,
            scrub: None,
            param_edit: None,
            param_ai_touch: BTreeMap::new(),
            debug_preview_scroll: 0,
            debug_preview_images_only: false,
            protocol_events: VecDeque::with_capacity(MAX_PROTOCOL_EVENTS),
            protocol_seq: 0,
            protocol_ok_count: 0,
            protocol_err_count: 0,
            selected_event: None,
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

    /// Whether the Studio Inspector is currently maximized to fill the window.
    pub fn is_maximized(&self) -> bool {
        self.open && self.maximized
    }

    /// Whether the user is actively dragging a docked panel's resize edge.
    /// Used by the window loop to defer `domain = window()` GPU Field
    /// reallocation until resize release so large games stay stutter-free.
    pub fn is_resizing_dock(&self) -> bool {
        self.open
            && self.panel_resize.is_some()
            && self.dock != InspectorDock::Float
            && !self.maximized
    }

    /// Whether a pure UI-geometry gesture is actively in flight (graph pan or
    /// node drag, recent graph zoom wheel, panel drag/resize, splitter drag, or
    /// scrollbar drag — explicitly excluding live parameter scrubs so scene
    /// parameter edits always render live).
    pub fn is_ui_gesture_active(&self) -> bool {
        self.graph_drag.is_some()
            || self.panel_drag.is_some()
            || self.panel_resize.is_some()
            || self.splitter_drag.is_some()
            || self.scroll_drag.is_some()
            || self
                .last_graph_wheel
                .is_some_and(|at| at.elapsed() < GRAPH_WHEEL_COOLDOWN)
    }

    /// Toggles full-window maximized Studio mode (expanding the panel to fill
    /// the whole window or restoring the prior docked/floating split).
    pub fn toggle_maximize(&mut self) {
        self.open = true;
        self.maximized = !self.maximized;
        self.panel_drag = None;
        self.panel_resize = None;
        self.splitter_drag = None;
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
        match visual_dock {
            InspectorDock::Right => {
                let max_w = ((win_w as f32) * 0.65) as u32;
                let w = ((self.side_w_logical * s as f32).round() as u32)
                    .clamp(240 * s, max_w.max(240 * s))
                    .min(win_w);
                (win_w.saturating_sub(w), 0, w, win_h)
            }
            InspectorDock::Left => {
                let max_w = ((win_w as f32) * 0.65) as u32;
                let w = ((self.side_w_logical * s as f32).round() as u32)
                    .clamp(240 * s, max_w.max(240 * s))
                    .min(win_w);
                (0, 0, w, win_h)
            }
            InspectorDock::Bottom => {
                let max_h = ((win_h as f32) * 0.72) as u32;
                let default_h = ((win_h as f32) * 0.40).round() as u32;
                let desired = self
                    .bottom_h_logical
                    .map(|lh| (lh * s as f32).round() as u32)
                    .unwrap_or_else(|| default_h.max(192 * s));
                let h = desired.clamp(180 * s, max_h.max(180 * s)).min(win_h);
                (0, win_h.saturating_sub(h), win_w, h)
            }
            InspectorDock::Float => {
                let max_w = win_w.saturating_sub(16 * s).max(240 * s).min(win_w);
                let max_h = win_h.saturating_sub(16 * s).max(200 * s).min(win_h);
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

    /// Returns the 2-pane split viewport rectangle reserved for the live 3D
    /// scene inside `(win_w, win_h)`. When docked (`Left`, `Right`, `Bottom`),
    /// the scene occupies the clean remaining pane with zero occlusion; when
    /// `Float` or collapsed, the scene spans the full window; when maximized,
    /// returns an empty `0x0` placement.
    pub fn scene_viewport(
        &self,
        win_w: u32,
        win_h: u32,
        scale: u32,
    ) -> entelechy_session::play::Placement {
        let full = entelechy_session::play::Placement {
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
            return entelechy_session::play::Placement::default();
        }
        let (_, _, w, h) = self.drawer_rect(win_w, win_h, scale);
        match self.dock {
            InspectorDock::Right => entelechy_session::play::Placement {
                x: 0,
                y: 0,
                width: win_w.saturating_sub(w),
                height: win_h,
            },
            InspectorDock::Left => entelechy_session::play::Placement {
                x: w,
                y: 0,
                width: win_w.saturating_sub(w),
                height: win_h,
            },
            InspectorDock::Bottom => entelechy_session::play::Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h.saturating_sub(h),
            },
            InspectorDock::Float => full,
        }
    }

    /// Active visual layout mode inside the `GRAPH` tab (`Nebula`, `Ring`, `Flow`, or `Seed`).
    pub fn graph_mode(&self) -> GraphLayoutMode {
        self.graph.mode()
    }

    /// Switches the `GRAPH` visual layout mode (`nebula`, `ring`, `flow`, `seed`) and opens `GRAPH`.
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

    /// Currently selected visible node ID in the Houdini Graph inspector, or
    /// `None` when inspecting scene-level global parameters.
    pub fn selected_graph_node(&self) -> Option<&str> {
        self.graph.selected()
    }

    /// Pulses node stars matching `kernel_id` when AI publishes or composes a kernel.
    pub fn mark_kernel_touched(&mut self, kernel_id: impl Into<String>) {
        self.graph.mark_kernel_touched(kernel_id);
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
        self.graph.request_fit();
        if self.tab == InspectorTab::Session {
            self.cmd_focused = true;
        }
        self.bump();
    }

    /// Desired OS pointer cursor for the current hover or drag state.
    pub fn cursor_hint(&self) -> InspectorCursor {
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
        if self.panel_drag.is_some() || self.graph_drag.is_some() {
            return InspectorCursor::Grabbing;
        }
        if !self.open {
            return InspectorCursor::Default;
        }
        let Some((hx, hy)) = self.hover_pos else {
            return InspectorCursor::Default;
        };
        match self.layout.hit_test(hx, hy) {
            Some(HitTarget::ResizeEdge(ResizeEdge::Left | ResizeEdge::Right))
            | Some(HitTarget::GraphSplitter { wide: true }) => InspectorCursor::ResizeEW,
            Some(HitTarget::ResizeEdge(ResizeEdge::Top))
            | Some(HitTarget::GraphSplitter { wide: false }) => InspectorCursor::ResizeNS,
            Some(HitTarget::ResizeEdge(ResizeEdge::BottomRight)) => InspectorCursor::ResizeNWSE,
            Some(HitTarget::HeaderDrag | HitTarget::GraphCanvas) => InspectorCursor::Grab,
            _ => InspectorCursor::Default,
        }
    }

    /// Whether the upgraded `DEBUG` telemetry tab is currently visible.
    pub fn wants_debug_telemetry(&self) -> bool {
        self.open && self.tab == InspectorTab::Debug
    }

    /// Whether the living `GRAPH` dataflow breathing animation should tick.
    pub fn wants_graph_animation(&self) -> bool {
        self.open && self.tab == InspectorTab::Graph
    }

    /// Whether the Inspector currently owns keyboard focus (CMD input or inline
    /// parameter text editor).
    pub fn wants_keyboard(&self) -> bool {
        self.open && (self.cmd_focused || self.param_edit.is_some())
    }

    /// Whether an active parameter scrub, splitter drag, graph drag, or scrollbar drag is in progress.
    pub fn is_scrubbing(&self) -> bool {
        self.scrub.is_some()
            || self.scroll_drag.is_some()
            || self.graph_drag.is_some()
            || self.splitter_drag.is_some()
    }

    pub(super) fn cmd_popup_visible(&self) -> bool {
        (!self.cmd_input.is_empty() && !self.cmd_popup_dismissed) || self.cmd_catalog_forced
    }

    /// Monotonic visual revision counter (used to avoid redundant GPU uploads).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether any AI-touched param or node flash timer is still active.
    pub fn has_active_flash(&self) -> bool {
        let now = Instant::now();
        self.graph.has_active_flash()
            || self
                .param_ai_touch
                .values()
                .any(|t| now.duration_since(*t) < AI_TOUCH_FLASH)
    }

    /// Prunes expired AI-touch flashes and bumps revision when the visual state
    /// changes.
    pub fn tick(&mut self) {
        let mut changed = self.graph.tick();
        if !self.param_ai_touch.is_empty() {
            let now = Instant::now();
            let before = self.param_ai_touch.len();
            self.param_ai_touch
                .retain(|_, at| now.duration_since(*at) < AI_TOUCH_FLASH);
            changed |= self.param_ai_touch.len() != before;
        }
        if changed {
            self.bump();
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
        self.open = true;
        self.tab = tab;
        self.param_edit = None;
        self.scrub = None;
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
            || self.cmd_focused
            || self.param_edit.is_some()
            || self.scrub.is_some()
            || self.scroll_drag.is_some()
            || self.panel_drag.is_some()
            || self.panel_resize.is_some()
            || self.splitter_drag.is_some()
            || self.graph_drag.is_some()
        {
            self.open = false;
            self.cmd_focused = false;
            self.param_edit = None;
            self.scrub = None;
            self.scroll_drag = None;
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
        if self.cmd_focused || self.param_edit.is_some() {
            self.cmd_focused = false;
            self.param_edit = None;
            self.cmd_catalog_forced = false;
            self.bump();
        }
    }

    /// Cancels any active parameter scrub, scrollbar drag, graph drag, or panel
    /// drag/resize (e.g. on window focus loss).
    pub fn cancel_drags(&mut self) {
        let mut changed = false;
        changed |= self.scrub.take().is_some();
        changed |= self.scroll_drag.take().is_some();
        changed |= self.panel_drag.take().is_some();
        changed |= self.panel_resize.take().is_some();
        changed |= self.splitter_drag.take().is_some();
        changed |= self.graph_drag.take().is_some();
        if changed {
            self.bump();
        }
    }

    /// Clears transient drag/edit state after a scene switch.
    pub fn on_scene_switch(&mut self) {
        self.param_scroll = 0;
        self.debug_preview_scroll = 0;
        self.scrub = None;
        self.scroll_drag = None;
        self.panel_drag = None;
        self.panel_resize = None;
        self.splitter_drag = None;
        self.graph_drag = None;
        self.last_graph_wheel = None;
        self.graph.on_scene_switch();
        self.param_edit = None;
        self.param_ai_touch.clear();
        self.cmd_selected = 0;
        self.cmd_suggest_scroll = 0;
        self.cmd_navigated = false;
        self.cmd_catalog_forced = false;
        self.cmd_popup_dismissed = false;
        self.cmd_suggestions.clear();
        self.bump();
    }

    /// Highlights a parameter row briefly when changed over the Creation Protocol.
    pub fn mark_param_touched(&mut self, name: impl Into<String>) {
        self.param_ai_touch.insert(name.into(), Instant::now());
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
        };
        if from != "cmd" {
            self.stream.push_back(StreamEntry::Protocol(ev.clone()));
            while self.stream.len() > MAX_CONSOLE_LINES + MAX_PROTOCOL_EVENTS {
                self.stream.pop_front();
            }
            self.cmd_scroll_from_bottom = 0;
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

    /// Appends a line to the unified `SESSION` stream.
    pub fn push_console_line(&mut self, kind: ConsoleLineKind, text: impl Into<String>) {
        let raw = text.into();
        for piece in raw.lines() {
            let line = ConsoleLine {
                kind,
                text: piece.to_owned(),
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
    }
}
