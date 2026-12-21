//! Unified Minimalist Soul collapsible, draggable, and 4-way dockable Studio
//! Inspector (`F12`, `Cmd/Ctrl+\`, `F1`/`Cmd+K` -> `SESSION`, `F10` -> `DEBUG`,
//! or edge pill) for `entelechy-player`.
//!
//! Consolidates the Houdini-style live Node Graph + Contextual Parameter Pane,
//! upgraded F10 telemetry, and Human × AI co-creation console into one
//! translucent Obsidian + Solar-Gold glass surface with zero external GUI
//! dependencies (`0` bytes in standalone `entelechy-runner`):
//!
//! - **GRAPH** (Houdini Network × Parameter Pane): interactive 4-mode visual
//!   node graph (`nebula`, `ring`, `flow`, `seed`) with pan, cursor zoom,
//!   single-node drag, subgraph folding, AI live pulse, and double-click GPU
//!   preview flag. Clicking any node scopes the parameter pane to that node's
//!   bound live parameters, kernel manifest defaults, ports, generation, and
//!   `[pv]` toggle; clicking empty canvas returns to all scene-level parameters.
//! - **DEBUG** (upgraded F10 + F6): live FPS & CPU/GPU/Wait/Present metrics,
//!   clickable GPU per-node hotspot bars, Host/GPU VRAM map, and direct Node
//!   Preview picker with `all`/`img` filter.
//! - **SESSION** (unified Human × AI co-creation stream): live Creation
//!   Protocol / MCP door, clickable AI op stream with concrete multi-line
//!   payloads & code excerpts, and persistent command / raw JSON console with
//!   on-typing autocomplete and inline ghost completions.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use entelechy_kernel::Value;
use entelechy_session::Session;
use entelechy_session::play::hud;

use crate::graph_canvas::{GraphCanvas, GraphLayoutMode, GraphNodeKind};

const MAX_PROTOCOL_EVENTS: usize = 96;
const MAX_CONSOLE_LINES: usize = 160;
const MAX_CMD_HISTORY: usize = 64;
const AI_TOUCH_FLASH: Duration = Duration::from_millis(2500);

// Obsidian Glass + Solar-Gold Minimalist Soul palette (`0xAARRGGBB`).
const GLASS_BG: u32 = 0xE40A_0B10;
const PILL_BG: u32 = 0xD80C_0E15;
const HEADER_BG: u32 = 0xEE10_121A;
const CARD_BG: u32 = 0xE613_1620;
const ROW_HOVER_BG: u32 = 0xEA1C_1F2B;
const ROW_SEL_BG: u32 = 0xF022_1C0E;
const INPUT_BG: u32 = 0xF414_1823;
const TRACK_BG: u32 = 0xFF1D_212E;
const TRACK_FILL: u32 = 0xFFFF_B000;
const TRACK_FILL_AI: u32 = 0xFF56_E39F;
const BORDER_GOLD: u32 = 0xCCFF_B000;
const BORDER_SUBTLE: u32 = 0xCC28_2C3A;
const DIVIDER: u32 = 0xFF23_2734;
const GOLD: u32 = 0xFFFF_B000;
const IVORY: u32 = 0xFFFF_F6E0;
const TEXT: u32 = 0xFFD8_DCE6;
const MUTED: u32 = 0xFF83_8A9C;
const EMERALD: u32 = 0xFF56_E39F;
const EMERALD_BG: u32 = 0xEC0E_261A;
const CRIMSON: u32 = 0xFFFF_7B72;
const CRIMSON_BG: u32 = 0xEC29_0F11;
const CYAN: u32 = 0xFF68_D4F8;
const BTN_BG: u32 = 0xFF1A_1E2A;
const BTN_HOVER_BG: u32 = 0xFF26_2B3B;
const BTN_GOLD_BG: u32 = 0xFF2B_220D;

const PEN_SWATCH_RGB: [u32; 4] = [0x00FF_4B5C, 0x00FF_B000, 0x0038_D8FF, 0x003F_E08A];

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
    /// Hovering over the draggable Inspector header bar.
    Grab,
    /// Actively dragging the Inspector panel.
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
    /// Houdini-style 3-mode Node Graph (`nebula`, `ring`, `flow`) fused with
    /// contextual node & scene live parameters.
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

/// One captured Creation Protocol request/response event for the `PROTO` tab.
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

/// Visual tone for one line in the persistent `CMD` console log.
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
    /// Copy arbitrary Inspector text (e.g. a `PROTO` event summary) to the clipboard.
    CopyText(String),
    /// Execute a command or raw JSON protocol line entered in the `CMD` console.
    SubmitCommand(String),
    /// A scene parameter was changed directly through the `PARAMS` tab.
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
    /// Whether the right-docked Inspector drawer is currently expanded.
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

    /// Whether the Studio Inspector is currently maximized to fill the window.
    pub fn is_maximized(&self) -> bool {
        self.open && self.maximized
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

    /// Active visual layout mode inside the `GRAPH` tab (`Nebula`, `Ring`, or `Flow`).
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

    fn cmd_popup_visible(&self) -> bool {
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

    /// Expands the Inspector drawer onto `tab` (or collapses it if already open
    /// on that exact tab when `toggle_if_same` is true).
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

    /// Returns the `CMD` console output lines (oldest first).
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

    /// Handles pointer movement (updates hover feedback, panel drag/resize, and param scrubs).
    pub fn on_cursor_moved(
        &mut self,
        px: f64,
        py: f64,
        shift: bool,
        session: &mut Session,
    ) -> InspectorAction {
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;

        if let Some(sp) = self.splitter_drag {
            let delta = if sp.wide {
                px - sp.start_px
            } else {
                py - sp.start_py
            };
            let span = sp.span_px.max(120.0);
            self.graph_split_ratio = (sp.start_ratio + (delta / span) as f32).clamp(0.22, 0.80);
            self.bump();
            return InspectorAction::Consumed;
        }

        if let Some(resize) = self.panel_resize {
            let s = self.layout.scale.max(1) as f64;
            let (win_w, win_h) = self.last_win;
            let win_w_l = (win_w as f64 / s).max(320.0) as f32;
            let win_h_l = (win_h as f64 / s).max(240.0) as f32;
            let dx = ((px - resize.start_px) / s) as f32;
            let dy = ((py - resize.start_py) / s) as f32;
            match resize.edge {
                ResizeEdge::Left => {
                    let max_w = (win_w_l * 0.65).max(240.0);
                    self.side_w_logical = (resize.start_w_logical - dx).clamp(240.0, max_w);
                }
                ResizeEdge::Right => {
                    let max_w = (win_w_l * 0.65).max(240.0);
                    self.side_w_logical = (resize.start_w_logical + dx).clamp(240.0, max_w);
                }
                ResizeEdge::Top => {
                    let max_h = (win_h_l * 0.72).max(180.0);
                    self.bottom_h_logical = Some((resize.start_h_logical - dy).clamp(180.0, max_h));
                }
                ResizeEdge::BottomRight => {
                    let max_w = (win_w_l - 16.0).max(280.0);
                    let max_h = (win_h_l - 16.0).max(200.0);
                    self.float_w_logical = (resize.start_w_logical + dx).clamp(280.0, max_w);
                    self.float_h_logical = (resize.start_h_logical + dy).clamp(200.0, max_h);
                }
            }
            self.bump();
            return InspectorAction::Consumed;
        }

        if let Some(mut drag) = self.panel_drag {
            let s = self.layout.scale.max(1) as f64;
            if !drag.moved {
                let d_logical = (px - drag.start_px).hypot(py - drag.start_py) / s;
                if d_logical >= 5.0 {
                    drag.moved = true;
                }
            }
            if drag.moved {
                let (win_w, win_h) = self.last_win;
                let fw_px =
                    (self.float_w_logical as f64 * s).min((win_w as f64 - 16.0 * s).max(200.0));
                let fh_px =
                    (self.float_h_logical as f64 * s).min((win_h as f64 - 16.0 * s).max(160.0));
                let max_x = (win_w as f64 - fw_px).max(0.0);
                let max_y = (win_h as f64 - fh_px).max(0.0);
                let nx = (px - drag.grab_offset_x).clamp(0.0, max_x);
                let ny = (py - drag.grab_offset_y).clamp(0.0, max_y);
                self.float_pos_logical = Some(((nx / s) as f32, (ny / s) as f32));

                let snap_margin = 44.0 * s;
                drag.snap_preview = if px <= snap_margin {
                    Some(InspectorDock::Left)
                } else if px >= (win_w as f64 - snap_margin).max(snap_margin) {
                    Some(InspectorDock::Right)
                } else if py >= (win_h as f64 - snap_margin).max(snap_margin) {
                    Some(InspectorDock::Bottom)
                } else {
                    None
                };
                self.bump();
            }
            self.panel_drag = Some(drag);
            return InspectorAction::Consumed;
        }

        if let Some(mut drag) = self.graph_drag.take() {
            let s = self.layout.scale.max(1);
            if !drag.moved {
                let d_logical = (px - drag.start_px).hypot(py - drag.start_py) / s as f64;
                if d_logical >= 4.0 {
                    drag.moved = true;
                }
            }
            if drag.moved {
                let dx = px - drag.last_px;
                let dy = py - drag.last_py;
                if let Some(id) = &drag.node_id {
                    self.graph.drag_node_by(id, dx, dy, s);
                } else {
                    self.graph.pan_by(dx, dy, s);
                }
                self.bump();
            }
            drag.last_px = px;
            drag.last_py = py;
            self.graph_drag = Some(drag);
            return InspectorAction::Consumed;
        }

        if let Some(drag) = self.scroll_drag {
            self.apply_scrollbar_drag(drag, py);
            return InspectorAction::Consumed;
        }

        if let Some(mut drag) = self.scrub.take() {
            let scale = self.layout.scale.max(1) as f64;
            let dx_logical = (px - drag.start_x) / scale;
            if dx_logical.abs() >= 3.0 {
                drag.moved = true;
            }
            let action = if drag.moved {
                if let Some(next_val) =
                    scrub_value(&drag.start_value, drag.component, dx_logical, shift)
                    && session.set_param(&drag.name, next_val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged {
                        name: drag.name.clone(),
                        value: next_val,
                    }
                } else {
                    InspectorAction::Consumed
                }
            } else {
                InspectorAction::Consumed
            };
            self.scrub = Some(drag);
            return action;
        }

        let inside = self.contains_point(px, py);
        let next_hover = inside.then_some((ux, uy));
        let mut graph_hover_changed = false;
        if self.open && self.tab == InspectorTab::Graph {
            let hit_node = if let (Some(bounds), Some((hx, hy))) = (self.layout.bounds, next_hover)
                && matches!(self.layout.hit_test(hx, hy), Some(HitTarget::GraphCanvas))
            {
                let lx = hx.saturating_sub(bounds.x);
                let ly = hy.saturating_sub(bounds.y);
                self.graph.hit_test_node(lx, ly).map(|h| h.id.clone())
            } else {
                None
            };
            graph_hover_changed = self.graph.set_hovered(hit_node);
        }
        if next_hover != self.hover_pos || graph_hover_changed {
            let prev_target = self
                .hover_pos
                .and_then(|(x, y)| self.layout.hit_test(x, y))
                .cloned();
            let next_target = next_hover
                .and_then(|(x, y)| self.layout.hit_test(x, y))
                .cloned();
            self.hover_pos = next_hover;
            if prev_target != next_target || graph_hover_changed {
                self.bump();
            }
        }
        if inside {
            InspectorAction::Consumed
        } else {
            InspectorAction::PassThrough
        }
    }

    /// Handles mouse button press/release in physical window coordinates.
    pub fn on_mouse_button(
        &mut self,
        px: f64,
        py: f64,
        pressed: bool,
        is_left: bool,
        session: &mut Session,
        protocol: &ProtocolStatus,
    ) -> InspectorAction {
        if !pressed {
            if is_left && self.splitter_drag.take().is_some() {
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && self.panel_resize.take().is_some() {
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && let Some(drag) = self.panel_drag.take() {
                if drag.moved {
                    self.maximized = false;
                    self.dock = drag.snap_preview.unwrap_or(InspectorDock::Float);
                    self.graph.request_fit();
                } else {
                    let now = Instant::now();
                    let is_double = self
                        .last_header_click
                        .is_some_and(|at| now.duration_since(at) <= Duration::from_millis(360));
                    if is_double {
                        self.last_header_click = None;
                        self.maximized = !self.maximized;
                        self.graph.request_fit();
                    } else {
                        self.last_header_click = Some(now);
                    }
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && let Some(drag) = self.graph_drag.take() {
                if !drag.moved {
                    match drag.node_id {
                        Some(id) => {
                            let is_double = self.graph.record_click(&id);
                            if let Some(pfx) = id.strip_prefix("grp:") {
                                if is_double {
                                    self.graph.expand_group(pfx);
                                } else {
                                    self.graph.select(Some(id));
                                }
                                self.param_scroll = 0;
                            } else if id.starts_with("out:") {
                                self.graph.select(Some(id));
                                self.param_scroll = 0;
                                if is_double {
                                    self.bump();
                                    return InspectorAction::SelectPreviewNode(None);
                                }
                            } else if id.starts_with("in:") {
                                self.graph.select(Some(id));
                                self.param_scroll = 0;
                            } else {
                                self.graph.select(Some(id.clone()));
                                self.param_scroll = 0;
                                if is_double {
                                    let next_pv =
                                        if self.last_preview_node.as_deref() == Some(id.as_str()) {
                                            None
                                        } else {
                                            Some(id)
                                        };
                                    self.bump();
                                    return InspectorAction::SelectPreviewNode(next_pv);
                                }
                            }
                        }
                        None => {
                            self.graph.clear_click_history();
                            self.graph.select(None);
                            self.param_scroll = 0;
                        }
                    }
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && self.scroll_drag.take().is_some() {
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && let Some(drag) = self.scrub.take() {
                if !drag.moved {
                    let cur = current_param_value(session, &drag.name)
                        .unwrap_or_else(|| drag.start_value.clone());
                    let text = format_edit_value(&cur, drag.component);
                    let cursor = text.chars().count();
                    self.param_edit = Some(ParamInlineEdit {
                        name: drag.name,
                        component: drag.component,
                        input: text,
                        cursor,
                    });
                    self.cmd_focused = false;
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            return if self.contains_point(px, py) {
                InspectorAction::Consumed
            } else {
                InspectorAction::PassThrough
            };
        }

        if !self.contains_point(px, py) {
            if self.wants_keyboard() {
                self.blur_keyboard();
            }
            return InspectorAction::PassThrough;
        }

        if !is_left {
            return InspectorAction::Consumed;
        }

        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;
        let Some(target) = self.layout.hit_test(ux, uy).cloned() else {
            return InspectorAction::Consumed;
        };

        if !matches!(target, HitTarget::ParamEditBox) && self.param_edit.is_some() {
            self.param_edit = None;
            self.bump();
        }
        if !matches!(
            target,
            HitTarget::CmdInputBox
                | HitTarget::CmdSuggestionRow(_)
                | HitTarget::CmdHelp
                | HitTarget::CmdClear
                | HitTarget::CmdLogArea
                | HitTarget::SelectProtocolEvent(_)
                | HitTarget::CopyProtocolEvent(_)
                | HitTarget::CopyMcp
                | HitTarget::StartServe
                | HitTarget::SetDock(_)
                | HitTarget::HeaderDrag
                | HitTarget::ResizeEdge(_)
                | HitTarget::Scrollbar(ScrollKind::SessionStream | ScrollKind::CmdSuggestions)
        ) && self.cmd_focused
        {
            self.cmd_focused = false;
            self.bump();
        }

        match target {
            HitTarget::ToggleCollapsed => {
                self.toggle();
                InspectorAction::Consumed
            }
            HitTarget::ToggleMaximize => {
                self.toggle_maximize();
                InspectorAction::Consumed
            }
            HitTarget::SetDock(dock) => {
                self.dock = dock;
                self.maximized = false;
                self.panel_drag = None;
                self.panel_resize = None;
                self.splitter_drag = None;
                self.graph.request_fit();
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::HeaderDrag => {
                let s = self.layout.scale.max(1) as f64;
                let bounds = self.layout.bounds.unwrap_or(Rect {
                    x: 0,
                    y: 0,
                    w: (self.float_w_logical as f64 * s) as u32,
                    h: (self.float_h_logical as f64 * s) as u32,
                });
                let fw_px = (self.float_w_logical as f64 * s)
                    .min((self.last_win.0 as f64 - 16.0 * s).max(200.0));
                let grab_offset_x = if self.dock == InspectorDock::Float {
                    (px - bounds.x as f64).clamp(16.0 * s, (fw_px - 16.0 * s).max(16.0 * s))
                } else {
                    let frac = ((px - bounds.x as f64) / bounds.w.max(1) as f64).clamp(0.08, 0.92);
                    (frac * fw_px).clamp(20.0 * s, (fw_px - 20.0 * s).max(20.0 * s))
                };
                let grab_offset_y = (py - bounds.y as f64).clamp(4.0 * s, 18.0 * s);
                self.panel_drag = Some(PanelDrag {
                    start_px: px,
                    start_py: py,
                    grab_offset_x,
                    grab_offset_y,
                    moved: false,
                    snap_preview: None,
                });
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ResizeEdge(edge) => {
                let s = self.layout.scale.max(1) as f32;
                let (cur_w, cur_h) = self
                    .layout
                    .bounds
                    .map(|b| (b.w as f32 / s, b.h as f32 / s))
                    .unwrap_or((self.float_w_logical, self.float_h_logical));
                self.panel_resize = Some(PanelResize {
                    edge,
                    start_px: px,
                    start_py: py,
                    start_w_logical: cur_w,
                    start_h_logical: cur_h,
                });
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::Tab(tab) => {
                self.tab = tab;
                self.cmd_focused = tab == InspectorTab::Session;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ActionFork => InspectorAction::ForkCapsule,
            HitTarget::GraphCanvas => {
                let hit_id = self.layout.bounds.and_then(|b| {
                    let lx = ux.saturating_sub(b.x);
                    let ly = uy.saturating_sub(b.y);
                    self.graph.hit_test_node(lx, ly).map(|h| h.id.clone())
                });
                self.graph_drag = Some(GraphDrag {
                    node_id: hit_id,
                    start_px: px,
                    start_py: py,
                    last_px: px,
                    last_py: py,
                    moved: false,
                });
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphSplitter { wide } => {
                self.splitter_drag = Some(SplitterDrag {
                    wide,
                    start_px: px,
                    start_py: py,
                    start_ratio: self.graph_split_ratio,
                    span_px: self.layout.graph_split_span.max(120) as f64,
                });
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphLayout(mode) => {
                self.graph.set_mode(mode);
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphFit => {
                self.graph.request_fit();
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphToggleGroups => {
                self.graph.toggle_all_groups();
                self.param_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphSelectNode(node_opt) => {
                self.graph.select(node_opt);
                self.param_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphExpandGroup(pfx) => {
                self.graph.expand_group(&pfx);
                self.param_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::TogglePreviewFilter => {
                self.debug_preview_images_only = !self.debug_preview_images_only;
                self.debug_preview_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SelectPreviewNode(node) => InspectorAction::SelectPreviewNode(node),
            HitTarget::StartServe => InspectorAction::StartServe(None),
            HitTarget::CopyMcp => match protocol.attach_command() {
                Some(cmd) => InspectorAction::CopyAttachCommand(cmd),
                None => InspectorAction::Consumed,
            },
            HitTarget::SelectProtocolEvent(seq) => {
                if self.selected_event == Some(seq) {
                    self.selected_event = None;
                } else {
                    self.selected_event = Some(seq);
                    self.cmd_catalog_forced = false;
                    self.cmd_popup_dismissed = true;
                    self.cmd_navigated = false;
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CopyProtocolEvent(seq) => {
                if let Some(ev) = self.protocol_events.iter().find(|e| e.seq == seq) {
                    let msg = if ev.summary.is_empty() {
                        if ev.ok { "ok" } else { "error" }
                    } else {
                        ev.summary.as_str()
                    };
                    let detail = if ev.detail.is_empty() {
                        String::new()
                    } else {
                        format!(" {}", ev.detail)
                    };
                    let sep = if msg.contains('\n') { "\n" } else { ": " };
                    let text = format!(
                        "#{} {}{} ({}, {:.1}ms){sep}{}",
                        ev.seq, ev.op, detail, ev.from, ev.elapsed_ms, msg
                    );
                    InspectorAction::CopyText(text)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamToggleBool(name) => {
                let next = match current_param_value(session, &name) {
                    Some(Value::Bool(b)) => Value::Bool(!b),
                    _ => Value::Bool(true),
                };
                if session.set_param(&name, next.clone()).is_ok() {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: next }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamReset(name) => {
                let default_val = session.graph().and_then(|g| {
                    g.params
                        .iter()
                        .find(|p| p.name == name)
                        .map(|p| p.default.clone())
                });
                if let Some(val) = default_val
                    && session.set_param(&name, val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: val }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamResetAll => {
                let to_reset: Vec<(String, Value)> = session
                    .graph()
                    .map(|g| {
                        let overrides = session.params();
                        g.params
                            .iter()
                            .filter(|p| overrides.contains_key(&p.name))
                            .map(|p| (p.name.clone(), p.default.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut count = 0usize;
                for (name, val) in to_reset {
                    if session.set_param(&name, val).is_ok() {
                        count += 1;
                    }
                }
                if count > 0 {
                    self.bump();
                    InspectorAction::ParamsReset(count)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamScrub { name, component } => {
                if let Some(cur) = current_param_value(session, &name) {
                    self.scrub = Some(ScrubDrag {
                        name,
                        component,
                        start_x: px,
                        start_value: cur,
                        moved: false,
                    });
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::ParamEditBox => InspectorAction::Consumed,
            HitTarget::CmdInputBox => {
                self.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CmdHelp => {
                self.cmd_focused = true;
                self.submit_cmd_line("help".to_owned())
            }
            HitTarget::CmdClear => {
                self.cmd_lines.clear();
                self.protocol_events.clear();
                self.stream.clear();
                self.selected_event = None;
                self.cmd_scroll_from_bottom = 0;
                self.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CmdLogArea => {
                self.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CmdSuggestionRow(idx) => {
                self.cmd_focused = true;
                if let Some(sug) = self.cmd_suggestions.get(idx).cloned() {
                    self.apply_cmd_suggestion(&sug, true)
                } else {
                    self.bump();
                    InspectorAction::Consumed
                }
            }
            HitTarget::Scrollbar(kind) => {
                if let Some(sb) = self
                    .layout
                    .scrollbars
                    .iter()
                    .copied()
                    .find(|m| m.kind == kind)
                {
                    let on_thumb = py >= sb.thumb_y as f64
                        && py <= (sb.thumb_y.saturating_add(sb.thumb_h)) as f64;
                    let grab_offset_y = if on_thumb {
                        py - sb.thumb_y as f64
                    } else {
                        (sb.thumb_h as f64) * 0.5
                    };
                    let drag = ScrollbarDrag {
                        kind: sb.kind,
                        grab_offset_y,
                        track_y: sb.track.y,
                        track_h: sb.track.h,
                        thumb_h: sb.thumb_h,
                        max_scroll: sb.max_scroll,
                        inverted: sb.inverted,
                    };
                    self.scroll_drag = Some(drag);
                    if !on_thumb {
                        self.apply_scrollbar_drag(drag, py);
                    } else {
                        self.bump();
                    }
                }
                InspectorAction::Consumed
            }
            HitTarget::DrawerBody => InspectorAction::Consumed,
        }
    }

    fn apply_scrollbar_drag(&mut self, drag: ScrollbarDrag, py: f64) {
        let travel = drag.track_h.saturating_sub(drag.thumb_h).max(1) as f64;
        let thumb_top = (py - drag.grab_offset_y - drag.track_y as f64).clamp(0.0, travel);
        let frac = thumb_top / travel;
        let raw_pos = (frac * drag.max_scroll as f64).round() as usize;
        let next = if drag.inverted {
            drag.max_scroll.saturating_sub(raw_pos.min(drag.max_scroll))
        } else {
            raw_pos.min(drag.max_scroll)
        };
        let slot = match drag.kind {
            ScrollKind::Params => &mut self.param_scroll,
            ScrollKind::DebugNodes => &mut self.debug_preview_scroll,
            ScrollKind::SessionStream => &mut self.cmd_scroll_from_bottom,
            ScrollKind::CmdSuggestions => &mut self.cmd_suggest_scroll,
        };
        if *slot != next {
            *slot = next;
            self.bump();
        }
    }

    fn reset_cmd_selection(&mut self) {
        self.cmd_selected = 0;
        self.cmd_suggest_scroll = 0;
        self.cmd_navigated = false;
        self.cmd_popup_dismissed = false;
    }

    fn submit_cmd_line(&mut self, raw: String) -> InspectorAction {
        let line = raw.trim().to_owned();
        self.cmd_input.clear();
        self.cmd_cursor = 0;
        self.cmd_history_pos = None;
        self.cmd_catalog_forced = false;
        self.reset_cmd_selection();
        self.bump();
        if line.is_empty() {
            return InspectorAction::Consumed;
        }
        if self.cmd_history.last().map(String::as_str) != Some(line.as_str()) {
            self.cmd_history.push(line.clone());
            if self.cmd_history.len() > MAX_CMD_HISTORY {
                self.cmd_history.remove(0);
            }
        }
        let echo = if line.starts_with('{') || line.starts_with(':') {
            line.clone()
        } else {
            format!(": {line}")
        };
        self.push_console_line(ConsoleLineKind::Prompt, echo);
        InspectorAction::SubmitCommand(line)
    }

    fn apply_cmd_suggestion(
        &mut self,
        sug: &crate::cmd::CommandSuggestion,
        execute_quick: bool,
    ) -> InspectorAction {
        if execute_quick && let Some(exec) = &sug.quick_exec {
            return self.submit_cmd_line(exec.clone());
        }
        if let Some(comp) = &sug.completion {
            self.cmd_input = comp.clone();
            self.cmd_cursor = self.cmd_input.chars().count();
            self.cmd_history_pos = None;
            self.cmd_catalog_forced = false;
            self.reset_cmd_selection();
            self.cmd_focused = true;
            self.bump();
        }
        InspectorAction::Consumed
    }

    /// Handles mouse wheel scrolling when the pointer is over the Inspector.
    pub fn on_wheel(
        &mut self,
        px: f64,
        py: f64,
        delta_y: f32,
        shift: bool,
        session: &mut Session,
    ) -> InspectorAction {
        if !self.open || !self.contains_point(px, py) {
            return InspectorAction::PassThrough;
        }
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;
        let steps = if delta_y > 0.0 {
            1i32
        } else if delta_y < 0.0 {
            -1i32
        } else {
            return InspectorAction::Consumed;
        };

        if self.tab == InspectorTab::Graph {
            if matches!(self.layout.hit_test(ux, uy), Some(HitTarget::GraphCanvas))
                && let Some(bounds) = self.layout.bounds
            {
                let lx = (px - bounds.x as f64).max(0.0);
                let ly = (py - bounds.y as f64).max(0.0);
                self.graph.zoom_at(lx, ly, steps as f32, self.layout.scale);
                self.bump();
                return InspectorAction::Consumed;
            }
            if let Some(HitTarget::ParamScrub { name, component }) =
                self.layout.hit_test(ux, uy).cloned()
                && let Some(cur) = current_param_value(session, &name)
                && let Some(next_val) = nudge_value(&cur, component, steps, shift)
                && session.set_param(&name, next_val.clone()).is_ok()
            {
                self.bump();
                return InspectorAction::ParamChanged {
                    name,
                    value: next_val,
                };
            }
        }

        match self.tab {
            InspectorTab::Graph => {
                let total = if self.layout.param_total_count > 0 {
                    self.layout.param_total_count
                } else {
                    session.graph().map(|g| g.params.len()).unwrap_or(0)
                };
                let max_scroll = total.saturating_sub(self.layout.visible_param_rows.max(1));
                if steps > 0 {
                    self.param_scroll = self.param_scroll.saturating_sub(1);
                } else {
                    self.param_scroll = (self.param_scroll + 1).min(max_scroll);
                }
                self.bump();
            }
            InspectorTab::Debug => {
                let total = if self.layout.debug_preview_count > 0 {
                    self.layout.debug_preview_count
                } else {
                    session.graph().map(|g| g.nodes.len() + 1).unwrap_or(1)
                };
                let max_scroll = total.saturating_sub(self.layout.visible_debug_nodes.max(1));
                if steps > 0 {
                    self.debug_preview_scroll = self.debug_preview_scroll.saturating_sub(1);
                } else {
                    self.debug_preview_scroll = (self.debug_preview_scroll + 1).min(max_scroll);
                }
                self.bump();
            }
            InspectorTab::Session => {
                let on_suggestions = self.cmd_popup_visible()
                    && matches!(
                        self.layout.hit_test(ux, uy),
                        Some(
                            HitTarget::CmdSuggestionRow(_)
                                | HitTarget::Scrollbar(ScrollKind::CmdSuggestions)
                        )
                    );
                if on_suggestions {
                    let total = self.cmd_suggestions.len();
                    let max_scroll =
                        total.saturating_sub(self.layout.visible_cmd_suggestions.max(1));
                    if steps > 0 {
                        self.cmd_suggest_scroll = self.cmd_suggest_scroll.saturating_sub(1);
                    } else {
                        self.cmd_suggest_scroll = (self.cmd_suggest_scroll + 1).min(max_scroll);
                    }
                } else {
                    let total = self.layout.total_cmd_visual_lines.max(self.stream.len());
                    let max_scroll = total.saturating_sub(self.layout.visible_cmd_lines.max(1));
                    if steps > 0 {
                        self.cmd_scroll_from_bottom =
                            (self.cmd_scroll_from_bottom + 2).min(max_scroll);
                    } else {
                        self.cmd_scroll_from_bottom = self.cmd_scroll_from_bottom.saturating_sub(2);
                    }
                }
                self.bump();
            }
        }
        InspectorAction::Consumed
    }

    /// Handles keyboard input while [`Self::wants_keyboard`] is true.
    pub fn on_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        session: &mut Session,
        cmd_palette: &crate::cmd::CommandPalette,
        clipboard_text: Option<String>,
    ) -> InspectorAction {
        if !self.wants_keyboard() {
            return InspectorAction::PassThrough;
        }

        if self.param_edit.is_some() {
            return self.handle_param_edit_key(key_name, text, shortcut, session);
        }

        match key_name {
            "Escape" => {
                if self.cmd_popup_visible() {
                    self.cmd_catalog_forced = false;
                    self.cmd_popup_dismissed = true;
                    self.cmd_navigated = false;
                } else if self.selected_event.is_some() {
                    self.selected_event = None;
                } else {
                    self.cmd_focused = false;
                }
                self.bump();
                InspectorAction::Consumed
            }
            "Enter" => {
                if self.cmd_input.trim().is_empty() {
                    if self.cmd_catalog_forced {
                        let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                        let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                        if let Some(sug) = suggestions.get(sel) {
                            return self.apply_cmd_suggestion(sug, true);
                        }
                    }
                    return InspectorAction::Consumed;
                }
                if self.cmd_navigated && self.cmd_popup_visible() {
                    let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                    let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                    if let Some(sug) = suggestions.get(sel) {
                        return self.apply_cmd_suggestion(sug, true);
                    }
                }
                let line = self.cmd_input.clone();
                self.submit_cmd_line(line)
            }
            "Tab" => {
                if self.cmd_input.is_empty() && !self.cmd_catalog_forced {
                    self.cmd_catalog_forced = true;
                    self.cmd_popup_dismissed = false;
                    self.cmd_selected = 0;
                    self.cmd_suggest_scroll = 0;
                    self.cmd_navigated = true;
                    self.cmd_suggestions = cmd_palette.suggest(&self.cmd_input, session);
                    self.bump();
                    return InspectorAction::Consumed;
                }
                let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                if let Some(sug) = suggestions.get(sel).or_else(|| suggestions.first()) {
                    return self.apply_cmd_suggestion(sug, false);
                }
                InspectorAction::Consumed
            }
            "Backspace" => {
                backspace_at(&mut self.cmd_input, &mut self.cmd_cursor);
                self.cmd_history_pos = None;
                if self.cmd_input.is_empty() {
                    self.cmd_catalog_forced = false;
                }
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            "Delete" => {
                delete_at(&mut self.cmd_input, self.cmd_cursor);
                self.cmd_history_pos = None;
                if self.cmd_input.is_empty() {
                    self.cmd_catalog_forced = false;
                }
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowLeft" => {
                self.cmd_cursor = self.cmd_cursor.saturating_sub(1);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowRight" => {
                let len = self.cmd_input.chars().count();
                if self.cmd_cursor == len && self.cmd_popup_visible() && !self.cmd_input.is_empty()
                {
                    let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                    let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                    if let Some(sug) = suggestions.get(sel)
                        && let Some(comp) = &sug.completion
                        && ghost_suffix(&self.cmd_input, comp).is_some()
                    {
                        return self.apply_cmd_suggestion(sug, false);
                    }
                }
                self.cmd_cursor = (self.cmd_cursor + 1).min(len);
                self.bump();
                InspectorAction::Consumed
            }
            "Home" => {
                self.cmd_cursor = 0;
                self.bump();
                InspectorAction::Consumed
            }
            "End" => {
                self.cmd_cursor = self.cmd_input.chars().count();
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowUp" => {
                if self.cmd_popup_visible() && self.cmd_history_pos.is_none() {
                    let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                    if !suggestions.is_empty() {
                        let vis = self.layout.visible_cmd_suggestions.max(1);
                        if self.cmd_selected > 0 {
                            self.cmd_selected -= 1;
                            if self.cmd_selected < self.cmd_suggest_scroll {
                                self.cmd_suggest_scroll = self.cmd_selected;
                            }
                        } else {
                            self.cmd_selected = suggestions.len() - 1;
                            self.cmd_suggest_scroll = self.cmd_selected.saturating_sub(vis - 1);
                        }
                        self.cmd_navigated = true;
                        self.cmd_suggestions = suggestions;
                        self.bump();
                        return InspectorAction::Consumed;
                    }
                }
                if !self.cmd_history.is_empty() {
                    let next = match self.cmd_history_pos {
                        None => self.cmd_history.len() - 1,
                        Some(0) => 0,
                        Some(i) => i - 1,
                    };
                    self.cmd_history_pos = Some(next);
                    self.cmd_input = self.cmd_history[next].clone();
                    self.cmd_cursor = self.cmd_input.chars().count();
                    self.cmd_catalog_forced = false;
                    self.cmd_selected = 0;
                    self.cmd_suggest_scroll = 0;
                    self.cmd_navigated = false;
                    self.cmd_popup_dismissed = true;
                    self.bump();
                }
                InspectorAction::Consumed
            }
            "ArrowDown" => {
                if let Some(pos) = self.cmd_history_pos {
                    if pos + 1 < self.cmd_history.len() {
                        let next = pos + 1;
                        self.cmd_history_pos = Some(next);
                        self.cmd_input = self.cmd_history[next].clone();
                        self.cmd_popup_dismissed = true;
                    } else {
                        self.cmd_history_pos = None;
                        self.cmd_input.clear();
                        self.cmd_popup_dismissed = false;
                    }
                    self.cmd_cursor = self.cmd_input.chars().count();
                    self.cmd_selected = 0;
                    self.cmd_suggest_scroll = 0;
                    self.cmd_navigated = false;
                    self.bump();
                    return InspectorAction::Consumed;
                }
                if self.cmd_popup_visible() {
                    let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                    if !suggestions.is_empty() {
                        let vis = self.layout.visible_cmd_suggestions.max(1);
                        if self.cmd_selected + 1 < suggestions.len() {
                            self.cmd_selected += 1;
                            if self.cmd_selected >= self.cmd_suggest_scroll + vis {
                                self.cmd_suggest_scroll = self.cmd_selected + 1 - vis;
                            }
                        } else {
                            self.cmd_selected = 0;
                            self.cmd_suggest_scroll = 0;
                        }
                        self.cmd_navigated = true;
                        self.cmd_suggestions = suggestions;
                        self.bump();
                    }
                }
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                self.cmd_input.clear();
                self.cmd_cursor = 0;
                self.cmd_history_pos = None;
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                if let Some(pasted) = clipboard_text {
                    let single_line = pasted.replace(['\r', '\n'], " ");
                    insert_at(&mut self.cmd_input, &mut self.cmd_cursor, &single_line);
                    self.cmd_history_pos = None;
                    self.reset_cmd_selection();
                    self.bump();
                }
                InspectorAction::Consumed
            }
            _ if !shortcut => {
                if let Some(typed) = text {
                    insert_at(&mut self.cmd_input, &mut self.cmd_cursor, typed);
                    self.cmd_history_pos = None;
                    self.reset_cmd_selection();
                    self.bump();
                }
                InspectorAction::Consumed
            }
            _ => InspectorAction::Consumed,
        }
    }

    /// Inserts committed IME text into whichever Inspector input box is focused.
    pub fn insert_ime_text(&mut self, text: &str) -> bool {
        if let Some(edit) = &mut self.param_edit {
            insert_at(&mut edit.input, &mut edit.cursor, text);
            self.bump();
            return true;
        }
        if self.open && self.cmd_focused {
            insert_at(&mut self.cmd_input, &mut self.cmd_cursor, text);
            self.cmd_history_pos = None;
            self.reset_cmd_selection();
            self.bump();
            return true;
        }
        false
    }

    fn handle_param_edit_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        session: &mut Session,
    ) -> InspectorAction {
        let Some(mut edit) = self.param_edit.take() else {
            return InspectorAction::Consumed;
        };
        match key_name {
            "Escape" => {
                self.bump();
                InspectorAction::Consumed
            }
            "Enter" => {
                let raw = edit.input.trim();
                let next_val = if let Some(comp) = edit.component {
                    current_param_value(session, &edit.name)
                        .and_then(|cur| replace_component(&cur, comp, raw))
                } else {
                    crate::cmd::parse_param_value(session, &edit.name, raw).ok()
                };
                if let Some(val) = next_val
                    && session.set_param(&edit.name, val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged {
                        name: edit.name,
                        value: val,
                    }
                } else {
                    self.push_console_line(
                        ConsoleLineKind::Err,
                        format!("invalid value `{raw}` for param `{}`", edit.name),
                    );
                    self.bump();
                    InspectorAction::Consumed
                }
            }
            "Backspace" => {
                backspace_at(&mut edit.input, &mut edit.cursor);
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "Delete" => {
                delete_at(&mut edit.input, edit.cursor);
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowLeft" => {
                edit.cursor = edit.cursor.saturating_sub(1);
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowRight" => {
                edit.cursor = (edit.cursor + 1).min(edit.input.chars().count());
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                edit.input.clear();
                edit.cursor = 0;
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ if !shortcut => {
                if let Some(typed) = text {
                    insert_at(&mut edit.input, &mut edit.cursor, typed);
                }
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ => {
                self.param_edit = Some(edit);
                InspectorAction::Consumed
            }
        }
    }

    /// Renders either the minimal collapsed top-right handle pill or the full
    /// translucent Studio Inspector drawer into a freshly allocated [`hud::Panel`].
    pub fn render_panel(
        &mut self,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        scale: u32,
    ) -> hud::Panel {
        let mut panel = hud::Panel::default();
        self.render_into_panel(&mut panel, session, info, win_w, win_h, scale);
        panel
    }

    /// Renders the Studio Inspector in place into `panel`, reusing `panel.pixels`'
    /// existing heap allocation to eliminate per-frame large allocations and
    /// kernel page faults on HiDPI displays.
    pub fn render_into_panel(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        scale: u32,
    ) {
        self.layout.hits.clear();
        self.layout.scrollbars.clear();
        self.layout.bounds = None;
        let s = scale.max(1);
        self.layout.scale = s;
        self.last_win = (win_w, win_h);
        self.last_preview_node = info.preview_node.clone();
        if win_w < 80 * s || win_h < 60 * s {
            panel.width = 0;
            panel.height = 0;
            panel.pixels.clear();
            return;
        }

        if !self.open {
            self.render_collapsed_pill(panel, info, win_w, win_h, s);
            return;
        }
        self.render_drawer(panel, session, info, win_w, win_h, s);
    }

    /// Fast-path 24 Hz living dataflow update: when only `anim_time` changed
    /// on the active `GRAPH` tab, repaints solely the cached graph canvas
    /// animation layer in place without re-rendering chrome, buttons, text, or
    /// parameters. Returns the dirty panel row band `(y0, y1)` for partial GPU
    /// upload, or `None` when a full [`Self::render_into_panel`] pass is needed.
    pub fn render_graph_animation_only(
        &self,
        panel: &mut hud::Panel,
        anim_time: f32,
    ) -> Option<(u32, u32)> {
        if !self.open || self.tab != InspectorTab::Graph {
            return None;
        }
        self.graph.render_animation_only(panel, anim_time)
    }

    fn render_collapsed_pill(
        &mut self,
        out_panel: &mut hud::Panel,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        s: u32,
    ) {
        let (cell_w, _) = hud::glyph_cell();
        let ms_tag = info
            .frame_ms
            .map(|m| format!("{m:.1}ms"))
            .unwrap_or_else(|| "studio".to_owned());
        let core = match &info.protocol.listen_addr {
            Some(addr) => {
                let port = addr.rsplit(':').next().unwrap_or(addr.as_str());
                format!(":{port} · {ms_tag}")
            }
            None if info.protocol.serving => format!("live · {ms_tag}"),
            None if info.pen_active => format!("pen · {ms_tag}"),
            None => ms_tag,
        };
        let label = match self.dock {
            InspectorDock::Left => format!("{core} >"),
            InspectorDock::Bottom => format!("^ {core}"),
            InspectorDock::Right | InspectorDock::Float => format!("< {core}"),
        };
        let pad_x = 8 * s;
        let has_dot = info.protocol.serving || info.pen_active;
        let dot_space = if has_dot { 8 * s } else { 0 };
        let w = (pad_x * 2 + dot_space + label.len() as u32 * cell_w * s).min(win_w);
        let h = 17 * s;
        let margin = 8 * s;
        let (ox, oy) = match self.dock {
            InspectorDock::Left => (margin, margin),
            InspectorDock::Bottom => (
                win_w.saturating_sub(w + margin),
                win_h.saturating_sub(h + margin),
            ),
            InspectorDock::Right | InspectorDock::Float => {
                (win_w.saturating_sub(w + margin), margin)
            }
        };

        let bounds = Rect { x: ox, y: oy, w, h };
        self.layout.bounds = Some(bounds);
        self.layout.hits.push((bounds, HitTarget::ToggleCollapsed));

        let hovered = self
            .hover_pos
            .is_some_and(|(hx, hy)| bounds.contains(hx, hy));
        let bg = if hovered { ROW_SEL_BG } else { PILL_BG };
        let border = if hovered || info.protocol.serving || info.pen_active {
            BORDER_GOLD
        } else {
            BORDER_SUBTLE
        };

        let mut panel = std::mem::take(out_panel);
        hud::reset_panel(&mut panel, w, h, bg, false, Some((ox, oy)));
        hud::stroke_rect_argb(&mut panel, 0, 0, w, h, s, border);
        let mut tx = pad_x;
        if has_dot {
            let dot_col = if info.pen_active {
                0xFF00_0000 | PEN_SWATCH_RGB[(info.pen_color_idx as usize) % 4]
            } else {
                EMERALD
            };
            hud::fill_rect_argb(&mut panel, tx, 6 * s, 5 * s, 5 * s, dot_col);
            tx += dot_space;
        }
        let text_col = if hovered { IVORY } else { GOLD };
        hud::draw_text_argb(&mut panel, &label, tx, 5 * s, s, label.len(), text_col);
        *out_panel = panel;
    }

    fn render_drawer(
        &mut self,
        out_panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        s: u32,
    ) {
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let active_drag = self.panel_drag.filter(|d| d.moved);
        let is_max = self.maximized && active_drag.is_none();
        let visual_dock = if active_drag.is_some() {
            InspectorDock::Float
        } else {
            self.dock
        };

        let (ox, oy, width, height) = self.drawer_rect(win_w, win_h, s);

        let drawer_rect = Rect {
            x: ox,
            y: oy,
            w: width,
            h: height,
        };
        self.layout.bounds = Some(drawer_rect);

        // Register resize handles FIRST (highest hit-test priority).
        if active_drag.is_none() && !is_max {
            let edge_t = 6 * s;
            match visual_dock {
                InspectorDock::Right => {
                    self.layout.hits.push((
                        Rect {
                            x: ox,
                            y: oy,
                            w: edge_t,
                            h: height,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::Left),
                    ));
                }
                InspectorDock::Left => {
                    self.layout.hits.push((
                        Rect {
                            x: ox + width.saturating_sub(edge_t),
                            y: oy,
                            w: edge_t,
                            h: height,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::Right),
                    ));
                }
                InspectorDock::Bottom => {
                    self.layout.hits.push((
                        Rect {
                            x: ox,
                            y: oy,
                            w: width,
                            h: edge_t,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::Top),
                    ));
                }
                InspectorDock::Float => {
                    let grip = 14 * s;
                    self.layout.hits.push((
                        Rect {
                            x: ox + width.saturating_sub(grip),
                            y: oy + height.saturating_sub(grip),
                            w: grip,
                            h: grip,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::BottomRight),
                    ));
                }
            }
        }

        let mut panel = std::mem::take(out_panel);
        hud::reset_panel(&mut panel, width, height, GLASS_BG, false, Some((ox, oy)));

        let border_col = if active_drag.is_some() || self.panel_resize.is_some() {
            GOLD
        } else {
            BORDER_GOLD
        };
        if is_max {
            hud::fill_rect_argb(&mut panel, 0, 0, width, s, border_col);
        } else {
            match visual_dock {
                InspectorDock::Right => {
                    hud::fill_rect_argb(&mut panel, 0, 0, s, height, border_col);
                }
                InspectorDock::Left => {
                    hud::fill_rect_argb(
                        &mut panel,
                        width.saturating_sub(s),
                        0,
                        s,
                        height,
                        border_col,
                    );
                }
                InspectorDock::Bottom => {
                    hud::fill_rect_argb(&mut panel, 0, 0, width, s, border_col);
                }
                InspectorDock::Float => {
                    hud::stroke_rect_argb(&mut panel, 0, 0, width, height, s, border_col);
                }
            }
        }

        let pad_x = 10 * s;
        let inner_w = width.saturating_sub(pad_x * 2);
        let max_cols = (inner_w / char_w).max(12) as usize;
        let (chrome_x, chrome_w) = if is_max {
            (0, width)
        } else {
            match visual_dock {
                InspectorDock::Right => (s, width.saturating_sub(s)),
                InspectorDock::Left => (0, width.saturating_sub(s)),
                InspectorDock::Bottom => (0, width),
                InspectorDock::Float => (s, width.saturating_sub(2 * s)),
            }
        };
        let top_inset = if is_max {
            s
        } else {
            match visual_dock {
                InspectorDock::Bottom | InspectorDock::Float => s,
                InspectorDock::Right | InspectorDock::Left => 0,
            }
        };

        // ---- Single-row Minimalist Draggable Header: [::] title · timing [L|B|R|F|MAX] [collapse] ----
        let header_h = 22 * s;
        hud::fill_rect_argb(
            &mut panel,
            chrome_x,
            top_inset,
            chrome_w,
            header_h.saturating_sub(top_inset),
            HEADER_BG,
        );

        let close_w = 18 * s;
        let close_h = 13 * s;
        let close_x = width.saturating_sub(pad_x + close_w);
        let close_y = 4 * s;
        let close_glyph = if is_max {
            "x"
        } else {
            match visual_dock {
                InspectorDock::Right => ">",
                InspectorDock::Left => "<",
                InspectorDock::Bottom => "v",
                InspectorDock::Float => "-",
            }
        };
        self.draw_button(
            &mut panel,
            ox,
            oy,
            close_x,
            close_y,
            close_w,
            close_h,
            close_glyph,
            s,
            false,
            HitTarget::ToggleCollapsed,
        );

        // Compact geometric Maximize/Restore + 4-way Dock selector: [L|B|R|F] [MAX]
        let dock_btn_w = 13 * s;
        let dock_gap = 2 * s;
        let mut cursor_right = close_x.saturating_sub(4 * s);
        let max_bx = cursor_right.saturating_sub(dock_btn_w);
        self.draw_maximize_button(
            &mut panel, ox, oy, max_bx, close_y, dock_btn_w, close_h, is_max, s,
        );
        cursor_right = max_bx.saturating_sub(dock_gap + 2 * s);

        let dock_modes = [
            InspectorDock::Left,
            InspectorDock::Bottom,
            InspectorDock::Right,
            InspectorDock::Float,
        ];
        for &mode in dock_modes.iter().rev() {
            let bx = cursor_right.saturating_sub(dock_btn_w);
            let is_active = !is_max && self.dock == mode && active_drag.is_none();
            let is_snap = active_drag.and_then(|d| d.snap_preview) == Some(mode);
            self.draw_dock_button(
                &mut panel,
                ox,
                oy,
                bx,
                close_y,
                dock_btn_w,
                close_h,
                mode,
                is_active || is_snap,
                s,
            );
            cursor_right = bx.saturating_sub(dock_gap);
        }

        let mut header_right = cursor_right.saturating_sub(4 * s);
        if let Some(trust) = session.capsule_trust()
            && trust.forkable
        {
            let fork_w = (4 * cell_w + 8) * s;
            let fork_x = header_right.saturating_sub(fork_w);
            self.draw_button(
                &mut panel,
                ox,
                oy,
                fork_x,
                close_y,
                fork_w,
                close_h,
                "fork",
                s,
                true,
                HitTarget::ActionFork,
            );
            header_right = fork_x.saturating_sub(5 * s);
        }

        // Subtle 2x3 drag-grip dots on the far left of the header bar.
        let grip_col = if active_drag.is_some() { GOLD } else { MUTED };
        for row in 0..3u32 {
            for col in 0..2u32 {
                hud::fill_rect_argb(
                    &mut panel,
                    pad_x + col * 3 * s,
                    6 * s + row * 3 * s,
                    s,
                    s,
                    grip_col,
                );
            }
        }
        let title_x = pad_x + 9 * s;
        let header_cols = (header_right.saturating_sub(title_x) / char_w).max(6) as usize;
        if let Some(drag) = active_drag {
            let snap_txt = match drag.snap_preview {
                Some(target) => format!("snap -> dock {}", target.label()),
                None => "drag to edge to dock · release to float".to_owned(),
            };
            hud::draw_text_argb(&mut panel, &snap_txt, title_x, 7 * s, s, header_cols, GOLD);
        } else {
            let title = if info.title.is_empty() {
                session
                    .graph()
                    .map(|g| g.name.as_str())
                    .unwrap_or("entelechy")
            } else {
                info.title.as_str()
            };
            let timing = if info.paused {
                "paused".to_owned()
            } else if info.stats.fps >= 1.0 {
                format!(
                    "{} {:.0}fps {:.1}ms",
                    info.backend,
                    info.stats.fps,
                    info.stats.gpu_ms.unwrap_or(info.stats.cpu_ms)
                )
            } else if let Some(ms) = info.frame_ms {
                format!("{} {:.1}ms", info.backend, ms)
            } else {
                info.backend.clone()
            };
            let tag = if let Some(prev) = &info.preview_node {
                format!(" · pv:{prev}")
            } else if info.pen_active {
                " · pen".to_owned()
            } else if let Some(parent_bytes) = session.forked_from() {
                format!(
                    " · fork:{:02x}{:02x}{:02x}{:02x}",
                    parent_bytes[0], parent_bytes[1], parent_bytes[2], parent_bytes[3]
                )
            } else {
                String::new()
            };
            let header_line = format!("{title} · {timing}{tag}");
            hud::draw_text_argb(
                &mut panel,
                &header_line,
                title_x,
                7 * s,
                s,
                header_cols,
                IVORY,
            );
        }

        // Push HeaderDrag AFTER header buttons so buttons take click priority.
        self.layout.hits.push((
            Rect {
                x: ox + chrome_x,
                y: oy + top_inset,
                w: chrome_w,
                h: header_h.saturating_sub(top_inset),
            },
            HitTarget::HeaderDrag,
        ));

        hud::fill_rect_argb(&mut panel, chrome_x, header_h, chrome_w, s, DIVIDER);

        // ---- Tab strip: GRAPH | DEBUG | SESSION ----
        let tab_y = header_h + s;
        let tab_h = 18 * s;
        hud::fill_rect_argb(&mut panel, chrome_x, tab_y, chrome_w, tab_h, HEADER_BG);
        let node_count = session.graph().map(|g| g.nodes.len()).unwrap_or(0);
        let graph_lbl = if node_count > 0 {
            format!("graph({node_count})")
        } else {
            "graph".to_owned()
        };
        let session_lbl = if self.protocol_seq > 0 {
            format!("session({})", self.protocol_seq)
        } else {
            "session".to_owned()
        };
        let tabs = [
            (InspectorTab::Graph, graph_lbl),
            (InspectorTab::Debug, "debug".to_owned()),
            (InspectorTab::Session, session_lbl),
        ];
        let compact_tabs = chrome_w >= 520 * s;
        let tab_w = if compact_tabs { 116 * s } else { chrome_w / 3 };
        for (idx, (tab, lbl)) in tabs.iter().enumerate() {
            let tx = chrome_x + idx as u32 * tab_w;
            let tw = if !compact_tabs && idx == 2 {
                (chrome_x + chrome_w).saturating_sub(tx)
            } else {
                tab_w
            };
            let rect = Rect {
                x: ox + tx,
                y: oy + tab_y,
                w: tw,
                h: tab_h,
            };
            let active = self.tab == *tab;
            let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
            let bg = if active {
                ROW_SEL_BG
            } else if hovered {
                ROW_HOVER_BG
            } else {
                HEADER_BG
            };
            hud::fill_rect_argb(&mut panel, tx, tab_y, tw, tab_h, bg);
            if active {
                hud::fill_rect_argb(
                    &mut panel,
                    tx,
                    tab_y + tab_h.saturating_sub(2 * s),
                    tw,
                    2 * s,
                    GOLD,
                );
            }
            let show_dot = *tab == InspectorTab::Session && info.protocol.serving;
            let dot_w = if show_dot { 7 * s } else { 0 };
            let text_w = (lbl.len() as u32 * cell_w * s).min(tw.saturating_sub(4 * s + dot_w));
            let total_w = dot_w + text_w;
            let start_x = tx + tw.saturating_sub(total_w) / 2;
            if show_dot {
                hud::fill_rect_argb(&mut panel, start_x, tab_y + 7 * s, 4 * s, 4 * s, EMERALD);
            }
            let ink = if active {
                GOLD
            } else if hovered {
                IVORY
            } else {
                MUTED
            };
            hud::draw_text_argb(
                &mut panel,
                lbl,
                start_x + dot_w,
                tab_y + 5 * s,
                s,
                (tw.saturating_sub(dot_w) / char_w).max(3) as usize,
                ink,
            );
            self.layout.hits.push((rect, HitTarget::Tab(*tab)));
        }
        hud::fill_rect_argb(&mut panel, chrome_x, tab_y + tab_h, chrome_w, s, DIVIDER);

        // ---- Active tab body ----
        let body_y = tab_y + tab_h + s;
        let footer_h = 14 * s;
        let bottom_inset = if !is_max && visual_dock == InspectorDock::Float {
            s
        } else {
            0
        };
        let body_h = height.saturating_sub(body_y + footer_h + bottom_inset);
        match self.tab {
            InspectorTab::Graph => {
                self.render_graph_tab(&mut panel, session, info, ox, oy, body_y, body_h, width, s);
            }
            InspectorTab::Debug => {
                self.render_debug_tab(&mut panel, session, info, ox, oy, body_y, body_h, width, s);
            }
            InspectorTab::Session => {
                self.render_session_tab(
                    &mut panel, session, info, ox, oy, body_y, body_h, width, s,
                );
            }
        }

        // ---- Bottom footer hint strip ----
        let footer_y = height.saturating_sub(footer_h + bottom_inset);
        hud::fill_rect_argb(&mut panel, chrome_x, footer_y, chrome_w, s, DIVIDER);
        hud::fill_rect_argb(
            &mut panel,
            chrome_x,
            footer_y + s,
            chrome_w,
            footer_h.saturating_sub(s),
            HEADER_BG,
        );
        let footer = match self.tab {
            InspectorTab::Graph => {
                if self.param_edit.is_some() {
                    "type value · enter apply · esc cancel"
                } else if self.graph.selected().is_some() {
                    "click bg scene params · dbl-click node pv · wheel zoom"
                } else {
                    "click node inspect · dbl-click pv · drag pan · wheel zoom"
                }
            }
            InspectorTab::Debug => "click node/hotspot · drag header dock/float · f12",
            InspectorTab::Session => {
                if self.cmd_popup_visible() {
                    "enter run · tab/right fill · up/dn pick · esc hide"
                } else if self.cmd_focused {
                    "type cmd or { json · tab catalog · click ai row · esc"
                } else {
                    "click input or ai row · drag header dock/float · f12"
                }
            }
        };
        let footer_cols = if !is_max && visual_dock == InspectorDock::Float {
            (chrome_w.saturating_sub(pad_x + 14 * s) / char_w).max(8) as usize
        } else {
            max_cols
        };
        hud::draw_text_argb(
            &mut panel,
            footer,
            pad_x,
            footer_y + 4 * s,
            s,
            footer_cols,
            MUTED,
        );

        // Subtle diagonal bottom-right resize grip on Float panels.
        if !is_max && visual_dock == InspectorDock::Float {
            let grip_col = if self.panel_resize.is_some() {
                GOLD
            } else {
                BORDER_GOLD
            };
            for i in 0..4u32 {
                hud::fill_rect_argb(
                    &mut panel,
                    width.saturating_sub((4 + i * 2) * s),
                    height.saturating_sub((4 + (3 - i) * 2) * s),
                    s,
                    s,
                    grip_col,
                );
            }
            for i in 0..2u32 {
                hud::fill_rect_argb(
                    &mut panel,
                    width.saturating_sub((4 + i * 2) * s),
                    height.saturating_sub((4 + (1 - i) * 2) * s),
                    s,
                    s,
                    grip_col,
                );
            }
        }

        self.layout.hits.push((drawer_rect, HitTarget::DrawerBody));
        *out_panel = panel;
    }

    #[allow(clippy::too_many_arguments)]
    fn render_debug_tab(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        body_y: u32,
        body_h: u32,
        width: u32,
        s: u32,
    ) {
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad_x = 10 * s;
        let full_w = width.saturating_sub(pad_x * 2);
        let wide = width >= 560 * s;
        let col_gap = 12 * s;
        let left_x = pad_x;
        let left_w = if wide {
            full_w.saturating_sub(col_gap) * 52 / 100
        } else {
            full_w
        };
        let right_x = if wide {
            left_x + left_w + col_gap
        } else {
            pad_x
        };
        let right_w = if wide {
            full_w.saturating_sub(left_w + col_gap)
        } else {
            full_w
        };
        let left_cols = (left_w / char_w).max(12) as usize;
        let body_bottom = body_y.saturating_add(body_h);
        let mut y = body_y + 5 * s;

        // 1. Telemetry summary card (Upgraded F10 frame + GPU/CPU/Wait + Memory).
        let card1_h = 46 * s;
        hud::fill_rect_argb(panel, left_x, y, left_w, card1_h, CARD_BG);
        hud::stroke_rect_argb(panel, left_x, y, left_w, card1_h, s, BORDER_SUBTLE);

        let st = &info.stats;
        let fps_str = if st.fps >= 1.0 {
            format!("{:.0} fps ({:.1}ms)", st.fps, st.interval_ms)
        } else if let Some(ms) = info.frame_ms {
            format!("frame {:.1}ms", ms)
        } else {
            "resting 0 hz".to_owned()
        };
        let gpu_str = st
            .gpu_ms
            .map(|g| format!("gpu {:.2}ms", g))
            .unwrap_or_else(|| format!("{} clocked", info.backend));
        hud::draw_text_argb(
            panel,
            &format!("{fps_str} · {gpu_str}"),
            left_x + 6 * s,
            y + 5 * s,
            s,
            left_cols.saturating_sub(2),
            GOLD,
        );

        let timing_row = format!(
            "cpu {:.2}ms · wait {:.2}ms · pres {:.1}ms",
            st.cpu_ms, st.wait_ms, st.present_ms
        );
        hud::draw_text_argb(
            panel,
            &timing_row,
            left_x + 6 * s,
            y + 18 * s,
            s,
            left_cols.saturating_sub(2),
            TEXT,
        );

        let mem = session.memory_map();
        let nodes_n = session.graph().map(|g| g.nodes.len()).unwrap_or(0);
        let stage_tag = if info.stage_worlds > 1 {
            let br = if info.stage_branch.is_empty() {
                "main"
            } else {
                info.stage_branch.as_str()
            };
            format!(" · {br}({}w)", info.stage_worlds)
        } else {
            String::new()
        };
        let mem_row = format!(
            "host {} · gpu {} · {}f · {}n{stage_tag}",
            fmt_bytes(mem.census.host),
            fmt_bytes(mem.census.device),
            mem.census.fields,
            nodes_n
        );
        hud::draw_text_argb(
            panel,
            &mem_row,
            left_x + 6 * s,
            y + 31 * s,
            s,
            left_cols.saturating_sub(2),
            MUTED,
        );
        y += card1_h + 6 * s;

        // 2. GPU Node Hotspots (visual Solar-Gold heat bars!).
        hud::draw_text_argb(panel, "gpu hotspots", left_x, y, s, left_cols, GOLD);
        if st.between_ms >= 0.01 {
            let bw = format!("gap {:.2}ms", st.between_ms);
            let bx = left_x + left_w.saturating_sub(bw.len() as u32 * char_w);
            hud::draw_text_argb(panel, &bw, bx, y, s, bw.len(), MUTED);
        }
        y += 11 * s;

        let max_hot = 6usize;
        if st.busiest_nodes.is_empty() {
            hud::draw_text_argb(
                panel,
                "collecting gpu timestamps...",
                left_x + 4 * s,
                y,
                s,
                left_cols.saturating_sub(1),
                MUTED,
            );
            y += 13 * s;
        } else {
            let total_gpu = st.gpu_ms.filter(|g| *g > 0.001).unwrap_or_else(|| {
                st.busiest_nodes
                    .iter()
                    .map(|(_, ms)| *ms)
                    .sum::<f64>()
                    .max(0.001)
            });
            let peak = st
                .busiest_nodes
                .first()
                .map(|(_, ms)| *ms)
                .unwrap_or(1.0)
                .max(0.001);
            let row_h = 12 * s;
            for (name, ms) in st.busiest_nodes.iter().take(max_hot) {
                if y + row_h > body_bottom {
                    break;
                }
                let rect = Rect {
                    x: ox + left_x,
                    y: oy + y,
                    w: left_w,
                    h: row_h.saturating_sub(s),
                };
                let is_pv = info.preview_node.as_deref() == Some(name.as_str());
                let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                let bg = if is_pv {
                    ROW_SEL_BG
                } else if hovered {
                    ROW_HOVER_BG
                } else {
                    CARD_BG
                };
                hud::fill_rect_argb(panel, left_x, y, left_w, row_h.saturating_sub(s), bg);
                let frac = (*ms / peak).clamp(0.0, 1.0) as f32;
                let bar_w = ((left_w as f32) * frac) as u32;
                if bar_w > 0 {
                    hud::fill_rect_argb(
                        panel,
                        left_x,
                        y,
                        bar_w,
                        row_h.saturating_sub(s),
                        if is_pv { 0x52FF_B000 } else { 0x38FF_B000 },
                    );
                }
                if is_pv {
                    hud::fill_rect_argb(panel, left_x, y, 2 * s, row_h.saturating_sub(s), GOLD);
                }
                let pct = (*ms / total_gpu * 100.0).clamp(0.0, 100.0);
                let right = format!("{ms:.2}ms {pct:.0}%");
                let rx = left_x + left_w.saturating_sub(right.len() as u32 * char_w + 4 * s);
                hud::draw_text_argb(panel, &right, rx, y + 2 * s, s, right.len(), IVORY);
                let ncols = (rx.saturating_sub(left_x + 8 * s) / char_w).max(4) as usize;
                hud::draw_text_argb(
                    panel,
                    name,
                    left_x + 5 * s,
                    y + 2 * s,
                    s,
                    ncols,
                    if is_pv {
                        GOLD
                    } else if hovered {
                        IVORY
                    } else {
                        TEXT
                    },
                );
                let click_target = if is_pv { None } else { Some(name.clone()) };
                self.layout
                    .hits
                    .push((rect, HitTarget::SelectPreviewNode(click_target)));
                y += row_h;
            }
            if let Some((w_node, w_ms)) = st.wait_nodes.first()
                && *w_ms >= 0.05
                && y + 11 * s <= body_bottom
            {
                let wtxt = format!("wait bottleneck: {w_node} {w_ms:.2}ms");
                hud::draw_text_argb(panel, &wtxt, left_x + 2 * s, y + s, s, left_cols, CRIMSON);
                y += 11 * s;
            }
        }
        let mut py = if wide { body_y + 5 * s } else { y + 6 * s };

        // 3. Direct Graph Node Preview Picker (side column when wide, stacked when narrow).
        if py + 20 * s > body_bottom {
            return;
        }
        let mut all_nodes: Vec<(Option<String>, String, entelechy_session::play::PreviewKind)> =
            vec![(
                None,
                "output (final)".to_owned(),
                entelechy_session::play::PreviewKind::Image,
            )];
        let mut img_nodes = 0usize;
        let mut total_nodes = 0usize;
        if let Some(graph) = session.graph() {
            total_nodes = graph.nodes.len();
            for node in &graph.nodes {
                let (_, kind) = entelechy_session::play::preview_port_and_kind(session, &node.id);
                if kind == entelechy_session::play::PreviewKind::Image {
                    img_nodes += 1;
                }
                let id = node.id.to_string();
                all_nodes.push((Some(id.clone()), id, kind));
            }
        }
        let items: Vec<(Option<String>, String, entelechy_session::play::PreviewKind)> =
            if self.debug_preview_images_only {
                all_nodes
                    .into_iter()
                    .filter(|(target, _, kind)| {
                        target.is_none()
                            || *kind == entelechy_session::play::PreviewKind::Image
                            || info.preview_node.as_deref() == target.as_deref()
                    })
                    .collect()
            } else {
                all_nodes
            };

        let filter_lbl = if self.debug_preview_images_only {
            format!("img:{img_nodes}")
        } else {
            format!("all:{total_nodes}")
        };
        let filter_w = (filter_lbl.len() as u32 * cell_w + 8) * s;
        let filter_x = right_x + right_w.saturating_sub(filter_w);
        self.draw_button(
            panel,
            ox,
            oy,
            filter_x,
            py.saturating_sub(s),
            filter_w,
            11 * s,
            &filter_lbl,
            s,
            self.debug_preview_images_only,
            HitTarget::TogglePreviewFilter,
        );
        let cur_pv = info.preview_node.as_deref().unwrap_or("output");
        let hdr_cols = (filter_x.saturating_sub(right_x + 4 * s) / char_w).max(6) as usize;
        hud::draw_text_argb(
            panel,
            &format!("preview · {cur_pv}"),
            right_x,
            py + s,
            s,
            hdr_cols,
            GOLD,
        );
        py += 13 * s;

        let row_h = 13 * s;
        let list_y = py;
        let list_h = body_bottom.saturating_sub(list_y + 2 * s);
        let visible = (list_h / row_h).max(1) as usize;
        self.layout.visible_debug_nodes = visible;
        self.layout.debug_preview_count = items.len();
        let has_sb = items.len() > visible;
        let row_w = if has_sb {
            right_w.saturating_sub(7 * s)
        } else {
            right_w
        };
        let start = self
            .debug_preview_scroll
            .min(items.len().saturating_sub(visible));
        if has_sb {
            self.draw_scrollbar(
                panel,
                ox,
                oy,
                right_x + right_w.saturating_sub(4 * s),
                list_y,
                list_h,
                items.len(),
                visible,
                start,
                false,
                ScrollKind::DebugNodes,
                s,
            );
        }
        let end = (start + visible).min(items.len());
        for (target_opt, label, kind) in &items[start..end] {
            let rect = Rect {
                x: ox + right_x,
                y: oy + py,
                w: row_w,
                h: row_h.saturating_sub(s),
            };
            let active = info.preview_node.as_deref() == target_opt.as_deref();
            let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
            let bg = if active {
                ROW_SEL_BG
            } else if hovered {
                ROW_HOVER_BG
            } else {
                CARD_BG
            };
            hud::fill_rect_argb(panel, right_x, py, row_w, row_h.saturating_sub(s), bg);
            if active {
                hud::fill_rect_argb(panel, right_x, py, 2 * s, row_h.saturating_sub(s), GOLD);
            }
            let tag = if target_opt.is_none() {
                "out"
            } else {
                kind.tag()
            };
            let tag_w = if tag.is_empty() {
                0
            } else {
                (tag.len() as u32) * char_w + 4 * s
            };
            let tag_ink = match kind {
                entelechy_session::play::PreviewKind::Image => EMERALD,
                entelechy_session::play::PreviewKind::Grid => CYAN,
                _ => MUTED,
            };
            if !tag.is_empty() {
                let tx = right_x + row_w.saturating_sub(tag_w);
                hud::draw_text_argb(panel, tag, tx, py + 3 * s, s, tag.len(), tag_ink);
            }
            let ink = if active {
                GOLD
            } else if hovered || *kind == entelechy_session::play::PreviewKind::Image {
                IVORY
            } else {
                TEXT
            };
            let lbl_cols = (row_w.saturating_sub(10 * s + tag_w) / char_w).max(4) as usize;
            hud::draw_text_argb(panel, label, right_x + 6 * s, py + 3 * s, s, lbl_cols, ink);
            self.layout
                .hits
                .push((rect, HitTarget::SelectPreviewNode(target_opt.clone())));
            py += row_h;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_graph_tab(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        body_y: u32,
        body_h: u32,
        width: u32,
        s: u32,
    ) {
        let (cell_w, _) = hud::glyph_cell();
        let pad_x = 8 * s;
        let full_w = width.saturating_sub(pad_x * 2);
        let wide = width >= 560 * s;

        let (gx, gy, gw, gh, px, py, pw, ph) = if wide {
            let split_gap = 10 * s;
            let usable_w = full_w.saturating_sub(split_gap);
            self.layout.graph_split_span = usable_w;
            let gw = ((usable_w as f32 * self.graph_split_ratio).round() as u32)
                .clamp(160 * s, usable_w.saturating_sub(150 * s).max(160 * s));
            let pw = usable_w.saturating_sub(gw);
            let gx = pad_x;
            let px = gx + gw + split_gap;
            let div_x = gx + gw + 4 * s;
            let split_rect = Rect {
                x: ox + gx + gw + s,
                y: oy + body_y + 4 * s,
                w: split_gap.saturating_sub(2 * s).max(6 * s),
                h: body_h.saturating_sub(8 * s),
            };
            let split_hot = self.splitter_drag.is_some()
                || self
                    .hover_pos
                    .is_some_and(|(hx, hy)| split_rect.contains(hx, hy));
            hud::fill_rect_argb(
                panel,
                div_x,
                body_y + 4 * s,
                s,
                body_h.saturating_sub(8 * s),
                if split_hot { GOLD } else { DIVIDER },
            );
            let grip_h = (22 * s).min(body_h / 3);
            let grip_y = body_y + body_h.saturating_sub(grip_h) / 2;
            hud::fill_rect_argb(
                panel,
                div_x.saturating_sub(s),
                grip_y,
                3 * s,
                grip_h,
                if split_hot { GOLD } else { BORDER_GOLD },
            );
            self.layout
                .hits
                .push((split_rect, HitTarget::GraphSplitter { wide: true }));
            (
                gx,
                body_y + 4 * s,
                gw,
                body_h.saturating_sub(8 * s),
                px,
                body_y + 4 * s,
                pw,
                body_h.saturating_sub(8 * s),
            )
        } else {
            let split_gap = 9 * s;
            let total_h = body_h.saturating_sub(8 * s + split_gap);
            self.layout.graph_split_span = total_h;
            let min_g = 96 * s;
            let min_p = 76 * s;
            let gh = ((total_h as f32 * self.graph_split_ratio).round() as u32)
                .clamp(min_g, total_h.saturating_sub(min_p).max(min_g));
            let gy = body_y + 4 * s;
            let div_y = gy + gh + 4 * s;
            let split_rect = Rect {
                x: ox + pad_x,
                y: oy + gy + gh + s,
                w: full_w,
                h: split_gap.saturating_sub(2 * s).max(6 * s),
            };
            let split_hot = self.splitter_drag.is_some()
                || self
                    .hover_pos
                    .is_some_and(|(hx, hy)| split_rect.contains(hx, hy));
            hud::fill_rect_argb(
                panel,
                pad_x,
                div_y,
                full_w,
                s,
                if split_hot { GOLD } else { DIVIDER },
            );
            let grip_w = (26 * s).min(full_w / 3);
            let grip_x = pad_x + full_w.saturating_sub(grip_w) / 2;
            hud::fill_rect_argb(
                panel,
                grip_x,
                div_y.saturating_sub(s),
                grip_w,
                3 * s,
                if split_hot { GOLD } else { BORDER_GOLD },
            );
            self.layout
                .hits
                .push((split_rect, HitTarget::GraphSplitter { wide: false }));
            let py = gy + gh + split_gap;
            let ph = body_y.saturating_add(body_h).saturating_sub(py + 2 * s);
            (pad_x, gy, full_w, gh, pad_x, py, full_w, ph)
        };

        // ---- 1. Graph Canvas Toolbar: [nebula | ring | flow] ... [grp] [fit] ----
        let bar_h = 13 * s;
        let mut bx = gx;
        for mode in GraphLayoutMode::ALL {
            let lbl = mode.label();
            let bw = (lbl.len() as u32 * cell_w + 8) * s;
            self.draw_button(
                panel,
                ox,
                oy,
                bx,
                gy,
                bw,
                bar_h,
                lbl,
                s,
                self.graph.mode() == mode,
                HitTarget::GraphLayout(mode),
            );
            bx += bw + 3 * s;
        }
        let fit_w = (3 * cell_w + 8) * s;
        let fit_x = gx + gw.saturating_sub(fit_w);
        self.draw_button(
            panel,
            ox,
            oy,
            fit_x,
            gy,
            fit_w,
            bar_h,
            "fit",
            s,
            false,
            HitTarget::GraphFit,
        );
        self.graph.sync_layout(session);
        if self.graph.foldable_count() > 0 {
            let grp_w = (3 * cell_w + 8) * s;
            let grp_x = fit_x.saturating_sub(grp_w + 3 * s);
            self.draw_button(
                panel,
                ox,
                oy,
                grp_x,
                gy,
                grp_w,
                bar_h,
                "grp",
                s,
                self.graph.has_collapsed_groups(),
                HitTarget::GraphToggleGroups,
            );
        }

        // ---- 2. Interactive 3-Mode Graph Canvas ----
        let cv_y = gy + bar_h + 3 * s;
        let cv_h = gh.saturating_sub(bar_h + 3 * s);
        if cv_h >= 24 * s && gw >= 24 * s {
            self.graph.render_into(
                panel,
                session,
                gx,
                cv_y,
                gw,
                cv_h,
                s,
                info.preview_node.as_deref(),
                &info.stats.busiest_nodes,
                info.anim_time,
            );
            hud::stroke_rect_argb(panel, gx, cv_y, gw, cv_h, s, BORDER_SUBTLE);
            self.layout.hits.push((
                Rect {
                    x: ox + gx,
                    y: oy + cv_y,
                    w: gw,
                    h: cv_h,
                },
                HitTarget::GraphCanvas,
            ));
        }

        // ---- 3. Houdini Contextual Parameter Pane (selected node OR scene global) ----
        self.render_houdini_param_pane(panel, session, info, ox, oy, px, py, pw, ph, s);
    }

    #[allow(clippy::too_many_arguments)]
    fn render_houdini_param_pane(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        pane_x: u32,
        pane_y: u32,
        pane_w: u32,
        pane_h: u32,
        s: u32,
    ) {
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let max_cols = (pane_w / char_w).max(10) as usize;
        let pane_bottom = pane_y.saturating_add(pane_h);

        let Some(graph) = session.graph() else {
            self.layout.param_total_count = 0;
            hud::draw_text_argb(
                panel,
                "no scene loaded",
                pane_x,
                pane_y + 6 * s,
                s,
                max_cols,
                MUTED,
            );
            return;
        };

        let selected_detail = self.graph.selected().and_then(|id| {
            self.graph
                .inspect_node(session, id, &info.stats.busiest_nodes)
        });

        let mut list_y = pane_y;
        let overrides = session.params();

        // Contextual Header Strip (Node Identity + [pv]/[expand]/[all] OR Scene Params + [reset all])
        let scoped_params: Vec<&entelechy_graph::GraphParam> = if let Some(ref detail) =
            selected_detail
        {
            let hdr_h = 13 * s;
            let mut right_edge = pane_x + pane_w;

            let all_w = (3 * cell_w + 8) * s;
            let all_x = right_edge.saturating_sub(all_w);
            self.draw_button(
                panel,
                ox,
                oy,
                all_x,
                list_y,
                all_w,
                hdr_h,
                "all",
                s,
                false,
                HitTarget::GraphSelectNode(None),
            );
            right_edge = all_x.saturating_sub(3 * s);

            match detail.kind {
                GraphNodeKind::Node => {
                    let is_pv = info.preview_node.as_deref() == Some(detail.id.as_str());
                    let pv_lbl = if is_pv { "pv*" } else { "pv" };
                    let pv_w = (pv_lbl.len() as u32 * cell_w + 8) * s;
                    let pv_x = right_edge.saturating_sub(pv_w);
                    let target = if is_pv { None } else { Some(detail.id.clone()) };
                    self.draw_button(
                        panel,
                        ox,
                        oy,
                        pv_x,
                        list_y,
                        pv_w,
                        hdr_h,
                        pv_lbl,
                        s,
                        is_pv,
                        HitTarget::SelectPreviewNode(target),
                    );
                    right_edge = pv_x.saturating_sub(4 * s);
                }
                GraphNodeKind::Subgraph => {
                    if let Some(pfx) = detail.id.strip_prefix("grp:") {
                        let exp_w = (6 * cell_w + 8) * s;
                        let exp_x = right_edge.saturating_sub(exp_w);
                        self.draw_button(
                            panel,
                            ox,
                            oy,
                            exp_x,
                            list_y,
                            exp_w,
                            hdr_h,
                            "expand",
                            s,
                            true,
                            HitTarget::GraphExpandGroup(pfx.to_owned()),
                        );
                        right_edge = exp_x.saturating_sub(4 * s);
                    }
                }
                GraphNodeKind::Output => {
                    let is_final = info.preview_node.is_none();
                    let pv_w = (3 * cell_w + 8) * s;
                    let pv_x = right_edge.saturating_sub(pv_w);
                    self.draw_button(
                        panel,
                        ox,
                        oy,
                        pv_x,
                        list_y,
                        pv_w,
                        hdr_h,
                        "out",
                        s,
                        is_final,
                        HitTarget::SelectPreviewNode(None),
                    );
                    right_edge = pv_x.saturating_sub(4 * s);
                }
                GraphNodeKind::Input => {}
            }

            let title = match detail.kind {
                GraphNodeKind::Node => {
                    let k_tag = match (&detail.kernel, detail.generation) {
                        (Some(k), Some(g)) => format!(" · {k} g{g}"),
                        (Some(k), None) => format!(" · {k}"),
                        _ => String::new(),
                    };
                    let ms_tag = detail
                        .gpu_ms
                        .map(|ms| format!(" · {ms:.2}ms"))
                        .unwrap_or_default();
                    format!("{}{k_tag}{ms_tag}", detail.id)
                }
                GraphNodeKind::Subgraph => {
                    format!(
                        "{} ({} nodes)",
                        detail.id.trim_start_matches("grp:"),
                        detail.child_nodes.len()
                    )
                }
                GraphNodeKind::Input => format!("input · {}", detail.id.trim_start_matches("in:")),
                GraphNodeKind::Output => {
                    format!("output · {}", detail.id.trim_start_matches("out:"))
                }
            };
            let title_cols = (right_edge.saturating_sub(pane_x + 2 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(panel, &title, pane_x, list_y + 3 * s, s, title_cols, GOLD);
            list_y += hdr_h + 4 * s;

            graph
                .params
                .iter()
                .filter(|p| detail.graph_params.iter().any(|gp| gp == &p.name))
                .collect()
        } else {
            let overridden_count = graph
                .params
                .iter()
                .filter(|p| overrides.contains_key(&p.name))
                .count();
            let hdr_h = 12 * s;
            let mut right_edge = pane_x + pane_w;
            if overridden_count > 0 {
                let rst_w = (9 * cell_w + 8) * s;
                let rst_x = right_edge.saturating_sub(rst_w);
                self.draw_button(
                    panel,
                    ox,
                    oy,
                    rst_x,
                    list_y,
                    rst_w,
                    hdr_h,
                    "reset all",
                    s,
                    false,
                    HitTarget::ParamResetAll,
                );
                right_edge = rst_x.saturating_sub(4 * s);
            }
            let lbl = if overridden_count > 0 {
                format!(
                    "scene params ({}) · {overridden_count} mod",
                    graph.params.len()
                )
            } else {
                format!("scene params ({})", graph.params.len())
            };
            let hdr_cols = (right_edge.saturating_sub(pane_x) / char_w).max(6) as usize;
            hud::draw_text_argb(panel, &lbl, pane_x, list_y + 2 * s, s, hdr_cols, GOLD);
            list_y += hdr_h + 4 * s;

            graph.params.iter().collect()
        };

        let total = scoped_params.len();
        self.layout.param_total_count = total;

        // Reserve space at the bottom for compact node wiring / literal params when inspecting a node.
        let mut info_lines: Vec<(String, u32)> = Vec::new();
        if let Some(ref detail) = selected_detail {
            if !detail.literal_params.is_empty() {
                let joined: Vec<String> = detail
                    .literal_params
                    .iter()
                    .take(4)
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect();
                info_lines.push((format!("law: {}", joined.join("  ")), TEXT));
            }
            if !detail.inputs.is_empty() {
                let joined: Vec<String> = detail
                    .inputs
                    .iter()
                    .take(4)
                    .map(|(port, src, is_st)| {
                        let arrow = if *is_st { "<~" } else { "<-" };
                        format!("{port} {arrow} {src}")
                    })
                    .collect();
                info_lines.push((
                    format!("in: {}", joined.join(", ")),
                    if detail.is_state_holder { GOLD } else { CYAN },
                ));
            }
            if !detail.outputs.is_empty() {
                info_lines.push((format!("out: {}", detail.outputs.join(", ")), EMERALD));
            }
            if !detail.child_nodes.is_empty() {
                let preview: Vec<&str> = detail
                    .child_nodes
                    .iter()
                    .take(5)
                    .map(String::as_str)
                    .collect();
                let more = if detail.child_nodes.len() > 5 {
                    format!(" +{}", detail.child_nodes.len() - 5)
                } else {
                    String::new()
                };
                info_lines.push((format!("nodes: {}{more}", preview.join(", ")), MUTED));
            }
        }
        let info_h = if info_lines.is_empty() {
            0
        } else {
            (info_lines.len().min(3) as u32 * 10 + 4) * s
        };

        if total == 0 {
            self.layout.visible_param_rows = 1;
            let mut y = list_y;
            if selected_detail.is_none() {
                hud::draw_text_argb(
                    panel,
                    "no scene params · click a node to inspect",
                    pane_x,
                    y + 2 * s,
                    s,
                    max_cols,
                    MUTED,
                );
            } else if info_lines.is_empty() {
                hud::draw_text_argb(
                    panel,
                    "no bound params on this node",
                    pane_x,
                    y + 2 * s,
                    s,
                    max_cols,
                    MUTED,
                );
            } else {
                for (line, col) in &info_lines {
                    if y + 10 * s > pane_bottom {
                        break;
                    }
                    hud::draw_text_argb(panel, line, pane_x, y + s, s, max_cols, *col);
                    y += 10 * s;
                }
            }
            return;
        }

        let list_h = pane_bottom.saturating_sub(list_y + info_h + 2 * s);
        let row_h = 30 * s;
        let visible = (list_h / row_h).max(1) as usize;
        self.layout.visible_param_rows = visible;
        let start = self.param_scroll.min(total.saturating_sub(visible));
        let end = (start + visible).min(total);
        let has_sb = total > visible;
        let card_w = if has_sb {
            pane_w.saturating_sub(7 * s)
        } else {
            pane_w
        };
        if has_sb {
            self.draw_scrollbar(
                panel,
                ox,
                oy,
                pane_x + pane_w.saturating_sub(4 * s),
                list_y,
                list_h,
                total,
                visible,
                start,
                false,
                ScrollKind::Params,
                s,
            );
        }

        let now = Instant::now();
        let mut y = list_y;
        for param in &scoped_params[start..end] {
            let val = overrides.get(&param.name).unwrap_or(&param.default);
            let is_overridden = overrides.contains_key(&param.name);
            let is_ai_flash = self
                .param_ai_touch
                .get(&param.name)
                .is_some_and(|at| now.duration_since(*at) < AI_TOUCH_FLASH);

            let card_h = row_h.saturating_sub(4 * s);
            hud::fill_rect_argb(panel, pane_x, y, card_w, card_h, CARD_BG);
            if is_ai_flash {
                hud::fill_rect_argb(panel, pane_x, y, 2 * s, card_h, EMERALD);
            } else if is_overridden {
                hud::fill_rect_argb(panel, pane_x, y, 2 * s, card_h, GOLD);
            }

            let name_x = pane_x + 6 * s;
            let line1_y = y + 3 * s;
            let mut right_edge = pane_x + card_w - 4 * s;
            if is_overridden {
                let rw = 16 * s;
                let rx = right_edge.saturating_sub(rw);
                self.draw_button(
                    panel,
                    ox,
                    oy,
                    rx,
                    y + 2 * s,
                    rw,
                    10 * s,
                    "r",
                    s,
                    false,
                    HitTarget::ParamReset(param.name.clone()),
                );
                right_edge = rx.saturating_sub(4 * s);
            }

            if let Some(swatch_rgb) = vec_color_swatch(val) {
                let sw = 10 * s;
                let sx = right_edge.saturating_sub(sw);
                hud::fill_rect_argb(panel, sx, line1_y, sw, 7 * s, 0xFF00_0000 | swatch_rgb);
                hud::stroke_rect_argb(panel, sx, line1_y, sw, 7 * s, s, BORDER_SUBTLE);
                right_edge = sx.saturating_sub(4 * s);
            }

            let ty_str = param.ty.to_string();
            let ty_w = (ty_str.len() as u32 * cell_w * s).min(64 * s);
            let ty_x = right_edge.saturating_sub(ty_w);
            hud::draw_text_argb(panel, &ty_str, ty_x, line1_y, s, ty_str.len(), MUTED);

            let name_cols = (ty_x.saturating_sub(name_x + 4 * s) / char_w).max(4) as usize;
            let name_ink = if is_ai_flash {
                EMERALD
            } else if is_overridden {
                GOLD
            } else {
                IVORY
            };
            hud::draw_text_argb(panel, &param.name, name_x, line1_y, s, name_cols, name_ink);

            let ctrl_y = y + 13 * s;
            let ctrl_h = 11 * s;
            let ctrl_w = card_w.saturating_sub(10 * s);

            if let Some(edit) = &self.param_edit
                && edit.name == param.name
            {
                let edit_rect = Rect {
                    x: ox + name_x,
                    y: oy + ctrl_y,
                    w: ctrl_w,
                    h: ctrl_h,
                };
                hud::fill_rect_argb(panel, name_x, ctrl_y, ctrl_w, ctrl_h, INPUT_BG);
                hud::stroke_rect_argb(panel, name_x, ctrl_y, ctrl_w, ctrl_h, s, GOLD);
                let label_prefix = edit
                    .component
                    .map(|c| format!("{}: ", component_label(c)))
                    .unwrap_or_default();
                let shown = format!("{label_prefix}{}", edit.input);
                let cols = (ctrl_w.saturating_sub(6 * s) / char_w).max(4) as usize;
                hud::draw_text_argb(
                    panel,
                    &shown,
                    name_x + 3 * s,
                    ctrl_y + 2 * s,
                    s,
                    cols,
                    IVORY,
                );
                let caret_col = (label_prefix.len() + edit.cursor).min(cols);
                let caret_x = name_x + 3 * s + caret_col as u32 * char_w;
                if caret_x + 2 * s < name_x + ctrl_w {
                    hud::fill_rect_argb(panel, caret_x, ctrl_y + s, 2 * s, 9 * s, GOLD);
                }
                self.layout.hits.push((edit_rect, HitTarget::ParamEditBox));
            } else {
                match val {
                    Value::Bool(b) => {
                        let pill_w = 42 * s;
                        let rect = Rect {
                            x: ox + name_x,
                            y: oy + ctrl_y,
                            w: pill_w,
                            h: ctrl_h,
                        };
                        let bg = if *b { EMERALD_BG } else { BTN_BG };
                        let border = if *b { EMERALD } else { BORDER_SUBTLE };
                        let ink = if *b { EMERALD } else { MUTED };
                        hud::fill_rect_argb(panel, name_x, ctrl_y, pill_w, ctrl_h, bg);
                        hud::stroke_rect_argb(panel, name_x, ctrl_y, pill_w, ctrl_h, s, border);
                        let lbl = if *b { "true" } else { "false" };
                        hud::draw_text_argb(panel, lbl, name_x + 6 * s, ctrl_y + 2 * s, s, 5, ink);
                        self.layout
                            .hits
                            .push((rect, HitTarget::ParamToggleBool(param.name.clone())));
                    }
                    Value::Float(f) => {
                        self.render_scalar_scrub(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            &param.name,
                            format_float(*f),
                            scalar_fill_ratio(*f as f64, &param.default),
                            is_ai_flash,
                            s,
                        );
                    }
                    Value::Double(d) => {
                        self.render_scalar_scrub(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            &param.name,
                            format_float(*d as f32),
                            scalar_fill_ratio(*d, &param.default),
                            is_ai_flash,
                            s,
                        );
                    }
                    Value::Int(i) => {
                        self.render_scalar_scrub(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            &param.name,
                            format!("{i}"),
                            scalar_fill_ratio(*i as f64, &param.default),
                            is_ai_flash,
                            s,
                        );
                    }
                    Value::Vec2(v) => {
                        self.render_vec_chips(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            &param.name,
                            &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                            is_ai_flash,
                            s,
                        );
                    }
                    Value::Vec3(v) => {
                        self.render_vec_chips(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            &param.name,
                            &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                            is_ai_flash,
                            s,
                        );
                    }
                    Value::Vec4(v) => {
                        self.render_vec_chips(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            &param.name,
                            &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                            is_ai_flash,
                            s,
                        );
                    }
                    Value::IVec2(v) => {
                        self.render_vec_chips(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            &param.name,
                            &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                            is_ai_flash,
                            s,
                        );
                    }
                    Value::IVec3(v) => {
                        self.render_vec_chips(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            &param.name,
                            &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                            is_ai_flash,
                            s,
                        );
                    }
                    Value::IVec4(v) => {
                        self.render_vec_chips(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            &param.name,
                            &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                            is_ai_flash,
                            s,
                        );
                    }
                    other => {
                        let shown = format!("{other}");
                        let cols = (ctrl_w / char_w).max(6) as usize;
                        hud::draw_text_argb(panel, &shown, name_x, ctrl_y + 2 * s, s, cols, TEXT);
                    }
                }
            }
            y += row_h;
        }

        // Compact node law / wiring summary lines below the bound param sliders.
        if !info_lines.is_empty() {
            let mut iy = pane_bottom.saturating_sub(info_h);
            for (line, col) in info_lines.iter().take(3) {
                if iy + 9 * s > pane_bottom {
                    break;
                }
                hud::draw_text_argb(panel, line, pane_x, iy + s, s, max_cols, *col);
                iy += 10 * s;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_scalar_scrub(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        name: &str,
        value_text: String,
        ratio: f32,
        ai_flash: bool,
        s: u32,
    ) {
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let active = self
            .scrub
            .as_ref()
            .is_some_and(|d| d.name == name && d.component.is_none());
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));

        hud::fill_rect_argb(panel, x, y, w, h, TRACK_BG);
        let fill_w = ((w.saturating_sub(2 * s) as f32) * ratio.clamp(0.0, 1.0)) as u32;
        if fill_w > 0 {
            let fill_col = if ai_flash {
                (TRACK_FILL_AI & 0x00FF_FFFF) | 0x5800_0000
            } else {
                (TRACK_FILL & 0x00FF_FFFF) | 0x4400_0000
            };
            hud::fill_rect_argb(
                panel,
                x + s,
                y + s,
                fill_w,
                h.saturating_sub(2 * s),
                fill_col,
            );
            let tip_x = (x + s + fill_w).saturating_sub(2 * s).max(x + s);
            hud::fill_rect_argb(
                panel,
                tip_x,
                y + s,
                2 * s,
                h.saturating_sub(2 * s),
                if ai_flash { TRACK_FILL_AI } else { GOLD },
            );
        }
        let border = if active {
            GOLD
        } else if hovered {
            BORDER_GOLD
        } else {
            BORDER_SUBTLE
        };
        hud::stroke_rect_argb(panel, x, y, w, h, s, border);
        let cols = (w.saturating_sub(8 * s) / char_w).max(4) as usize;
        hud::draw_text_argb(panel, &value_text, x + 4 * s, y + 2 * s, s, cols, IVORY);
        self.layout.hits.push((
            rect,
            HitTarget::ParamScrub {
                name: name.to_owned(),
                component: None,
            },
        ));
    }

    #[allow(clippy::too_many_arguments)]
    fn render_vec_chips(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        name: &str,
        values: &[String],
        ai_flash: bool,
        s: u32,
    ) {
        let count = values.len().max(1) as u32;
        let gap = 3 * s;
        let chip_w = w.saturating_sub(gap * (count - 1)) / count;
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        for (idx, val_str) in values.iter().enumerate() {
            let cx = x + idx as u32 * (chip_w + gap);
            let rect = Rect {
                x: ox + cx,
                y: oy + y,
                w: chip_w,
                h,
            };
            let active = self
                .scrub
                .as_ref()
                .is_some_and(|d| d.name == name && d.component == Some(idx));
            let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
            hud::fill_rect_argb(panel, cx, y, chip_w, h, TRACK_BG);
            let border = if active {
                GOLD
            } else if ai_flash {
                EMERALD
            } else if hovered {
                BORDER_GOLD
            } else {
                BORDER_SUBTLE
            };
            hud::stroke_rect_argb(panel, cx, y, chip_w, h, s, border);
            let label = format!("{}:{}", component_label(idx), val_str);
            let cols = (chip_w.saturating_sub(4 * s) / char_w).max(3) as usize;
            hud::draw_text_argb(panel, &label, cx + 2 * s, y + 2 * s, s, cols, IVORY);
            self.layout.hits.push((
                rect,
                HitTarget::ParamScrub {
                    name: name.to_owned(),
                    component: Some(idx),
                },
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_session_tab(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        body_y: u32,
        body_h: u32,
        width: u32,
        s: u32,
    ) {
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad_x = 10 * s;
        let inner_w = width.saturating_sub(pad_x * 2);

        let show_popup = self.cmd_popup_visible();
        if show_popup {
            self.cmd_suggestions =
                crate::cmd::CommandPalette::default().suggest(&self.cmd_input, session);
            if self.cmd_suggestions.is_empty() {
                self.cmd_selected = 0;
                self.cmd_suggest_scroll = 0;
            } else {
                self.cmd_selected = self.cmd_selected.min(self.cmd_suggestions.len() - 1);
            }
        } else {
            self.cmd_suggestions.clear();
            self.cmd_selected = 0;
            self.cmd_suggest_scroll = 0;
            self.layout.visible_cmd_suggestions = 0;
        }

        // ---- Top single-row Co-Creation Door toolbar: [● :7788] ... [copy mcp / serve :7788] [?] [clr] ----
        let bar_y = body_y + 4 * s;
        let bar_h = 12 * s;
        let clr_w = (3 * cell_w + 8) * s;
        let help_w = (cell_w + 8) * s;
        let clr_x = pad_x + inner_w.saturating_sub(clr_w);
        let help_x = clr_x.saturating_sub(help_w + 3 * s);
        self.draw_button(
            panel,
            ox,
            oy,
            help_x,
            bar_y,
            help_w,
            bar_h,
            "?",
            s,
            false,
            HitTarget::CmdHelp,
        );
        self.draw_button(
            panel,
            ox,
            oy,
            clr_x,
            bar_y,
            clr_w,
            bar_h,
            "clr",
            s,
            false,
            HitTarget::CmdClear,
        );

        let door_btn_right = help_x.saturating_sub(4 * s);
        let (door_label, door_target) = if info.protocol.serving {
            if info.protocol.attach_command().is_some() {
                ("copy mcp", HitTarget::CopyMcp)
            } else {
                ("listen", HitTarget::StartServe)
            }
        } else {
            ("serve :7788", HitTarget::StartServe)
        };
        let door_w = (door_label.len() as u32 * cell_w + 8) * s;
        let door_x = door_btn_right.saturating_sub(door_w);
        self.draw_button(
            panel,
            ox,
            oy,
            door_x,
            bar_y,
            door_w,
            bar_h,
            door_label,
            s,
            true,
            door_target,
        );

        let dot_col = if info.protocol.serving {
            EMERALD
        } else {
            MUTED
        };
        hud::fill_rect_argb(panel, pad_x, bar_y + 4 * s, 4 * s, 4 * s, dot_col);
        let status_txt = match &info.protocol.listen_addr {
            Some(addr) => {
                let port = addr.rsplit(':').next().unwrap_or(addr.as_str());
                if self.protocol_seq > 0 {
                    format!(":{port} · {}ai", self.protocol_seq)
                } else {
                    format!(":{port}")
                }
            }
            None if info.protocol.serving => "stdio".to_owned(),
            None => "offline".to_owned(),
        };
        let status_x = pad_x + 8 * s;
        let status_cols = (door_x.saturating_sub(status_x + 4 * s) / char_w).max(4) as usize;
        hud::draw_text_argb(
            panel,
            &status_txt,
            status_x,
            bar_y + 2 * s,
            s,
            status_cols,
            if info.protocol.serving { IVORY } else { MUTED },
        );

        // ---- Vertical budget: unified stream + optional detail OR typing popup + sticky input ----
        let input_h = 18 * s;
        let input_y = body_y + body_h.saturating_sub(input_h + 4 * s);
        let stream_y = bar_y + bar_h + 4 * s;
        let avail_h = input_y.saturating_sub(stream_y + 4 * s);
        let tray_hdr_h = 10 * s;
        let sug_row_h = 11 * s;

        let popup_active = show_popup && !self.cmd_suggestions.is_empty();
        let selected_ev = if popup_active {
            None
        } else {
            self.selected_event
                .and_then(|seq| self.protocol_events.iter().find(|e| e.seq == seq))
                .cloned()
        };
        let row_h = 12 * s;
        let side_by_side = width >= 560 * s && (popup_active || selected_ev.is_some());
        let col_gap = 8 * s;
        let (stream_x, stream_w, side_x, side_w) = if side_by_side {
            let sw = inner_w.saturating_sub(col_gap) * 52 / 100;
            let rw = inner_w.saturating_sub(sw + col_gap);
            (pad_x, sw, pad_x + sw + col_gap, rw)
        } else {
            (pad_x, inner_w, pad_x, inner_w)
        };

        let min_stream_h = 4 * row_h + 8 * s;
        let max_detail_h = if side_by_side {
            avail_h
        } else {
            avail_h.saturating_sub(min_stream_h + 4 * s)
        };
        let max_detail_lines =
            ((max_detail_h.saturating_sub(22 * s)) / (10 * s)).clamp(2, 8) as usize;
        let detail_cols = (side_w.saturating_sub(10 * s) / char_w).max(12) as usize;
        let detail_wrapped: Vec<String> = selected_ev
            .as_ref()
            .map(|ev| {
                let msg = if ev.summary.is_empty() {
                    if ev.ok { "ok" } else { "error" }
                } else {
                    ev.summary.as_str()
                };
                let mut all_lines = Vec::new();
                for logical in msg.lines() {
                    let cont = if logical.starts_with("> ") { "  " } else { "" };
                    all_lines.extend(wrap_text_cols(logical, detail_cols, cont));
                }
                if all_lines.is_empty() {
                    all_lines.push(if ev.ok { "ok" } else { "error" }.to_owned());
                }
                if all_lines.len() > max_detail_lines && max_detail_lines >= 2 {
                    let hidden = all_lines.len() - (max_detail_lines - 1);
                    all_lines.truncate(max_detail_lines - 1);
                    all_lines.push(format!("... +{hidden} more · [copy]"));
                } else {
                    all_lines.truncate(max_detail_lines);
                }
                all_lines
            })
            .unwrap_or_default();
        let detail_h = if selected_ev.is_some() {
            if side_by_side {
                avail_h
            } else {
                (22 + detail_wrapped.len().max(1) as u32 * 10) * s
            }
        } else {
            0
        };

        let (stream_h, tray_h) = if side_by_side {
            let th = if popup_active {
                avail_h.saturating_sub(tray_hdr_h)
            } else {
                0
            };
            (avail_h, th)
        } else if popup_active {
            let max_rows = self.cmd_suggestions.len().min(8) as u32;
            let desired_tray = max_rows * sug_row_h + 4 * s;
            let max_tray = avail_h.saturating_sub(tray_hdr_h + 36 * s);
            let th = desired_tray.min(max_tray).max(sug_row_h + 4 * s);
            let sh = avail_h.saturating_sub(tray_hdr_h + th + 4 * s);
            (sh, th)
        } else if detail_h > 0 {
            let sh = avail_h.saturating_sub(detail_h + 4 * s);
            (sh, 0)
        } else {
            (avail_h, 0)
        };

        // ---- 1. Unified Human × AI Co-Creation Stream ----
        let visible_rows = (stream_h.saturating_sub(4 * s) / row_h).max(1) as usize;
        self.layout.visible_cmd_lines = visible_rows;

        hud::fill_rect_argb(panel, stream_x, stream_y, stream_w, stream_h, CARD_BG);
        hud::stroke_rect_argb(
            panel,
            stream_x,
            stream_y,
            stream_w,
            stream_h,
            s,
            BORDER_SUBTLE,
        );

        enum VisualStreamRow {
            Console { kind: ConsoleLineKind, text: String },
            Protocol(usize),
        }

        let text_cols = (stream_w.saturating_sub(14 * s) / char_w).max(8) as usize;
        let mut visual_rows: Vec<VisualStreamRow> = Vec::with_capacity(self.stream.len());
        for (entry_idx, entry) in self.stream.iter().enumerate() {
            match entry {
                StreamEntry::Console(line) => {
                    for wrapped in wrap_text_cols(&line.text, text_cols, "  ") {
                        visual_rows.push(VisualStreamRow::Console {
                            kind: line.kind,
                            text: wrapped,
                        });
                    }
                }
                StreamEntry::Protocol(_) => {
                    visual_rows.push(VisualStreamRow::Protocol(entry_idx));
                }
            }
        }
        let total_rows = visual_rows.len();
        self.layout.total_cmd_visual_lines = total_rows;
        let stream_has_sb = total_rows > visible_rows;
        if stream_has_sb {
            self.draw_scrollbar(
                panel,
                ox,
                oy,
                stream_x + stream_w.saturating_sub(5 * s),
                stream_y + 3 * s,
                stream_h.saturating_sub(6 * s),
                total_rows,
                visible_rows,
                self.cmd_scroll_from_bottom,
                true,
                ScrollKind::SessionStream,
                s,
            );
        }
        let row_w = if stream_has_sb {
            stream_w.saturating_sub(9 * s)
        } else {
            stream_w.saturating_sub(2 * s)
        };

        let row_end = total_rows.saturating_sub(self.cmd_scroll_from_bottom.min(total_rows));
        let row_start = row_end.saturating_sub(visible_rows);
        let mut y = stream_y + 2 * s;
        for row in visual_rows.iter().skip(row_start).take(row_end - row_start) {
            match row {
                VisualStreamRow::Console { kind, text } => {
                    let col = match kind {
                        ConsoleLineKind::Prompt if text.starts_with('{') => CYAN,
                        ConsoleLineKind::Prompt => GOLD,
                        ConsoleLineKind::Info => TEXT,
                        ConsoleLineKind::Ok => EMERALD,
                        ConsoleLineKind::Err => CRIMSON,
                    };
                    hud::draw_text_argb(
                        panel,
                        text,
                        stream_x + 5 * s,
                        y + 2 * s,
                        s,
                        text_cols,
                        col,
                    );
                }
                &VisualStreamRow::Protocol(entry_idx) => {
                    let Some(StreamEntry::Protocol(ev)) = self.stream.get(entry_idx) else {
                        continue;
                    };
                    let rect = Rect {
                        x: ox + stream_x + s,
                        y: oy + y,
                        w: row_w,
                        h: row_h.saturating_sub(s),
                    };
                    let is_sel = self.selected_event == Some(ev.seq);
                    let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                    let bg = if is_sel {
                        ROW_SEL_BG
                    } else if hovered {
                        ROW_HOVER_BG
                    } else if !ev.ok {
                        CRIMSON_BG
                    } else {
                        HEADER_BG
                    };
                    hud::fill_rect_argb(panel, stream_x + s, y, row_w, row_h.saturating_sub(s), bg);
                    hud::fill_rect_argb(
                        panel,
                        stream_x + s,
                        y,
                        2 * s,
                        row_h.saturating_sub(s),
                        if ev.ok { EMERALD } else { CRIMSON },
                    );
                    let badge_x = stream_x + 5 * s;
                    hud::draw_text_argb(
                        panel,
                        "ai",
                        badge_x,
                        y + 2 * s,
                        s,
                        2,
                        if ev.ok { CYAN } else { CRIMSON },
                    );

                    let right_meta = format!("{} {:.1}ms", short_from(&ev.from), ev.elapsed_ms);
                    let right_w = (right_meta.len() as u32 * char_w).min(row_w / 2);
                    let right_x = stream_x + s + row_w.saturating_sub(right_w + 3 * s);
                    hud::draw_text_argb(
                        panel,
                        &right_meta,
                        right_x,
                        y + 2 * s,
                        s,
                        right_meta.len(),
                        MUTED,
                    );

                    let left_x = badge_x + 3 * char_w;
                    let left_cols =
                        (right_x.saturating_sub(left_x + 4 * s) / char_w).max(4) as usize;
                    if ev.detail.is_empty() {
                        hud::draw_text_argb(
                            panel,
                            &ev.op,
                            left_x,
                            y + 2 * s,
                            s,
                            left_cols,
                            if ev.ok { IVORY } else { CRIMSON },
                        );
                    } else {
                        let left_txt = format!("{} {}", ev.op, ev.detail);
                        hud::draw_text_argb(
                            panel,
                            &left_txt,
                            left_x,
                            y + 2 * s,
                            s,
                            left_cols,
                            if ev.ok { IVORY } else { CRIMSON },
                        );
                    }
                    self.layout
                        .hits
                        .push((rect, HitTarget::SelectProtocolEvent(ev.seq)));
                }
            }
            y += row_h;
        }
        let stream_rect = Rect {
            x: ox + stream_x,
            y: oy + stream_y,
            w: if stream_has_sb {
                stream_w.saturating_sub(8 * s)
            } else {
                stream_w
            },
            h: stream_h,
        };
        self.layout.hits.push((stream_rect, HitTarget::CmdLogArea));

        // ---- 2a. Selected AI Event Detail Card (when inspecting a protocol row) ----
        if let Some(ev) = selected_ev {
            let dy = if side_by_side {
                stream_y
            } else {
                stream_y + stream_h + 4 * s
            };
            hud::fill_rect_argb(panel, side_x, dy, side_w, detail_h, HEADER_BG);
            hud::stroke_rect_argb(
                panel,
                side_x,
                dy,
                side_w,
                detail_h,
                s,
                if ev.ok { BORDER_GOLD } else { CRIMSON },
            );
            let copy_w = (4 * cell_w + 8) * s;
            let copy_x = side_x + side_w.saturating_sub(copy_w + 4 * s);
            self.draw_button(
                panel,
                ox,
                oy,
                copy_x,
                dy + 3 * s,
                copy_w,
                11 * s,
                "copy",
                s,
                false,
                HitTarget::CopyProtocolEvent(ev.seq),
            );
            let hdr = if ev.detail.is_empty() {
                format!(
                    "#{} {} · {} · {:.1}ms",
                    ev.seq,
                    ev.op,
                    short_from(&ev.from),
                    ev.elapsed_ms
                )
            } else {
                format!(
                    "#{} {} {} · {:.1}ms",
                    ev.seq, ev.op, ev.detail, ev.elapsed_ms
                )
            };
            let hdr_cols = (copy_x.saturating_sub(side_x + 8 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(panel, &hdr, side_x + 5 * s, dy + 4 * s, s, hdr_cols, GOLD);
            let mut ly = dy + 17 * s;
            for line in &detail_wrapped {
                if !ev.ok {
                    hud::draw_text_argb(panel, line, side_x + 5 * s, ly, s, detail_cols, CRIMSON);
                } else if let Some(code) = line.strip_prefix("> ") {
                    hud::draw_text_argb(panel, ">", side_x + 5 * s, ly, s, 1, CYAN);
                    hud::draw_text_argb(
                        panel,
                        code,
                        side_x + 5 * s + 2 * char_w,
                        ly,
                        s,
                        detail_cols.saturating_sub(2).max(4),
                        IVORY,
                    );
                } else {
                    let ink = if line.starts_with("... +") {
                        MUTED
                    } else if line.starts_with("published:")
                        || line.starts_with("written:")
                        || line.starts_with("set ")
                        || line.starts_with("opened ")
                    {
                        EMERALD
                    } else {
                        TEXT
                    };
                    hud::draw_text_argb(panel, line, side_x + 5 * s, ly, s, detail_cols, ink);
                }
                ly += 10 * s;
            }
        }

        // ---- 2b. On-Demand Live Autocomplete Popup (shown while typing or Tab) ----
        let is_json = self.cmd_input.trim_start().starts_with('{');
        if popup_active {
            let tray_hdr_y = if side_by_side {
                stream_y
            } else {
                stream_y + stream_h + 4 * s
            };
            let trimmed_cmd = self.cmd_input.trim_start_matches(':').trim_start();
            let (tray_title, tray_ink) = if is_json {
                (
                    format!("protocol json · {}", self.cmd_suggestions.len()),
                    CYAN,
                )
            } else if trimmed_cmd.is_empty() {
                (format!("commands · {}", self.cmd_suggestions.len()), GOLD)
            } else if trimmed_cmd.contains(char::is_whitespace) {
                let first = trimmed_cmd.split_whitespace().next().unwrap_or("");
                if first.eq_ignore_ascii_case("param") {
                    (format!("params · {}", self.cmd_suggestions.len()), GOLD)
                } else {
                    (
                        format!("{first} args · {}", self.cmd_suggestions.len()),
                        GOLD,
                    )
                }
            } else {
                (format!("matches · {}", self.cmd_suggestions.len()), GOLD)
            };
            let tray_hint = "tab · click";
            let hint_w = (tray_hint.len() as u32) * char_w;
            let hint_x = side_x + side_w.saturating_sub(hint_w);
            let title_cols = (hint_x.saturating_sub(side_x + 4 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(
                panel,
                &tray_title,
                side_x,
                tray_hdr_y + s,
                s,
                title_cols,
                tray_ink,
            );
            hud::draw_text_argb(
                panel,
                tray_hint,
                hint_x,
                tray_hdr_y + s,
                s,
                tray_hint.len(),
                MUTED,
            );

            let tray_y = tray_hdr_y + tray_hdr_h;
            hud::fill_rect_argb(panel, side_x, tray_y, side_w, tray_h, HEADER_BG);
            hud::stroke_rect_argb(
                panel,
                side_x,
                tray_y,
                side_w,
                tray_h,
                s,
                if is_json { CYAN } else { BORDER_GOLD },
            );

            let visible_sugs = (tray_h.saturating_sub(4 * s) / sug_row_h).max(1) as usize;
            self.layout.visible_cmd_suggestions = visible_sugs;

            let total_sugs = self.cmd_suggestions.len();
            if self.cmd_selected < self.cmd_suggest_scroll {
                self.cmd_suggest_scroll = self.cmd_selected;
            } else if self.cmd_selected >= self.cmd_suggest_scroll + visible_sugs {
                self.cmd_suggest_scroll = self.cmd_selected + 1 - visible_sugs;
            }
            let max_sc = total_sugs.saturating_sub(visible_sugs);
            self.cmd_suggest_scroll = self.cmd_suggest_scroll.min(max_sc);
            let start = self.cmd_suggest_scroll;
            let end = (start + visible_sugs).min(total_sugs);
            let sug_has_sb = total_sugs > visible_sugs;
            if sug_has_sb {
                self.draw_scrollbar(
                    panel,
                    ox,
                    oy,
                    side_x + side_w.saturating_sub(5 * s),
                    tray_y + 3 * s,
                    tray_h.saturating_sub(6 * s),
                    total_sugs,
                    visible_sugs,
                    self.cmd_suggest_scroll,
                    false,
                    ScrollKind::CmdSuggestions,
                    s,
                );
            }

            let row_inner_w = if sug_has_sb {
                side_w.saturating_sub(9 * s)
            } else {
                side_w.saturating_sub(2 * s)
            };
            let total_cols = (row_inner_w.saturating_sub(12 * s) / char_w).max(14) as usize;
            let max_primary = if is_json {
                (total_cols * 62 / 100).max(18)
            } else {
                (total_cols * 46 / 100).max(12)
            };
            let longest_primary = self.cmd_suggestions[start..end]
                .iter()
                .map(|r| r.primary.chars().count())
                .max()
                .unwrap_or(10);
            let primary_cols = longest_primary.clamp(10, max_primary);
            let detail_x = side_x + 8 * s + (primary_cols as u32 + 2) * char_w;
            let detail_cols =
                (side_x + row_inner_w.saturating_sub(3 * s)).saturating_sub(detail_x) / char_w;

            let mut ry = tray_y + 2 * s;
            for idx in start..end {
                let sug = &self.cmd_suggestions[idx];
                let row_rect = Rect {
                    x: ox + side_x + s,
                    y: oy + ry,
                    w: row_inner_w,
                    h: sug_row_h.saturating_sub(s),
                };
                let is_sel = idx == self.cmd_selected;
                let hovered = self
                    .hover_pos
                    .is_some_and(|(hx, hy)| row_rect.contains(hx, hy));
                let bg = if is_sel {
                    ROW_SEL_BG
                } else if hovered {
                    ROW_HOVER_BG
                } else {
                    0
                };
                if bg != 0 {
                    hud::fill_rect_argb(
                        panel,
                        side_x + s,
                        ry,
                        row_inner_w,
                        sug_row_h.saturating_sub(s),
                        bg,
                    );
                }
                if is_sel {
                    hud::fill_rect_argb(
                        panel,
                        side_x + s,
                        ry,
                        2 * s,
                        sug_row_h.saturating_sub(s),
                        if is_json { CYAN } else { GOLD },
                    );
                }
                let primary_ink = if is_sel {
                    if is_json { CYAN } else { GOLD }
                } else if sug.active {
                    EMERALD
                } else {
                    IVORY
                };
                let detail_ink = if is_sel || hovered { TEXT } else { MUTED };
                hud::draw_text_argb(
                    panel,
                    &sug.primary,
                    side_x + 7 * s,
                    ry + 2 * s,
                    s,
                    primary_cols,
                    primary_ink,
                );
                if detail_cols >= 4 && !sug.detail.is_empty() {
                    hud::draw_text_argb(
                        panel,
                        &sug.detail,
                        detail_x,
                        ry + 2 * s,
                        s,
                        detail_cols as usize,
                        detail_ink,
                    );
                }
                self.layout
                    .hits
                    .push((row_rect, HitTarget::CmdSuggestionRow(idx)));
                ry += sug_row_h;
            }
        }

        // ---- 3. Bottom Sticky Input Box with Inline Ghost Completion ----
        let input_rect = Rect {
            x: ox + pad_x,
            y: oy + input_y,
            w: inner_w,
            h: input_h,
        };
        hud::fill_rect_argb(panel, pad_x, input_y, inner_w, input_h, INPUT_BG);
        hud::stroke_rect_argb(
            panel,
            pad_x,
            input_y,
            inner_w,
            input_h,
            s,
            if self.cmd_focused {
                if is_json { CYAN } else { GOLD }
            } else {
                BORDER_SUBTLE
            },
        );
        let prompt_y = input_y + 5 * s;
        hud::draw_text_argb(
            panel,
            if is_json { ">" } else { ":" },
            pad_x + 5 * s,
            prompt_y,
            s,
            1,
            if is_json { CYAN } else { GOLD },
        );
        let text_x = pad_x + 13 * s;
        let input_cols = (inner_w.saturating_sub(18 * s) / char_w).max(6) as usize;
        let chars: Vec<char> = self.cmd_input.chars().collect();
        let cursor = self.cmd_cursor.min(chars.len());
        let scroll = if cursor >= input_cols {
            cursor + 1 - input_cols
        } else {
            0
        };
        let shown: String = chars[scroll..(scroll + input_cols).min(chars.len())]
            .iter()
            .collect();
        if shown.is_empty() {
            let ph_x = if self.cmd_focused {
                text_x + 4 * s
            } else {
                text_x
            };
            let ph_cols = input_cols.saturating_sub(1).max(4);
            hud::draw_text_argb(
                panel,
                "type cmd, { json, or tab",
                ph_x,
                prompt_y,
                s,
                ph_cols,
                MUTED,
            );
        } else {
            hud::draw_text_argb(
                panel,
                &shown,
                text_x,
                prompt_y,
                s,
                input_cols,
                if is_json { CYAN } else { IVORY },
            );
            // Inline ghost completion suffix when caret is at end of non-empty input.
            if popup_active
                && cursor == chars.len()
                && !self.cmd_input.is_empty()
                && let Some(sug) = self.cmd_suggestions.get(self.cmd_selected)
                && let Some(comp) = &sug.completion
                && let Some(ghost) = ghost_suffix(&self.cmd_input, comp)
            {
                let used_cols = chars.len().saturating_sub(scroll);
                let rem_cols = input_cols.saturating_sub(used_cols);
                if rem_cols > 0 {
                    let ghost_x = text_x + used_cols as u32 * char_w;
                    hud::draw_text_argb(panel, &ghost, ghost_x, prompt_y, s, rem_cols, MUTED);
                }
            }
        }
        if self.cmd_focused {
            let caret_col = cursor.saturating_sub(scroll);
            let caret_x = text_x + caret_col as u32 * char_w;
            if caret_x + 2 * s < pad_x + inner_w {
                hud::fill_rect_argb(
                    panel,
                    caret_x,
                    prompt_y.saturating_sub(s),
                    2 * s,
                    9 * s,
                    if is_json { CYAN } else { GOLD },
                );
            }
        }
        self.layout.hits.push((input_rect, HitTarget::CmdInputBox));
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_scrollbar(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        h: u32,
        total: usize,
        visible: usize,
        scroll: usize,
        inverted: bool,
        kind: ScrollKind,
        s: u32,
    ) {
        if total <= visible || h <= 10 * s {
            return;
        }
        let max_scroll = total.saturating_sub(visible).max(1);
        let clamped = scroll.min(max_scroll);
        let top_pos = if inverted {
            max_scroll.saturating_sub(clamped)
        } else {
            clamped
        };
        let thumb_h = ((visible as u32 * h) / total as u32).clamp(12 * s, h);
        let travel = h.saturating_sub(thumb_h);
        let thumb_y_local = y + ((top_pos as u32 * travel) / max_scroll as u32);

        // Generous 8*s interactive hit target around the sleek 3*s visual track.
        let hit_rect = Rect {
            x: ox + x.saturating_sub(3 * s),
            y: oy + y,
            w: 8 * s,
            h,
        };
        let dragging = self.scroll_drag.is_some_and(|d| d.kind == kind);
        let hovered = self
            .hover_pos
            .is_some_and(|(hx, hy)| hit_rect.contains(hx, hy));

        hud::fill_rect_argb(panel, x, y, 3 * s, h, 0x24FF_FFFF);
        let thumb_col = if dragging {
            GOLD
        } else if hovered {
            IVORY
        } else {
            BORDER_GOLD
        };
        hud::fill_rect_argb(panel, x, thumb_y_local, 3 * s, thumb_h, thumb_col);

        self.layout.scrollbars.push(ScrollbarMetrics {
            kind,
            track: hit_rect,
            thumb_y: oy + thumb_y_local,
            thumb_h,
            max_scroll,
            inverted,
        });
        self.layout
            .hits
            .push((hit_rect, HitTarget::Scrollbar(kind)));
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_maximize_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        maximized: bool,
        s: u32,
    ) {
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if maximized {
            if hovered { ROW_SEL_BG } else { BTN_GOLD_BG }
        } else if hovered {
            BTN_HOVER_BG
        } else {
            BTN_BG
        };
        let border = if maximized || hovered {
            BORDER_GOLD
        } else {
            BORDER_SUBTLE
        };
        let ink = if maximized {
            GOLD
        } else if hovered {
            IVORY
        } else {
            MUTED
        };
        hud::fill_rect_argb(panel, x, y, w, h, bg);
        hud::stroke_rect_argb(panel, x, y, w, h, s, border);

        let ix = x + 3 * s;
        let iy = y + 3 * s;
        if maximized {
            hud::stroke_rect_argb(panel, ix + 2 * s, iy, 5 * s, 5 * s, s, ink);
            hud::fill_rect_argb(panel, ix, iy + 2 * s, 5 * s, 5 * s, bg);
            hud::stroke_rect_argb(panel, ix, iy + 2 * s, 5 * s, 5 * s, s, ink);
        } else {
            hud::stroke_rect_argb(panel, ix, iy, 7 * s, 7 * s, s, ink);
            hud::fill_rect_argb(panel, ix + s, iy + s, 5 * s, s, ink);
        }
        self.layout.hits.push((rect, HitTarget::ToggleMaximize));
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_dock_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        mode: InspectorDock,
        active: bool,
        s: u32,
    ) {
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if active {
            if hovered { ROW_SEL_BG } else { BTN_GOLD_BG }
        } else if hovered {
            BTN_HOVER_BG
        } else {
            BTN_BG
        };
        let border = if active || hovered {
            BORDER_GOLD
        } else {
            BORDER_SUBTLE
        };
        let ink = if active {
            GOLD
        } else if hovered {
            IVORY
        } else {
            MUTED
        };
        hud::fill_rect_argb(panel, x, y, w, h, bg);
        hud::stroke_rect_argb(panel, x, y, w, h, s, border);

        // Minimalist 7x7 geometric dock icon inside the 13x13 button.
        let ix = x + 3 * s;
        let iy = y + 3 * s;
        let iw = 7 * s;
        let ih = 7 * s;
        hud::stroke_rect_argb(panel, ix, iy, iw, ih, s, ink);
        match mode {
            InspectorDock::Left => {
                hud::fill_rect_argb(panel, ix + s, iy + s, 2 * s, 5 * s, ink);
            }
            InspectorDock::Bottom => {
                hud::fill_rect_argb(panel, ix + s, iy + 4 * s, 5 * s, 2 * s, ink);
            }
            InspectorDock::Right => {
                hud::fill_rect_argb(panel, ix + 4 * s, iy + s, 2 * s, 5 * s, ink);
            }
            InspectorDock::Float => {
                hud::fill_rect_argb(panel, ix + 2 * s, iy + 2 * s, 4 * s, 4 * s, bg);
                hud::stroke_rect_argb(panel, ix + 2 * s, iy + 2 * s, 4 * s, 4 * s, s, ink);
                hud::fill_rect_argb(panel, ix + 2 * s, iy + 2 * s, 4 * s, s, ink);
            }
        }
        self.layout.hits.push((rect, HitTarget::SetDock(mode)));
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        label: &str,
        s: u32,
        accent: bool,
        target: HitTarget,
    ) {
        let (cell_w, _) = hud::glyph_cell();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if accent {
            if hovered { ROW_SEL_BG } else { BTN_GOLD_BG }
        } else if hovered {
            BTN_HOVER_BG
        } else {
            BTN_BG
        };
        let border = if accent || hovered {
            BORDER_GOLD
        } else {
            BORDER_SUBTLE
        };
        let ink = if accent {
            GOLD
        } else if hovered {
            IVORY
        } else {
            TEXT
        };
        hud::fill_rect_argb(panel, x, y, w, h, bg);
        hud::stroke_rect_argb(panel, x, y, w, h, s, border);
        let text_w = (label.len() as u32 * cell_w * s).min(w.saturating_sub(2 * s));
        let tx = x + w.saturating_sub(text_w) / 2;
        let ty = y + h.saturating_sub(7 * s) / 2;
        hud::draw_text_argb(panel, label, tx, ty, s, label.len(), ink);
        self.layout.hits.push((rect, target));
    }

    fn bump(&mut self) {
        self.revision = self.revision.wrapping_add(1).max(1);
    }
}

fn fmt_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * 1024;
    const GB: u64 = 1024 * 1024 * 1024;
    if bytes >= GB {
        format!("{:.1}gb", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1}mb", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.0}kb", bytes as f64 / KB as f64)
    } else {
        format!("{bytes}b")
    }
}

fn current_param_value(session: &Session, name: &str) -> Option<Value> {
    if let Some(v) = session.params().get(name) {
        return Some(v.clone());
    }
    session
        .graph()?
        .params
        .iter()
        .find(|p| p.name == name)
        .map(|p| p.default.clone())
}

fn component_label(idx: usize) -> char {
    match idx {
        0 => 'x',
        1 => 'y',
        2 => 'z',
        _ => 'w',
    }
}

fn format_float(v: f32) -> String {
    if !v.is_finite() {
        return "0".to_owned();
    }
    let abs = v.abs();
    if abs >= 100.0 {
        format!("{v:.1}")
    } else if abs >= 10.0 {
        format!("{v:.2}")
    } else {
        let s = format!("{v:.3}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" || trimmed.is_empty() {
            "0".to_owned()
        } else {
            trimmed.to_owned()
        }
    }
}

fn format_edit_value(val: &Value, component: Option<usize>) -> String {
    match (val, component) {
        (Value::Float(f), _) => format_float(*f),
        (Value::Double(d), _) => format_float(*d as f32),
        (Value::Int(i), _) => i.to_string(),
        (Value::Vec2(v), Some(i)) if i < 2 => format_float(v[i]),
        (Value::Vec3(v), Some(i)) if i < 3 => format_float(v[i]),
        (Value::Vec4(v), Some(i)) if i < 4 => format_float(v[i]),
        (Value::IVec2(v), Some(i)) if i < 2 => v[i].to_string(),
        (Value::IVec3(v), Some(i)) if i < 3 => v[i].to_string(),
        (Value::IVec4(v), Some(i)) if i < 4 => v[i].to_string(),
        _ => format!("{val}"),
    }
}

fn vec_color_swatch(val: &Value) -> Option<u32> {
    let rgb = match val {
        Value::Vec3([r, g, b]) | Value::Vec4([r, g, b, _])
            if (0.0..=1.0).contains(r) && (0.0..=1.0).contains(g) && (0.0..=1.0).contains(b) =>
        {
            (*r, *g, *b)
        }
        _ => return None,
    };
    let to_u8 = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u32;
    Some((to_u8(rgb.0) << 16) | (to_u8(rgb.1) << 8) | to_u8(rgb.2))
}

fn scalar_fill_ratio(cur: f64, default: &Value) -> f32 {
    let def = match default {
        Value::Float(f) => *f as f64,
        Value::Double(d) => *d,
        Value::Int(i) => *i as f64,
        _ => 1.0,
    };
    let span = if def.abs() <= 1.0 && (0.0..=1.0).contains(&cur) {
        1.0
    } else {
        (def.abs() * 2.0).max(cur.abs()).max(1.0)
    };
    if cur < 0.0 {
        ((cur + span) / (2.0 * span)).clamp(0.0, 1.0) as f32
    } else {
        (cur / span).clamp(0.0, 1.0) as f32
    }
}

fn scrub_float(start: f32, dx_logical: f64, shift: bool) -> f32 {
    let base_speed = (start.abs() as f64).max(1.0) * 0.005;
    let speed = if shift { base_speed * 0.1 } else { base_speed };
    let next = start as f64 + dx_logical * speed;
    (next * 1000.0).round() as f32 / 1000.0
}

fn scrub_int(start: i32, dx_logical: f64, shift: bool) -> i32 {
    let px_per_step = if shift { 16.0 } else { 6.0 };
    let delta = (dx_logical / px_per_step).round() as i32;
    start.saturating_add(delta)
}

fn scrub_value(
    start: &Value,
    component: Option<usize>,
    dx_logical: f64,
    shift: bool,
) -> Option<Value> {
    match (start, component) {
        (Value::Float(f), None) => Some(Value::Float(scrub_float(*f, dx_logical, shift))),
        (Value::Double(d), None) => Some(Value::Double(
            scrub_float(*d as f32, dx_logical, shift) as f64
        )),
        (Value::Int(i), None) => Some(Value::Int(scrub_int(*i, dx_logical, shift))),
        (Value::Vec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = scrub_float(next[idx], dx_logical, shift);
            Some(Value::Vec2(next))
        }
        (Value::Vec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = scrub_float(next[idx], dx_logical, shift);
            Some(Value::Vec3(next))
        }
        (Value::Vec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = scrub_float(next[idx], dx_logical, shift);
            Some(Value::Vec4(next))
        }
        (Value::IVec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = scrub_int(next[idx], dx_logical, shift);
            Some(Value::IVec2(next))
        }
        (Value::IVec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = scrub_int(next[idx], dx_logical, shift);
            Some(Value::IVec3(next))
        }
        (Value::IVec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = scrub_int(next[idx], dx_logical, shift);
            Some(Value::IVec4(next))
        }
        _ => None,
    }
}

fn nudge_value(cur: &Value, component: Option<usize>, steps: i32, shift: bool) -> Option<Value> {
    let f_step = |v: f32| {
        let base = if v.abs() >= 10.0 {
            0.5
        } else if v.abs() >= 2.0 {
            0.1
        } else {
            0.05
        };
        let d = if shift { base * 0.1 } else { base } * steps as f32;
        ((v + d) * 1000.0).round() / 1000.0
    };
    match (cur, component) {
        (Value::Float(f), None) => Some(Value::Float(f_step(*f))),
        (Value::Double(d), None) => Some(Value::Double(f_step(*d as f32) as f64)),
        (Value::Int(i), None) => Some(Value::Int(i.saturating_add(steps))),
        (Value::Vec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = f_step(next[idx]);
            Some(Value::Vec2(next))
        }
        (Value::Vec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = f_step(next[idx]);
            Some(Value::Vec3(next))
        }
        (Value::Vec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = f_step(next[idx]);
            Some(Value::Vec4(next))
        }
        (Value::IVec2(v), Some(idx)) if idx < 2 => {
            let mut next = *v;
            next[idx] = next[idx].saturating_add(steps);
            Some(Value::IVec2(next))
        }
        (Value::IVec3(v), Some(idx)) if idx < 3 => {
            let mut next = *v;
            next[idx] = next[idx].saturating_add(steps);
            Some(Value::IVec3(next))
        }
        (Value::IVec4(v), Some(idx)) if idx < 4 => {
            let mut next = *v;
            next[idx] = next[idx].saturating_add(steps);
            Some(Value::IVec4(next))
        }
        _ => None,
    }
}

fn replace_component(cur: &Value, idx: usize, raw: &str) -> Option<Value> {
    match cur {
        Value::Vec2(v) if idx < 2 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::Vec2(next))
        }
        Value::Vec3(v) if idx < 3 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::Vec3(next))
        }
        Value::Vec4(v) if idx < 4 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::Vec4(next))
        }
        Value::IVec2(v) if idx < 2 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::IVec2(next))
        }
        Value::IVec3(v) if idx < 3 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::IVec3(next))
        }
        Value::IVec4(v) if idx < 4 => {
            let mut next = *v;
            next[idx] = raw.parse().ok()?;
            Some(Value::IVec4(next))
        }
        _ => None,
    }
}

fn wrap_text_cols(text: &str, max_cols: usize, cont_indent: &str) -> Vec<String> {
    let limit = max_cols.max(8);
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= limit {
        return vec![text.to_owned()];
    }
    let indent_len = cont_indent.chars().count();
    let cont_limit = limit.saturating_sub(indent_len).max(4);
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut first = true;
    while pos < chars.len() {
        let cap = if first { limit } else { cont_limit };
        let remaining = chars.len() - pos;
        let take = if remaining <= cap {
            remaining
        } else {
            let window = &chars[pos..pos + cap];
            window
                .iter()
                .rposition(|c| c.is_whitespace())
                .filter(|&ws| ws >= cap / 2)
                .map(|ws| ws + 1)
                .unwrap_or(cap)
        };
        let chunk: String = chars[pos..pos + take].iter().collect();
        let trimmed = chunk.trim_end();
        if first {
            out.push(trimmed.to_owned());
            first = false;
        } else {
            out.push(format!("{cont_indent}{}", trimmed.trim_start()));
        }
        pos += take;
        while pos < chars.len() && chars[pos].is_whitespace() && take < remaining {
            pos += 1;
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

fn ghost_suffix(input: &str, completion: &str) -> Option<String> {
    let clean = input.trim_start_matches(':');
    if clean.is_empty() || completion.len() <= clean.len() {
        return None;
    }
    let prefix = completion.get(..clean.len())?;
    if prefix.eq_ignore_ascii_case(clean) {
        Some(completion[clean.len()..].to_owned())
    } else {
        None
    }
}

fn short_from(from: &str) -> String {
    if let Some(n) = from.strip_prefix("websocket ") {
        format!("ws{n}")
    } else if let Some(n) = from.strip_prefix("socket ") {
        format!("s{n}")
    } else {
        from.to_owned()
    }
}

fn byte_index_at(s: &str, char_pos: usize) -> usize {
    s.char_indices()
        .nth(char_pos)
        .map(|(i, _)| i)
        .unwrap_or(s.len())
}

fn insert_at(buf: &mut String, cursor: &mut usize, text: &str) {
    let clean: String = text.chars().filter(|c| !c.is_control()).collect();
    if clean.is_empty() {
        return;
    }
    let idx = byte_index_at(buf, *cursor);
    buf.insert_str(idx, &clean);
    *cursor += clean.chars().count();
}

fn backspace_at(buf: &mut String, cursor: &mut usize) {
    if *cursor == 0 {
        return;
    }
    let end = byte_index_at(buf, *cursor);
    let start = byte_index_at(buf, *cursor - 1);
    buf.replace_range(start..end, "");
    *cursor -= 1;
}

fn delete_at(buf: &mut String, cursor: usize) {
    let len = buf.chars().count();
    if cursor >= len {
        return;
    }
    let start = byte_index_at(buf, cursor);
    let end = byte_index_at(buf, cursor + 1);
    buf.replace_range(start..end, "");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Arc;

    fn make_param_session() -> Session {
        use entelechy_session::Store;
        let mem = Arc::new(entelechy_session::Memory::default());
        let root = PathBuf::from("/virtual/inspector_test/scene.esn");
        let kern = PathBuf::from("/virtual/inspector_test/kernels/k.ent");
        mem.write(
            &kern,
            b"kernel insp.k@1 {\n\
              requires { field.write; }\n\
              param gain: Float = 1.0;\n\
              param enabled: Bool = true;\n\
              param tint: Vec3 = vec3(0.2, 0.6, 0.9);\n\
              output out: Image;\n\
              compute {\n\
                  if !enabled { return vec4(0.0, 0.0, 0.0, 1.0); }\n\
                  return vec4(tint * gain, 1.0);\n\
              }\n\
            }\n",
        )
        .unwrap();
        mem.write(
            &root,
            b"use \"kernels/k.ent\";\n\
              param gain: Float = 1.0;\n\
              param enabled: Bool = true;\n\
              param tint: Vec3 = vec3(0.2, 0.6, 0.9);\n\
              node n: insp.k@1 { domain = vec2(4, 4); gain = gain; enabled = enabled; tint = tint; }\n\
              output main <- n.out;\n",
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
            "test scene failed to load: {:?} (events: {events:?})",
            session.why_no_scene()
        );
        assert!(
            session
                .runtime()
                .kernel(&session.graph().unwrap().nodes[0].kernel)
                .is_some(),
            "test kernel failed to publish: {events:?}"
        );
        session
    }

    #[test]
    fn collapsed_pill_toggles_drawer_and_isolates_clicks() {
        let mut session = make_param_session();
        let mut insp = Inspector::default();
        let info = InspectorFrameInfo {
            title: "demo".into(),
            backend: "gpu".into(),
            frame_ms: Some(1.4),
            ..Default::default()
        };
        assert!(!insp.is_open());
        let pill = insp.render_panel(&session, &info, 1280, 720, 2);
        assert!(pill.width > 0 && pill.height > 0);
        let (ox, oy) = pill.origin.expect("pill origin");
        assert_eq!(
            insp.on_mouse_button(10.0, 10.0, true, true, &mut session, &info.protocol),
            InspectorAction::PassThrough
        );
        assert_eq!(
            insp.on_mouse_button(
                (ox + 8) as f64,
                (oy + 8) as f64,
                true,
                true,
                &mut session,
                &info.protocol
            ),
            InspectorAction::Consumed
        );
        assert!(insp.is_open());
        let drawer = insp.render_panel(&session, &info, 1280, 720, 2);
        assert_eq!(drawer.width, 1280);
        assert!(drawer.origin.unwrap().1 > 0);
        assert_eq!(
            insp.on_mouse_button(40.0, 200.0, true, true, &mut session, &info.protocol),
            InspectorAction::PassThrough
        );
    }

    #[test]
    fn debug_tab_renders_gpu_hotspots_and_preview_picker() {
        let mut session = make_param_session();
        let mut insp = Inspector::default();
        insp.open_tab(InspectorTab::Debug);
        assert!(insp.wants_debug_telemetry());
        let info = InspectorFrameInfo {
            title: "surface".into(),
            backend: "gpu".into(),
            frame_ms: Some(2.4),
            stats: hud::StatsSnapshot {
                interval_ms: 16.6,
                fps: 60.2,
                cpu_ms: 0.35,
                wait_ms: 0.08,
                gpu_ms: Some(2.1),
                present_ms: 14.0,
                between_ms: 0.04,
                busiest_nodes: vec![("n".into(), 1.85)],
                wait_nodes: Vec::new(),
                wait_after_ms: 0.0,
            },
            stage_branch: "main".into(),
            stage_worlds: 1,
            ..Default::default()
        };
        let panel = insp.render_panel(&session, &info, 1280, 720, 2);
        assert_eq!(panel.width, 1280);

        // Clicking node `n` in Preview Picker emits SelectPreviewNode(Some("n")).
        let node_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| match t {
                HitTarget::SelectPreviewNode(Some(id)) if id == "n" => Some(*r),
                _ => None,
            })
            .expect("node n preview hit rect");
        assert_eq!(
            insp.on_mouse_button(
                (node_rect.x + 8) as f64,
                (node_rect.y + 4) as f64,
                true,
                true,
                &mut session,
                &info.protocol
            ),
            InspectorAction::SelectPreviewNode(Some("n".into()))
        );

        // Clicking the `all/img` filter button toggles image-only filtering.
        let filter_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::TogglePreviewFilter).then_some(*r))
            .expect("preview filter button rect");
        assert_eq!(
            insp.on_mouse_button(
                (filter_rect.x + 4) as f64,
                (filter_rect.y + 4) as f64,
                true,
                true,
                &mut session,
                &info.protocol
            ),
            InspectorAction::Consumed
        );
        assert!(insp.debug_preview_images_only);
    }

    #[test]
    fn params_tab_scrubs_toggles_and_resets_live_params() {
        let mut session = make_param_session();
        let mut insp = Inspector::default();
        insp.open_tab(InspectorTab::Graph);
        let info = InspectorFrameInfo {
            title: "demo".into(),
            backend: "cpu".into(),
            ..Default::default()
        };
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);

        let gain_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| match t {
                HitTarget::ParamScrub {
                    name,
                    component: None,
                } if name == "gain" => Some(*r),
                _ => None,
            })
            .expect("gain scrub hit rect");
        let start_x = (gain_rect.x + 12) as f64;
        let cy = (gain_rect.y + 4) as f64;
        assert_eq!(
            insp.on_mouse_button(start_x, cy, true, true, &mut session, &info.protocol),
            InspectorAction::Consumed
        );
        let moved = insp.on_cursor_moved(start_x + 200.0, cy, false, &mut session);
        assert!(matches!(moved, InspectorAction::ParamChanged { ref name, .. } if name == "gain"));
        let updated = match session.params().get("gain") {
            Some(Value::Float(f)) => *f,
            other => panic!("expected Float gain, got {other:?}"),
        };
        assert!(updated > 1.0);
        assert_eq!(
            insp.on_mouse_button(
                start_x + 200.0,
                cy,
                false,
                true,
                &mut session,
                &info.protocol
            ),
            InspectorAction::Consumed
        );

        let bool_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| match t {
                HitTarget::ParamToggleBool(name) if name == "enabled" => Some(*r),
                _ => None,
            })
            .expect("enabled bool hit rect");
        let toggled = insp.on_mouse_button(
            (bool_rect.x + 6) as f64,
            (bool_rect.y + 4) as f64,
            true,
            true,
            &mut session,
            &info.protocol,
        );
        assert_eq!(
            toggled,
            InspectorAction::ParamChanged {
                name: "enabled".into(),
                value: Value::Bool(false),
            }
        );
    }

    #[test]
    fn protocol_cmd_inline_edit_and_debug_tab_routing() {
        let mut session = make_param_session();
        let mut play = entelechy_session::play::Play::new(|| 0.0);
        let mut pal = crate::cmd::CommandPalette::default();
        let mut insp = Inspector::default();

        insp.open_tab(InspectorTab::Session);
        let online = InspectorFrameInfo {
            protocol: ProtocolStatus {
                serving: true,
                listen_addr: Some("127.0.0.1:7788".into()),
                stdio: false,
            },
            ..Default::default()
        };
        insp.push_protocol_event("publish", "socket 1", "k.ent", true, "ok", 1.2);
        let _ = insp.render_panel(&session, &online, 1280, 720, 2);
        let copy_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::CopyMcp).then_some(*r))
            .expect("copy mcp button");
        assert_eq!(
            insp.on_mouse_button(
                (copy_rect.x + 8) as f64,
                (copy_rect.y + 4) as f64,
                true,
                true,
                &mut session,
                &online.protocol,
            ),
            InspectorAction::CopyAttachCommand("entelechy mcp --attach 127.0.0.1:7788".into())
        );

        let dbg_exec = pal.execute_for_console("hud", &mut session, &mut play);
        assert_eq!(
            dbg_exec.outcome,
            crate::cmd::CommandOutcome::Inspector(Some("debug".into()))
        );
        assert_eq!(InspectorTab::parse("debug"), Some(InspectorTab::Debug));
        assert_eq!(InspectorTab::parse("f10"), Some(InspectorTab::Debug));
        assert_eq!(InspectorTab::parse("session"), Some(InspectorTab::Session));
        assert_eq!(InspectorTab::parse("proto"), Some(InspectorTab::Session));
        assert_eq!(InspectorTab::parse("cmd"), Some(InspectorTab::Session));
    }

    #[test]
    fn cmd_tab_lists_commands_autocompletes_params_ghosts_and_json_templates() {
        let mut session = make_param_session();
        let pal = crate::cmd::CommandPalette::default();
        let mut insp = Inspector::default();
        let info = InspectorFrameInfo {
            title: "demo".into(),
            backend: "gpu".into(),
            ..Default::default()
        };

        // Opening SESSION keeps the stream clean when input is empty (popup hidden).
        insp.open_tab(InspectorTab::Session);
        assert!(insp.wants_keyboard());
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        assert!(!insp.cmd_popup_visible());
        assert!(insp.cmd_suggestions.is_empty());

        // Pressing Tab on empty input opens the catalog popup; clicking `mem` executes it.
        assert_eq!(
            insp.on_key("Tab", None, false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        assert!(insp.cmd_popup_visible());
        assert!(
            insp.cmd_suggestions.len() >= 20,
            "expected full command catalog on Tab, got {}",
            insp.cmd_suggestions.len()
        );
        let mem_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| match t {
                HitTarget::CmdSuggestionRow(i)
                    if insp
                        .cmd_suggestions
                        .get(*i)
                        .and_then(|s| s.quick_exec.as_deref())
                        == Some("mem") =>
                {
                    Some(*r)
                }
                _ => None,
            })
            .expect("mem command row hit rect");
        assert_eq!(
            insp.on_mouse_button(
                (mem_rect.x + 8) as f64,
                (mem_rect.y + 4) as f64,
                true,
                true,
                &mut session,
                &info.protocol,
            ),
            InspectorAction::SubmitCommand("mem".into())
        );
        assert!(
            insp.wants_keyboard(),
            "clicking suggestion keeps CMD focused"
        );
        assert!(
            !insp.cmd_popup_visible(),
            "running command auto-closes popup"
        );

        // Typing `pa` immediately pops open matching commands and ArrowRight accepts ghost `param `.
        assert_eq!(
            insp.on_key("p", Some("p"), false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        assert_eq!(
            insp.on_key("a", Some("a"), false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        assert!(insp.cmd_popup_visible());
        assert_eq!(
            insp.cmd_suggestions
                .first()
                .and_then(|s| s.completion.as_deref()),
            Some("param ")
        );
        assert_eq!(
            insp.on_key("ArrowRight", None, false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        assert_eq!(insp.cmd_input, "param ");

        // Now live scene params (`gain`, `enabled`, `tint`) are listed; ArrowDown + Tab picks `enabled `.
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        assert!(insp.cmd_suggestions.iter().any(|s| s.primary == "gain"));
        assert!(insp.cmd_suggestions.iter().any(|s| s.primary == "enabled"));
        assert_eq!(
            insp.on_key("ArrowDown", None, false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        assert_eq!(
            insp.on_key("Tab", None, false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        assert_eq!(insp.cmd_input, "param enabled ");

        // Bool param value suggestions (`true` / `false`) execute on Enter after ArrowDown.
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        assert_eq!(insp.cmd_suggestions.len(), 2);
        assert_eq!(
            insp.on_key("ArrowDown", None, false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        assert_eq!(
            insp.on_key("Enter", None, false, &mut session, &pal, None),
            InspectorAction::SubmitCommand("param enabled false".into())
        );

        // Typing `{` opens JSON Creation Protocol templates; Esc dismisses popup while keeping focus.
        assert_eq!(
            insp.on_key("{", Some("{"), false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        assert!(insp.cmd_popup_visible());
        assert!(
            insp.cmd_suggestions
                .iter()
                .any(|s| s.primary == r#"{"op":"status"}"#)
        );
        assert_eq!(
            insp.on_key("Escape", None, false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        assert!(!insp.cmd_popup_visible());
        assert!(insp.wants_keyboard(), "first Escape dismisses popup only");
        assert_eq!(
            insp.on_key("Escape", None, false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        assert!(!insp.wants_keyboard(), "second Escape blurs CMD focus");
    }

    #[test]
    fn draggable_scrollbar_and_preview_image_port_classification() {
        let mut session = make_param_session();
        let node_id = entelechy_graph::NodeId::from("n");
        let (port, kind) = entelechy_session::play::preview_port_and_kind(&session, &node_id);
        assert_eq!(port, "out");
        assert_eq!(kind, entelechy_session::play::PreviewKind::Image);

        let mut insp = Inspector::default();
        let info = InspectorFrameInfo {
            title: "demo".into(),
            backend: "gpu".into(),
            ..Default::default()
        };
        insp.open_tab(InspectorTab::Session);
        for i in 0..40 {
            insp.push_console_line(ConsoleLineKind::Info, format!("line {i}"));
        }
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        let sb = insp
            .layout
            .scrollbars
            .iter()
            .copied()
            .find(|m| m.kind == ScrollKind::SessionStream)
            .expect("SESSION stream scrollbar");
        assert_eq!(insp.cmd_scroll_from_bottom, 0);
        // Click near top of scrollbar track -> jumps scroll toward top of log!
        let click_x = (sb.track.x + sb.track.w / 2) as f64;
        let top_y = (sb.track.y + 4) as f64;
        assert_eq!(
            insp.on_mouse_button(click_x, top_y, true, true, &mut session, &info.protocol),
            InspectorAction::Consumed
        );
        assert!(insp.is_scrubbing());
        assert!(insp.cmd_scroll_from_bottom > 0);
        // Drag down to bottom -> returns scroll back toward 0!
        let bot_y = (sb.track.y + sb.track.h) as f64;
        assert_eq!(
            insp.on_cursor_moved(click_x, bot_y, false, &mut session),
            InspectorAction::Consumed
        );
        assert_eq!(insp.cmd_scroll_from_bottom, 0);
        assert_eq!(
            insp.on_mouse_button(click_x, bot_y, false, true, &mut session, &info.protocol),
            InspectorAction::Consumed
        );
        assert!(!insp.is_scrubbing());
    }

    #[test]
    fn soul_loop_hotspot_click_reset_all_proto_copy_and_wrap() {
        let mut session = make_param_session();
        let mut insp = Inspector::default();

        // 1. PARAMS `reset all` appears when modified and resets every overridden param.
        session.set_param("gain", Value::Float(3.5)).unwrap();
        session.set_param("enabled", Value::Bool(false)).unwrap();
        insp.open_tab(InspectorTab::Graph);
        let info = InspectorFrameInfo {
            title: "demo".into(),
            backend: "gpu".into(),
            ..Default::default()
        };
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        let rst_all = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::ParamResetAll).then_some(*r))
            .expect("reset all button");
        assert_eq!(
            insp.on_mouse_button(
                (rst_all.x + 6) as f64,
                (rst_all.y + 4) as f64,
                true,
                true,
                &mut session,
                &info.protocol,
            ),
            InspectorAction::ParamsReset(2)
        );
        assert_eq!(session.params().get("gain"), Some(&Value::Float(1.0)));
        assert_eq!(session.params().get("enabled"), Some(&Value::Bool(true)));

        // 2. DEBUG clickable GPU hotspot toggles preview.
        insp.open_tab(InspectorTab::Debug);
        let dbg_info = InspectorFrameInfo {
            title: "demo".into(),
            backend: "gpu".into(),
            stats: hud::StatsSnapshot {
                busiest_nodes: vec![("n".into(), 2.2)],
                ..Default::default()
            },
            stage_worlds: 6,
            ..Default::default()
        };
        let _ = insp.render_panel(&session, &dbg_info, 1280, 720, 2);
        let hot_hits: Vec<Rect> = insp
            .layout
            .hits
            .iter()
            .filter_map(|(r, t)| match t {
                HitTarget::SelectPreviewNode(Some(id)) if id == "n" => Some(*r),
                _ => None,
            })
            .collect();
        assert!(
            hot_hits.len() >= 2,
            "expected both hotspot row and preview picker row for node `n`"
        );
        assert_eq!(
            insp.on_mouse_button(
                (hot_hits[0].x + 6) as f64,
                (hot_hits[0].y + 4) as f64,
                true,
                true,
                &mut session,
                &dbg_info.protocol,
            ),
            InspectorAction::SelectPreviewNode(Some("n".into()))
        );

        // 3. Unified SESSION stream interleaves AI protocol rows + multi-line detail + `[copy]`.
        insp.open_tab(InspectorTab::Session);
        insp.push_protocol_event(
            "compose",
            "socket 1",
            "kernels/game.ent, scene.esn",
            true,
            "written: kernels/game.ent, scene.esn\npublished: dodge.step@1 g7\n> kernel dodge.step@1() -> vec4\n> node sim = dodge.step@1();",
            12.4,
        );
        // Simulate Tab catalog being open before clicking the AI row; clicking must dismiss popup and reveal detail.
        insp.cmd_catalog_forced = true;
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        let ev_row = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::SelectProtocolEvent(1)).then_some(*r))
            .expect("ai protocol row in session stream");
        assert_eq!(
            insp.on_mouse_button(
                (ev_row.x + 8) as f64,
                (ev_row.y + 4) as f64,
                true,
                true,
                &mut session,
                &info.protocol,
            ),
            InspectorAction::Consumed
        );
        assert_eq!(insp.selected_event, Some(1));
        assert!(
            !insp.cmd_catalog_forced,
            "clicking AI row dismisses autocomplete popup to reveal detail card"
        );
        assert!(
            insp.wants_keyboard(),
            "clicking AI row keeps session focused"
        );
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        let copy_ev = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::CopyProtocolEvent(1)).then_some(*r))
            .expect("session detail copy button");
        assert!(matches!(
            insp.on_mouse_button(
                (copy_ev.x + 4) as f64,
                (copy_ev.y + 4) as f64,
                true,
                true,
                &mut session,
                &info.protocol,
            ),
            InspectorAction::CopyText(ref s)
                if s.contains("#1 compose kernels/game.ent, scene.esn")
                    && s.contains("published: dodge.step@1 g7")
                    && s.contains("> kernel dodge.step@1")
        ));

        // 4. Long CMD output wraps cleanly into multiple visual lines.
        let wrapped = wrap_text_cols(
            "ent://0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            30,
            "  ",
        );
        assert!(wrapped.len() >= 3);
        assert!(wrapped[1].starts_with("  "));
    }

    #[test]
    fn inspector_supports_dock_buttons_magnetic_header_drag_and_edge_resize() {
        let mut session = make_param_session();
        let mut insp = Inspector::default();
        let info = InspectorFrameInfo {
            title: "demo".into(),
            backend: "gpu".into(),
            ..Default::default()
        };
        insp.open_tab(InspectorTab::Debug);
        assert_eq!(insp.dock(), InspectorDock::Bottom);

        // 1. Default Bottom dock splits DEBUG into 2 columns; click Left -> Bottom -> Float -> Right.
        let p_bot_init = insp.render_panel(&session, &info, 1280, 720, 1);
        assert_eq!(p_bot_init.width, 1280);
        assert_eq!(
            p_bot_init.origin.map(|(_, y)| y + p_bot_init.height),
            Some(720)
        );
        let left_btn = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::SetDock(InspectorDock::Left)).then_some(*r))
            .expect("dock left button");
        assert_eq!(
            insp.on_mouse_button(
                (left_btn.x + 4) as f64,
                (left_btn.y + 4) as f64,
                true,
                true,
                &mut session,
                &info.protocol,
            ),
            InspectorAction::Consumed
        );
        assert_eq!(insp.dock(), InspectorDock::Left);
        let p_left = insp.render_panel(&session, &info, 1280, 720, 1);
        assert_eq!(p_left.origin, Some((0, 0)));

        let bot_btn = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::SetDock(InspectorDock::Bottom)).then_some(*r))
            .expect("dock bottom button");
        let _ = insp.on_mouse_button(
            (bot_btn.x + 4) as f64,
            (bot_btn.y + 4) as f64,
            true,
            true,
            &mut session,
            &info.protocol,
        );
        assert_eq!(insp.dock(), InspectorDock::Bottom);
        let p_bot = insp.render_panel(&session, &info, 1280, 720, 1);
        assert_eq!(p_bot.width, 1280);
        assert_eq!(p_bot.origin.map(|(_, y)| y + p_bot.height), Some(720));

        // Wide Bottom dock splits DEBUG into 2 columns so preview nodes stay clickable.
        let pv_hit = insp
            .layout
            .hits
            .iter()
            .find(|(_, t)| matches!(t, HitTarget::SelectPreviewNode(Some(_))));
        assert!(
            pv_hit.is_some(),
            "bottom dock DEBUG keeps preview picker visible"
        );

        // 2. Dragging header into the middle transitions smoothly to Float.
        let hdr = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::HeaderDrag).then_some(*r))
            .expect("header drag zone");
        let _ = insp.on_mouse_button(
            (hdr.x + 40) as f64,
            (hdr.y + 8) as f64,
            true,
            true,
            &mut session,
            &info.protocol,
        );
        assert_eq!(insp.cursor_hint(), InspectorCursor::Grabbing);
        let _ = insp.on_cursor_moved(520.0, 220.0, false, &mut session);
        let _ = insp.on_mouse_button(520.0, 220.0, false, true, &mut session, &info.protocol);
        assert_eq!(insp.dock(), InspectorDock::Float);
        let p_float = insp.render_panel(&session, &info, 1280, 720, 1);
        assert!(p_float.width < 1280 && p_float.height < 720);

        // 3. Dragging header near the right edge magnetically snaps back to Right.
        let hdr_f = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::HeaderDrag).then_some(*r))
            .expect("float header drag zone");
        let _ = insp.on_mouse_button(
            (hdr_f.x + 30) as f64,
            (hdr_f.y + 8) as f64,
            true,
            true,
            &mut session,
            &info.protocol,
        );
        let _ = insp.on_cursor_moved(1265.0, 180.0, false, &mut session);
        let _ = insp.on_mouse_button(1265.0, 180.0, false, true, &mut session, &info.protocol);
        assert_eq!(insp.dock(), InspectorDock::Right);

        // 4. Dragging the left resize edge of Right dock widens the drawer cleanly.
        let p_before = insp.render_panel(&session, &info, 1280, 720, 1);
        let edge = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::ResizeEdge(ResizeEdge::Left)).then_some(*r))
            .expect("right dock left resize edge");
        let _ = insp.on_mouse_button(
            (edge.x + 2) as f64,
            (edge.y + 100) as f64,
            true,
            true,
            &mut session,
            &info.protocol,
        );
        assert_eq!(insp.cursor_hint(), InspectorCursor::ResizeEW);
        let _ = insp.on_cursor_moved(
            (edge.x - 80) as f64,
            (edge.y + 100) as f64,
            false,
            &mut session,
        );
        let _ = insp.on_mouse_button(
            (edge.x - 80) as f64,
            (edge.y + 100) as f64,
            false,
            true,
            &mut session,
            &info.protocol,
        );
        let p_after = insp.render_panel(&session, &info, 1280, 720, 1);
        assert!(p_after.width > p_before.width + 60);
    }

    #[test]
    fn houdini_graph_tab_selects_node_scopes_params_switches_layouts_and_double_click_previews() {
        let mut session = make_param_session();
        let mut insp = Inspector::default();
        let info = InspectorFrameInfo {
            title: "demo".into(),
            backend: "gpu".into(),
            ..Default::default()
        };
        insp.open_tab(InspectorTab::Graph);
        assert_eq!(InspectorTab::parse("params"), Some(InspectorTab::Graph));
        assert_eq!(InspectorTab::parse("nebula"), Some(InspectorTab::Graph));
        assert_eq!(insp.graph_mode(), GraphLayoutMode::Nebula);

        // 1. Switch visual layouts via toolbar buttons: nebula -> ring -> flow -> seed -> nebula.
        let _ = insp.render_panel(&session, &info, 1280, 720, 1);
        for mode in [
            GraphLayoutMode::Ring,
            GraphLayoutMode::Flow,
            GraphLayoutMode::Seed,
            GraphLayoutMode::Nebula,
        ] {
            let btn = insp
                .layout
                .hits
                .iter()
                .find_map(|(r, t)| {
                    matches!(t, HitTarget::GraphLayout(m) if *m == mode).then_some(*r)
                })
                .expect("layout mode button");
            assert_eq!(
                insp.on_mouse_button(
                    (btn.x + 4) as f64,
                    (btn.y + 4) as f64,
                    true,
                    true,
                    &mut session,
                    &info.protocol,
                ),
                InspectorAction::Consumed
            );
            assert_eq!(insp.graph_mode(), mode);
            let _ = insp.render_panel(&session, &info, 1280, 720, 1);
        }

        // 2. Click node `n` on the graph canvas -> selects `n` and surfaces its bound params + `[pv]`.
        let bounds = insp.layout.bounds.expect("drawer bounds");
        let node_hit = insp
            .graph
            .items()
            .iter()
            .find(|i| i.id == "n")
            .expect("node `n` laid out");
        let _ = node_hit;
        let cv_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
            .expect("graph canvas hit rect");
        // Find screen coords of node `n` via hit_test_node scanning canvas.
        let mut found_pt = None;
        'scan: for ly in (cv_rect.y - bounds.y)..(cv_rect.y - bounds.y + cv_rect.h) {
            for lx in (cv_rect.x - bounds.x)..(cv_rect.x - bounds.x + cv_rect.w) {
                if let Some(h) = insp.graph.hit_test_node(lx, ly)
                    && h.id == "n"
                {
                    found_pt = Some(((bounds.x + lx) as f64, (bounds.y + ly) as f64));
                    break 'scan;
                }
            }
        }
        let (nx, ny) = found_pt.expect("rendered hit box for node `n`");
        let _ = insp.on_mouse_button(nx, ny, true, true, &mut session, &info.protocol);
        let _ = insp.on_mouse_button(nx, ny, false, true, &mut session, &info.protocol);
        assert_eq!(insp.selected_graph_node(), Some("n"));

        // Re-render in Bottom dock (wide 2-column Graph + Houdini Params split).
        insp.set_dock(InspectorDock::Bottom);
        let _ = insp.render_panel(&session, &info, 1280, 720, 1);
        assert!(
            insp.layout.hits.iter().any(|(_, t)| matches!(
                t,
                HitTarget::ParamScrub { name, component: None } if name == "gain"
            )),
            "selected node `n` exposes its live `gain` param"
        );
        assert!(
            insp.layout.hits.iter().any(|(_, t)| matches!(
                t,
                HitTarget::SelectPreviewNode(Some(id)) if id == "n"
            )),
            "selected node `n` exposes its `[pv]` preview button"
        );

        // 3. Clicking empty canvas returns to Scene Global Params; then double-clicking `n`
        // emits the Houdini Display Flag preview action.
        let bounds2 = insp.layout.bounds.expect("bottom bounds");
        let cv2 = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::GraphCanvas).then_some(*r))
            .expect("bottom graph canvas");
        let empty_x = (cv2.x + 3) as f64;
        let empty_y = (cv2.y + 3) as f64;
        let _ = insp.on_mouse_button(empty_x, empty_y, true, true, &mut session, &info.protocol);
        let _ = insp.on_mouse_button(empty_x, empty_y, false, true, &mut session, &info.protocol);
        assert_eq!(
            insp.selected_graph_node(),
            None,
            "clicking empty graph background returns to scene-level params"
        );
        let mut found2 = None;
        'scan2: for ly in (cv2.y - bounds2.y)..(cv2.y - bounds2.y + cv2.h) {
            for lx in (cv2.x - bounds2.x)..(cv2.x - bounds2.x + cv2.w) {
                if let Some(h) = insp.graph.hit_test_node(lx, ly)
                    && h.id == "n"
                {
                    found2 = Some(((bounds2.x + lx) as f64, (bounds2.y + ly) as f64));
                    break 'scan2;
                }
            }
        }
        let (nx2, ny2) = found2.expect("rendered hit box for node `n` in bottom dock");
        let _ = insp.on_mouse_button(nx2, ny2, true, true, &mut session, &info.protocol);
        let first_click = insp.on_mouse_button(nx2, ny2, false, true, &mut session, &info.protocol);
        assert_eq!(first_click, InspectorAction::Consumed);
        let _ = insp.on_mouse_button(nx2, ny2, true, true, &mut session, &info.protocol);
        let dbl = insp.on_mouse_button(nx2, ny2, false, true, &mut session, &info.protocol);
        assert_eq!(dbl, InspectorAction::SelectPreviewNode(Some("n".into())));

        // 4. 2-pane split `scene_viewport`, Maximize toggle, and draggable Graph/Params splitter.
        insp.set_dock(InspectorDock::Right);
        let vp_right = insp.scene_viewport(1280, 720, 1);
        assert_eq!(vp_right.x, 0);
        assert!(vp_right.width > 0 && vp_right.width < 1280);
        assert_eq!(vp_right.height, 720);

        insp.set_dock(InspectorDock::Left);
        let vp_left = insp.scene_viewport(1280, 720, 1);
        assert!(vp_left.x > 0 && vp_left.x + vp_left.width == 1280);

        insp.set_dock(InspectorDock::Bottom);
        let vp_bot = insp.scene_viewport(1280, 720, 1);
        assert_eq!(vp_bot.y, 0);
        assert!(vp_bot.height > 0 && vp_bot.height < 720);

        insp.set_dock(InspectorDock::Float);
        let vp_float = insp.scene_viewport(1280, 720, 1);
        assert_eq!(
            (vp_float.x, vp_float.y, vp_float.width, vp_float.height),
            (0, 0, 1280, 720)
        );

        let _ = insp.render_panel(&session, &info, 1280, 720, 1);
        let max_btn = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::ToggleMaximize).then_some(*r))
            .expect("maximize button");
        let _ = insp.on_mouse_button(
            (max_btn.x + 4) as f64,
            (max_btn.y + 4) as f64,
            true,
            true,
            &mut session,
            &info.protocol,
        );
        assert!(insp.is_maximized());
        assert_eq!(insp.scene_viewport(1280, 720, 1).width, 0);
        let p_max = insp.render_panel(&session, &info, 1280, 720, 1);
        assert_eq!((p_max.width, p_max.height), (1280, 720));

        let sp_before = insp.graph_split_ratio;
        let sp_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::GraphSplitter { wide: true }).then_some(*r))
            .expect("wide graph/params splitter");
        let _ = insp.on_mouse_button(
            (sp_rect.x + 3) as f64,
            (sp_rect.y + 40) as f64,
            true,
            true,
            &mut session,
            &info.protocol,
        );
        assert_eq!(insp.cursor_hint(), InspectorCursor::ResizeEW);
        let _ = insp.on_cursor_moved(
            (sp_rect.x + 140) as f64,
            (sp_rect.y + 40) as f64,
            false,
            &mut session,
        );
        let _ = insp.on_mouse_button(
            (sp_rect.x + 140) as f64,
            (sp_rect.y + 40) as f64,
            false,
            true,
            &mut session,
            &info.protocol,
        );
        assert!(insp.graph_split_ratio > sp_before + 0.05);
    }

    fn make_dense_graph_session(node_count: usize) -> Session {
        use entelechy_session::Store;
        let mem = Arc::new(entelechy_session::Memory::default());
        let root = PathBuf::from("/virtual/dense_perf_test/scene.esn");
        let kern = PathBuf::from("/virtual/dense_perf_test/kernels/stage.ent");
        mem.write(
            &kern,
            b"kernel perf.src@1 {\n\
              requires { field.write; }\n\
              param gain: Float = 1.0;\n\
              output out: Image;\n\
              compute { return vec4(gain, 0.4, 0.8, 1.0); }\n\
            }\n\
            kernel perf.mix@1 {\n\
              requires { field.read; field.write; }\n\
              input a: Image;\n\
              input b: Image;\n\
              param mix_f: Float = 0.5;\n\
              output out: Image;\n\
              compute { return sample(a) * mix_f + sample(b) * (1.0 - mix_f); }\n\
            }\n",
        )
        .unwrap();
        let mut esn = String::from(
            "use \"kernels/stage.ent\";\n\
             param gain: Float = 1.2;\n\
             param mix_f: Float = 0.5;\n\
             param exposure: Float = 1.0;\n\
             param tint: Vec3 = vec3(0.8, 0.6, 0.3);\n\
             param active: Bool = true;\n\
             node n0: perf.src@1 { domain = vec2(4, 4); gain = gain; }\n\
             node n1: perf.src@1 { domain = vec2(4, 4); gain = exposure; }\n",
        );
        for i in 2..node_count {
            let a = i - 1;
            let b = (i.saturating_sub(3)).max(0);
            esn.push_str(&format!(
                "node n{i}: perf.mix@1 {{ domain = vec2(4, 4); a <- n{a}.out; b <- n{b}.out; mix_f = mix_f; }}\n"
            ));
        }
        esn.push_str(&format!("output result <- n{}.out;\n", node_count - 1));
        mem.write(&root, esn.as_bytes()).unwrap();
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
            "dense perf scene failed: {:?} ({events:?})",
            session.why_no_scene()
        );
        session
    }

    #[test]
    fn benchmark_retina_ui_paths() {
        let session = make_dense_graph_session(24);
        let mut insp = Inspector::default();
        let mut info = InspectorFrameInfo {
            title: "dense_cosmos".into(),
            backend: "gpu".into(),
            frame_ms: Some(1.6),
            stats: hud::StatsSnapshot {
                interval_ms: 16.6,
                fps: 60.0,
                cpu_ms: 0.4,
                wait_ms: 0.1,
                gpu_ms: Some(1.4),
                present_ms: 14.2,
                between_ms: 0.05,
                busiest_nodes: (0..12)
                    .map(|i| (format!("n{i}"), 0.08 + i as f64 * 0.02))
                    .collect(),
                wait_nodes: Vec::new(),
                wait_after_ms: 0.0,
            },
            stage_branch: "main".into(),
            stage_worlds: 1,
            anim_time: 1.0,
            ..Default::default()
        };
        for i in 0..40 {
            insp.push_protocol_event(
                "publish",
                "websocket 1",
                format!("kernels/stage_{i}.ent"),
                true,
                format!("published perf.stage_{i}@1 (gen {i})\n> return vec4(0.8, 0.6, 0.3, 1.0);"),
                1.2,
            );
        }

        // 1. Maximized Retina 2560x1440 (scale=2) Card-LOD pan/rebuild vs anim tick.
        insp.open_tab(InspectorTab::Graph);
        insp.set_maximized(true);
        let mut reused = hud::Panel::default();
        insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2); // warm layout

        let iters = 10u32;
        let t0 = Instant::now();
        for i in 0..iters {
            insp.graph.pan_by(4.0, -2.0, 2);
            info.anim_time = 1.0 + i as f32 * 0.04;
            insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
            assert_eq!((reused.width, reused.height), (2560, 1440));
        }
        let max_pan_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

        // Verify bit-for-bit parity between `render_graph_animation_only` and full `render_into_panel`.
        info.anim_time = 2.16;
        let dirty = insp
            .render_graph_animation_only(&mut reused, info.anim_time)
            .expect("cached graph anim fast path");
        assert!(dirty.0 < dirty.1 && dirty.1 <= reused.height);
        let full_check = insp.render_panel(&session, &info, 2560, 1440, 2);
        assert_eq!(
            reused.pixels, full_check.pixels,
            "24 Hz animation fast path must be bit-identical to full render"
        );

        let t1 = Instant::now();
        for i in 0..iters {
            info.anim_time = 2.0 + i as f32 * 0.04;
            let band = insp.render_graph_animation_only(&mut reused, info.anim_time);
            assert!(band.is_some());
        }
        let max_anim_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

        // 2. Maximized Retina Star-LOD (zoomed far out).
        for _ in 0..8 {
            insp.graph.zoom_at(600.0, 600.0, -1.0, 2);
        }
        let t2 = Instant::now();
        for i in 0..iters {
            insp.graph.pan_by(2.0, 1.0, 2);
            info.anim_time = 3.0 + i as f32 * 0.04;
            insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
        }
        let star_pan_ms = t2.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

        // 3. Docked Right 2560x1440 (728x1440) Graph anim tick.
        insp.set_dock(InspectorDock::Right);
        insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
        let dock_dirty = insp
            .render_graph_animation_only(&mut reused, 4.0)
            .expect("docked graph anim fast path");
        assert!(
            dock_dirty.1 - dock_dirty.0 < reused.height,
            "docked graph dirty band should be strictly smaller than full panel height"
        );
        let t3 = Instant::now();
        for i in 0..iters {
            info.anim_time = 4.0 + i as f32 * 0.04;
            let band = insp.render_graph_animation_only(&mut reused, info.anim_time);
            assert!(band.is_some());
        }
        let dock_anim_ms = t3.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

        // 4. Debug & Session tabs on Right Dock (728x1440).
        insp.open_tab(InspectorTab::Debug);
        insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
        let t4 = Instant::now();
        for _ in 0..iters {
            insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
        }
        let debug_ms = t4.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

        insp.open_tab(InspectorTab::Session);
        insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
        let t5 = Instant::now();
        for _ in 0..iters {
            insp.render_into_panel(&mut reused, &session, &info, 2560, 1440, 2);
        }
        let session_ms = t5.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

        eprintln!(
            "[UI PERF] max_card_pan={max_pan_ms:.2}ms | max_card_anim={max_anim_ms:.2}ms | \
             max_star_pan={star_pan_ms:.2}ms | dock_anim={dock_anim_ms:.2}ms | \
             debug={debug_ms:.2}ms | session={session_ms:.2}ms"
        );
    }
}
