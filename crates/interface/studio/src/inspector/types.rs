//! Public and internal data types for the collapsible Studio Inspector.

use entelechy_kernel::Value;
use entelechy_stage::hud;

use crate::graph_canvas::GraphLayoutMode;

/// Mouse button classification forwarded from the window loop into [`super::Inspector::on_mouse_button`].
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

/// How a docked Studio drawer integrates with the live Player viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum DockBlend {
    /// Integrated overlay docking (default): Player stays 100% full-viewport
    /// behind the translucent docked Studio drawer with zero letterboxing,
    /// zero `window()` jumps, and zero stateful `<~` buffer reallocation.
    #[default]
    Overlay,
    /// Traditional 2-pane split docking: shrinks the Player viewport cleanly
    /// alongside the docked drawer so zero scene pixels are occluded.
    Split,
}

impl DockBlend {
    /// Parses a blend mode name or alias (`overlay`, `split`, ...).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "overlay" | "over" | "hud" | "blend" | "unified" | "glass" => Some(Self::Overlay),
            "split" | "inset" | "push" | "pane" => Some(Self::Split),
            _ => None,
        }
    }

    /// Short lowercase label for UI hints, layout persistence, and commands.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Overlay => "overlay",
            Self::Split => "split",
        }
    }

    /// Switches between [`Self::Overlay`] and [`Self::Split`].
    pub const fn toggle(self) -> Self {
        match self {
            Self::Overlay => Self::Split,
            Self::Split => Self::Overlay,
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
    /// Hovering a node port socket or actively dragging a connection wire.
    Crosshair,
}

/// Active tab inside the unified 4-tab Studio Inspector drawer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InspectorTab {
    /// Read-only living capsule X-Ray: virtual/disk world contents (`scene.esn`,
    /// `kernels/*.ent`, `data/*`, `tests/*.replay`) with syntax-tinted preview.
    Capsule,
    /// Houdini-style 4-mode Node Graph (`nebula`, `ring`, `flow`, `seed`) fused
    /// with contextual node params & read-only Kernel source (`[params | kernel]`).
    #[default]
    Graph,
    /// Upgraded F10 telemetry, clickable GPU node hotspots, VRAM, and F6 Preview picker.
    Debug,
    /// Unified Human × AI co-creation stream (MCP/Creation Protocol door + live timeline + CMD/JSON input).
    Session,
}

/// Contextual right-pane mode inside the `GRAPH` tab (`[params | tool | kernel]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GraphPaneMode {
    /// Houdini-style live parameter scrubbers, vector chips, and color swatches.
    #[default]
    Params,
    /// ABI-driven interactive tool workbench shown for nodes declaring `input.read`
    /// or `<~` state feedback (live state reset, big tool toggles, color swatches, steppers).
    Tool,
    /// Read-only Kernel `.ent` source X-Ray (line numbers, IrHash, capabilities).
    Kernel,
}

impl InspectorTab {
    /// Short lowercase tab label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Capsule => "capsule",
            Self::Graph => "graph",
            Self::Debug => "debug",
            Self::Session => "session",
        }
    }

    /// Parses a tab name from `:inspector <tab>`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "capsule" | "cap" | "entc" | "space" | "world" | "files" | "file" | "docs" | "doc"
            | "src" | "source" | "fs" => Some(Self::Capsule),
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
    /// Connected AI partner names seen recently via `attention({ agent })`.
    pub online_agents: Vec<String>,
    /// Name of the AI partner currently working on a `@agent` mention, if any.
    pub busy_agent: Option<String>,
    /// Live ephemeral progress line reported by `busy_agent`, if any.
    pub busy_progress: Option<String>,
    /// Whole seconds elapsed since the active working mention was submitted.
    pub busy_elapsed_s: Option<u32>,
    /// Configured local resident `--agent` command label, when launched with one.
    pub agent_cmd: Option<String>,
    /// Whether the hosted resident `--agent` child process is currently alive.
    pub agent_running: bool,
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
    /// Multiverse branch this event targeted (`None` for global/cross-universe ops).
    pub universe: Option<String>,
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
pub(super) struct ConsoleLine {
    pub(super) kind: ConsoleLineKind,
    pub(super) text: String,
    pub(super) universe: Option<String>,
}

#[derive(Clone, Debug)]
pub(super) enum StreamEntry {
    Console(ConsoleLine),
    Protocol(ProtocolEvent),
    Mention(u64),
}

/// Per-frame runtime context passed into [`super::Inspector::render_panel`].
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
    /// Whether the scene is currently in power-saving resting quiescence.
    pub resting: bool,
    /// Whether the host Player window is currently in OS/browser fullscreen mode.
    pub fullscreen: bool,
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
    /// Committed Atom Pen stroke ids on the active universe (shown as `@agent` context chip).
    pub active_strokes: Vec<u64>,
    /// Currently selected Node Graph node id (shown as `@agent` context chip).
    pub selected_node: Option<String>,
    /// World-level shared `@agent` mentions & replies snapshot from `Play::attention()`.
    pub mentions: Vec<entelechy_stage::attention::MentionRecord>,
    /// Active Multiverse branch label.
    pub stage_branch: String,
    /// Total live universes in the Multiverse DAG.
    pub stage_worlds: usize,
    /// Continuous animation clock in seconds for living dataflow pulses and star breathing.
    pub anim_time: f32,
    /// Host clock timestamp (`play.now()`) in seconds for live mention timers.
    pub host_now: f64,
}

/// Host-level action emitted by mouse/keyboard interaction with the Inspector.
#[derive(Clone, Debug, PartialEq)]
pub enum InspectorAction {
    /// Event occurred outside the Inspector; forward normally to the scene.
    PassThrough,
    /// Event was consumed inside the Inspector; do not forward to the scene.
    Consumed,
    /// Toggle OS/browser fullscreen on the host Player window (`F11` / header icon).
    ToggleFullscreen,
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
    /// Interrupt any active (`Pending` or `Working`) `@agent` work immediately.
    CancelAgent,
    /// A scene parameter was changed directly through the `GRAPH` param pane.
    ParamChanged {
        /// Parameter name.
        name: String,
        /// Newly committed value.
        value: Value,
    },
    /// All overridden scene parameters were reset to their declared defaults.
    ParamsReset(usize),
    /// A Node Graph topology edit succeeded (either committed to `.esn` or updated a canvas draft).
    GraphEdited {
        /// Short human-readable summary for toast and `SESSION` timeline.
        summary: String,
        /// `true` when `.esn` was committed and hot-synced; `false` for canvas-local draft edits.
        committed: bool,
    },
    /// A Node Graph topology edit was refused cleanly without harming the running scene.
    GraphEditRejected(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rect {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) w: u32,
    pub(super) h: u32,
}

impl Rect {
    pub(super) fn contains(self, px: u32, py: u32) -> bool {
        px >= self.x
            && py >= self.y
            && px < self.x.saturating_add(self.w)
            && py < self.y.saturating_add(self.h)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScrollKind {
    CapsuleTree,
    CapsuleContent,
    Params,
    GraphKernel,
    DebugNodes,
    SessionStream,
    SessionDetail,
    CmdSuggestions,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ScrollbarMetrics {
    pub(super) kind: ScrollKind,
    pub(super) track: Rect,
    pub(super) thumb_y: u32,
    pub(super) thumb_h: u32,
    pub(super) max_scroll: usize,
    pub(super) inverted: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ScrollbarDrag {
    pub(super) kind: ScrollKind,
    pub(super) grab_offset_y: f64,
    pub(super) track_y: u32,
    pub(super) track_h: u32,
    pub(super) thumb_h: u32,
    pub(super) max_scroll: usize,
    pub(super) inverted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResizeEdge {
    Left,
    Right,
    Top,
    BottomRight,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PanelDrag {
    pub(super) start_px: f64,
    pub(super) start_py: f64,
    pub(super) grab_offset_x: f64,
    pub(super) grab_offset_y: f64,
    pub(super) moved: bool,
    pub(super) snap_preview: Option<InspectorDock>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PanelResize {
    pub(super) edge: ResizeEdge,
    pub(super) start_px: f64,
    pub(super) start_py: f64,
    pub(super) start_w_logical: f32,
    pub(super) start_h_logical: f32,
}

#[derive(Clone, Debug)]
pub(super) struct GraphDrag {
    pub(super) node_id: Option<String>,
    pub(super) middle_pan: bool,
    pub(super) start_px: f64,
    pub(super) start_py: f64,
    pub(super) last_px: f64,
    pub(super) last_py: f64,
    pub(super) moved: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SplitterKind {
    Capsule,
    Graph,
    Debug,
    Session,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SplitterDrag {
    pub(super) kind: SplitterKind,
    pub(super) wide: bool,
    pub(super) start_px: f64,
    pub(super) start_py: f64,
    pub(super) start_ratio: f32,
    pub(super) span_px: f64,
    pub(super) moved: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HitTarget {
    ToggleCollapsed,
    ToggleMaximize,
    ToggleFullscreen,
    ToggleDockBlend,
    CycleTheme,
    SetDock(InspectorDock),
    HeaderDrag,
    ResizeEdge(ResizeEdge),
    Tab(InspectorTab),
    ToggleSearch,
    SearchInputBox,
    SearchPrev,
    SearchNext,
    CloseSearch,
    ActionFork,
    ToggleCapsuleTree,
    ToggleCapsuleGroup(u8),
    SelectCapsuleItem(String),
    CopyCapsuleItem,
    ToggleCodeFold {
        doc_hash: u64,
        start_line: usize,
    },
    ToggleCodeFoldAll(u64),
    CapsuleTreeArea,
    CapsuleContentArea,
    GraphCanvas,
    PaneSplitter {
        kind: SplitterKind,
        wide: bool,
    },
    ToggleGraphParams,
    ToggleGraphCanvasSolo,
    SetGraphPane(GraphPaneMode),
    CopySelectedKernel,
    OpenCapsuleItem(String),
    GraphKernelArea,
    GraphLayout(GraphLayoutMode),
    GraphFit,
    GraphToggleGroups,
    GraphToggleLabels,
    GraphAddNode,
    GraphUndo,
    GraphRedo,
    GraphDeleteSelected,
    GraphSelectNode(Option<String>),
    GraphExpandGroup(String),
    TogglePreviewFilter,
    SelectPreviewNode(Option<String>),
    StartServe,
    CopyMcp,
    SelectProtocolEvent(u64),
    CopyProtocolEvent(u64),
    SelectMention(u64),
    CopyMention(u64),
    DetailCardArea,
    ParamToggleBool(String),
    ParamReset(String),
    ParamResetAll,
    ParamScrub {
        name: String,
        component: Option<usize>,
    },
    ParamStepInt {
        name: String,
        delta: i32,
        min: Option<i32>,
        max: Option<i32>,
    },
    ParamSetInt {
        name: String,
        value: i32,
        label: String,
    },
    ParamSetColor {
        name: String,
        rgb: [u8; 3],
    },
    NodeResetState {
        node: String,
        ports: Vec<(String, String)>,
    },
    NodeEnableStateLoop {
        node: String,
        from_port: String,
        to_port: String,
    },
    NodeParamToggleBool {
        node: String,
        name: String,
    },
    NodeParamStepInt {
        node: String,
        name: String,
        delta: i32,
        min: Option<i32>,
        max: Option<i32>,
    },
    NodeParamSetInt {
        node: String,
        name: String,
        value: i32,
        label: String,
    },
    NodeParamSetColor {
        node: String,
        name: String,
        rgb: [u8; 3],
    },
    NodeParamReset {
        node: String,
        name: String,
    },
    NodeParamPromote {
        node: String,
        name: String,
        ty: String,
    },
    NodeParamScrub {
        node: String,
        name: String,
        component: Option<usize>,
    },
    ParamEditBox,
    CmdInputBox,
    CmdHelp,
    CmdClear,
    ToggleSessionScope,
    StopAgent,
    SelectLiveAgent(u64),
    CmdLogArea,
    CmdSuggestionRow(usize),
    Scrollbar(ScrollKind),
    DrawerBody,
}

/// Cached panel-local geometry of the 14px bottom Hint bar so fast-path
/// graph canvas repaints can update hover hints bit-for-bit identically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FooterMetrics {
    pub(super) chrome_x: u32,
    pub(super) chrome_w: u32,
    pub(super) y: u32,
    pub(super) h: u32,
    pub(super) pad_x: u32,
    pub(super) scale: u32,
    pub(super) float_grip: bool,
    pub(super) seamless: bool,
}

#[derive(Clone, Debug, Default)]
pub(super) struct InspectorLayout {
    pub(super) bounds: Option<Rect>,
    /// Cached geometry of the bottom Hint bar for fast-path hover updates.
    pub(super) footer: Option<FooterMetrics>,
    /// Last rendered bottom Hint bar content to skip redundant footer uploads on pure pan/zoom.
    pub(super) last_footer_hint: Option<super::hints::FooterHint>,
    /// Hit zones in priority order (most specific first).
    pub(super) hits: Vec<(Rect, HitTarget)>,
    pub(super) scrollbars: Vec<ScrollbarMetrics>,
    pub(super) scale: u32,
    pub(super) split_span: u32,
    pub(super) capsule_tree_visible: usize,
    pub(super) capsule_tree_total: usize,
    pub(super) capsule_content_visible: usize,
    pub(super) capsule_content_total: usize,
    pub(super) visible_param_rows: usize,
    pub(super) param_total_count: usize,
    pub(super) graph_kernel_visible: usize,
    pub(super) graph_kernel_total: usize,
    pub(super) visible_debug_nodes: usize,
    pub(super) debug_preview_count: usize,
    pub(super) visible_cmd_lines: usize,
    pub(super) total_cmd_visual_lines: usize,
    pub(super) visible_detail_lines: usize,
    pub(super) total_detail_lines: usize,
    pub(super) visible_cmd_suggestions: usize,
    pub(super) search_current: usize,
    pub(super) search_total: usize,
}

impl InspectorLayout {
    pub(super) fn hit_test(&self, px: u32, py: u32) -> Option<&HitTarget> {
        for (rect, target) in &self.hits {
            if rect.contains(px, py) {
                return Some(target);
            }
        }
        None
    }
}

#[derive(Clone, Debug)]
pub(super) struct ScrubDrag {
    /// `None` for a live scene `GraphParam`; `Some(node_id)` for a node-local
    /// literal parameter (previews smoothly during drag, commits once on release).
    pub(super) node: Option<String>,
    pub(super) name: String,
    pub(super) component: Option<usize>,
    pub(super) start_x: f64,
    pub(super) start_value: Value,
    pub(super) current_value: Value,
    pub(super) moved: bool,
}

#[derive(Clone, Debug)]
pub(super) struct ParamInlineEdit {
    pub(super) node: Option<String>,
    pub(super) name: String,
    pub(super) component: Option<usize>,
    pub(super) input: String,
    pub(super) cursor: usize,
}
