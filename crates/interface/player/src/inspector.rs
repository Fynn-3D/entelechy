//! Unified Minimalist Soul collapsible Studio Inspector drawer (`F12`,
//! `Cmd/Ctrl+\`, `F1`/`Cmd+K` -> CMD, `F10` -> DEBUG, or top-right pill) for
//! `entelechy-player`.
//!
//! Consolidates all legacy F1–F10 developer tools and Web Studio inspection
//! panels into one translucent right-docked Obsidian + Solar-Gold glass drawer
//! with zero external GUI dependencies (`0` bytes in standalone
//! `entelechy-runner`):
//!
//! - **PARAMS**: live scene parameter scrubbing, wheel nudging, bool toggles,
//!   per-component vector editing, RGB swatches, inline typing, `[r]` reset,
//!   and emerald AI-touch highlight.
//! - **DEBUG** (upgraded F10 + F2/F3/F4/F6): live FPS & CPU/GPU/Wait/Present
//!   metrics, GPU per-node hotspot bars, Host/GPU VRAM map, Atom Pen ink
//!   controls, Multiverse Stage grid/live toggles, and direct clickable Graph
//!   Node Preview picker.
//! - **PROTO**: live Creation Protocol / MCP status, one-click runtime
//!   `start :7788`, one-click `copy mcp`, and scrollable op stream with
//!   expandable response details.
//! - **CMD** (unified F1): persistent interactive console supporting all
//!   `cmd.rs` commands plus raw JSON Creation Protocol lines (`{"op":"status"}`),
//!   history, tab completion, and scrollable color-coded logs.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use entelechy_kernel::Value;
use entelechy_session::Session;
use entelechy_session::play::hud;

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

/// Active tab inside the unified Studio Inspector drawer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InspectorTab {
    /// Live declared scene parameters with direct manipulation.
    #[default]
    Params,
    /// Upgraded F10 telemetry, GPU node hotspots, VRAM, Preview picker, Pen & Stage controls.
    Debug,
    /// Live Creation Protocol / MCP connection state & op stream.
    Protocol,
    /// Persistent command & JSON protocol console (unified F1).
    Cmd,
}

impl InspectorTab {
    /// Short lowercase tab label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Params => "params",
            Self::Debug => "debug",
            Self::Protocol => "proto",
            Self::Cmd => "cmd",
        }
    }

    /// Parses a tab name from `:inspector <tab>`.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "param" | "params" | "p" => Some(Self::Params),
            "debug" | "dbg" | "hud" | "f10" | "perf" | "d" => Some(Self::Debug),
            "proto" | "protocol" | "mcp" | "serve" => Some(Self::Protocol),
            "cmd" | "console" | "cli" | "c" => Some(Self::Cmd),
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
    /// Number of committed Atom Pen strokes on the active universe.
    pub pen_strokes: usize,
    /// Whether Multiverse split-screen grid (`F2`) is enabled.
    pub stage_grid: bool,
    /// Whether background Multiverse tiles run live (`true`) or frozen (`false`, `F3`).
    pub stage_live: bool,
    /// Active Multiverse branch label.
    pub stage_branch: String,
    /// Total live universes in the Multiverse DAG.
    pub stage_worlds: usize,
}

/// Host-level action emitted by mouse/keyboard interaction with the Inspector.
#[derive(Clone, Debug, PartialEq)]
pub enum InspectorAction {
    /// Event occurred outside the Inspector; forward normally to the scene.
    PassThrough,
    /// Event was consumed inside the Inspector; do not forward to the scene.
    Consumed,
    /// Toggle scene clock pause (`F8`).
    TogglePause,
    /// Step scene clock by `frames` (`-1` = F7, `+1` = F9).
    StepFrame(i32),
    /// Reset committed `<~` state on active universe (`F5`).
    ResetState,
    /// Toggle Atom Pen annotation mode (`F4`).
    TogglePen,
    /// Select Atom Pen ink color (`0=crimson, 1=gold, 2=cyan, 3=emerald`).
    SetPenColor(u8),
    /// Undo latest Atom Pen stroke.
    PenUndo,
    /// Clear Atom Pen strokes on active universe.
    PenClear,
    /// Toggle Multiverse split-screen grid vs fullscreen (`F2`).
    ToggleStageGrid,
    /// Toggle Multiverse background tiles live vs frozen (`F3`).
    ToggleStageBackground,
    /// Directly preview a specific graph node, or `None` for final output (upgraded `F6`).
    SelectPreviewNode(Option<String>),
    /// Fork the currently loaded PQ capsule into an editable live overlay.
    ForkCapsule,
    /// Hot-start the local Creation Protocol / MCP listener (`addr` defaults to `127.0.0.1:7788`).
    StartServe(Option<String>),
    /// Copy the `entelechy mcp --attach <host:port>` command to the system clipboard.
    CopyAttachCommand(String),
    /// Execute a command or raw JSON protocol line entered in the `CMD` console.
    SubmitCommand(String),
    /// A scene parameter was changed directly through the `PARAMS` tab.
    ParamChanged {
        /// Parameter name.
        name: String,
        /// Newly committed value.
        value: Value,
    },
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

#[derive(Clone, Debug, PartialEq, Eq)]
enum HitTarget {
    ToggleCollapsed,
    Tab(InspectorTab),
    ActionStepBack,
    ActionPause,
    ActionStepForward,
    ActionReset,
    ActionPen,
    ActionFork,
    PenSwatch(u8),
    PenUndo,
    PenClear,
    StageGrid,
    StageLive,
    SelectPreviewNode(Option<String>),
    StartServe,
    CopyMcp,
    ClearProtocol,
    SelectProtocolEvent(u64),
    ParamToggleBool(String),
    ParamReset(String),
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
    DrawerBody,
}

#[derive(Clone, Debug, Default)]
struct InspectorLayout {
    bounds: Option<Rect>,
    /// Hit zones in priority order (most specific first).
    hits: Vec<(Rect, HitTarget)>,
    scale: u32,
    visible_param_rows: usize,
    visible_debug_nodes: usize,
    visible_protocol_rows: usize,
    visible_cmd_lines: usize,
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

/// Interactive collapsible Studio Inspector drawer owned by [`crate::window::WindowRunner`].
#[derive(Debug)]
pub struct Inspector {
    open: bool,
    tab: InspectorTab,
    revision: u64,
    layout: InspectorLayout,
    hover_pos: Option<(u32, u32)>,
    // Params tab state
    param_scroll: usize,
    scrub: Option<ScrubDrag>,
    param_edit: Option<ParamInlineEdit>,
    param_ai_touch: BTreeMap<String, Instant>,
    // Debug tab state
    debug_preview_scroll: usize,
    // Protocol tab state
    protocol_events: VecDeque<ProtocolEvent>,
    protocol_seq: u64,
    protocol_ok_count: u64,
    protocol_err_count: u64,
    protocol_scroll: usize,
    selected_event: Option<u64>,
    // CMD console tab state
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
    cmd_suggestions: Vec<crate::cmd::CommandSuggestion>,
}

impl Default for Inspector {
    fn default() -> Self {
        let mut lines = VecDeque::with_capacity(MAX_CONSOLE_LINES);
        lines.push_back(ConsoleLine {
            kind: ConsoleLineKind::Info,
            text: "studio console · pick below, tab complete, or type {\"op\":\"status\"}"
                .to_owned(),
        });
        Self {
            open: false,
            tab: InspectorTab::Params,
            revision: 1,
            layout: InspectorLayout::default(),
            hover_pos: None,
            param_scroll: 0,
            scrub: None,
            param_edit: None,
            param_ai_touch: BTreeMap::new(),
            debug_preview_scroll: 0,
            protocol_events: VecDeque::with_capacity(MAX_PROTOCOL_EVENTS),
            protocol_seq: 0,
            protocol_ok_count: 0,
            protocol_err_count: 0,
            protocol_scroll: 0,
            selected_event: None,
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

    /// Whether the upgraded `DEBUG` telemetry tab is currently visible.
    pub fn wants_debug_telemetry(&self) -> bool {
        self.open && self.tab == InspectorTab::Debug
    }

    /// Whether the Inspector currently owns keyboard focus (CMD input or inline
    /// parameter text editor).
    pub fn wants_keyboard(&self) -> bool {
        self.open && (self.cmd_focused || self.param_edit.is_some())
    }

    /// Whether an active parameter scrub drag is in progress.
    pub fn is_scrubbing(&self) -> bool {
        self.scrub.is_some()
    }

    /// Monotonic visual revision counter (used to avoid redundant GPU uploads).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether any AI-touched param flash timer is still active.
    pub fn has_active_flash(&self) -> bool {
        let now = Instant::now();
        self.param_ai_touch
            .values()
            .any(|t| now.duration_since(*t) < AI_TOUCH_FLASH)
    }

    /// Prunes expired AI-touch flashes and bumps revision when the visual state
    /// changes.
    pub fn tick(&mut self) {
        if self.param_ai_touch.is_empty() {
            return;
        }
        let now = Instant::now();
        let before = self.param_ai_touch.len();
        self.param_ai_touch
            .retain(|_, at| now.duration_since(*at) < AI_TOUCH_FLASH);
        if self.param_ai_touch.len() != before {
            self.bump();
        }
    }

    /// Toggles the Inspector drawer open or collapsed.
    pub fn toggle(&mut self) {
        if self.open {
            self.close();
        } else {
            self.open = true;
            if self.tab == InspectorTab::Cmd {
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
        self.cmd_focused = tab == InspectorTab::Cmd;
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
        if self.open || self.cmd_focused || self.param_edit.is_some() || self.scrub.is_some() {
            self.open = false;
            self.cmd_focused = false;
            self.param_edit = None;
            self.scrub = None;
            self.bump();
        }
    }

    /// Releases keyboard focus back to the 3D scene while keeping the drawer open.
    pub fn blur_keyboard(&mut self) {
        if self.cmd_focused || self.param_edit.is_some() {
            self.cmd_focused = false;
            self.param_edit = None;
            self.bump();
        }
    }

    /// Clears transient drag/edit state after a scene switch.
    pub fn on_scene_switch(&mut self) {
        self.param_scroll = 0;
        self.debug_preview_scroll = 0;
        self.scrub = None;
        self.param_edit = None;
        self.param_ai_touch.clear();
        self.cmd_selected = 0;
        self.cmd_suggest_scroll = 0;
        self.cmd_navigated = false;
        self.cmd_suggestions.clear();
        self.bump();
    }

    /// Highlights a parameter row briefly when changed over the Creation Protocol.
    pub fn mark_param_touched(&mut self, name: impl Into<String>) {
        self.param_ai_touch.insert(name.into(), Instant::now());
        self.bump();
    }

    /// Records a completed Creation Protocol operation into the `PROTO` feed.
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
        let ev = ProtocolEvent {
            seq: self.protocol_seq,
            op: op.into(),
            from: from.into(),
            detail: detail.into(),
            ok,
            summary: summary.into(),
            elapsed_ms,
        };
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

    /// Appends a line to the persistent `CMD` console output log.
    pub fn push_console_line(&mut self, kind: ConsoleLineKind, text: impl Into<String>) {
        let raw = text.into();
        for piece in raw.lines() {
            self.cmd_lines.push_back(ConsoleLine {
                kind,
                text: piece.to_owned(),
            });
            while self.cmd_lines.len() > MAX_CONSOLE_LINES {
                self.cmd_lines.pop_front();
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

    /// Handles pointer movement (updates hover feedback and active param scrubs).
    pub fn on_cursor_moved(
        &mut self,
        px: f64,
        py: f64,
        shift: bool,
        session: &mut Session,
    ) -> InspectorAction {
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;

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
        if next_hover != self.hover_pos {
            let prev_target = self
                .hover_pos
                .and_then(|(x, y)| self.layout.hit_test(x, y))
                .cloned();
            let next_target = next_hover
                .and_then(|(x, y)| self.layout.hit_test(x, y))
                .cloned();
            self.hover_pos = next_hover;
            if prev_target != next_target {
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
            HitTarget::Tab(tab) => {
                self.tab = tab;
                self.cmd_focused = tab == InspectorTab::Cmd;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ActionStepBack => InspectorAction::StepFrame(-1),
            HitTarget::ActionPause => InspectorAction::TogglePause,
            HitTarget::ActionStepForward => InspectorAction::StepFrame(1),
            HitTarget::ActionReset => InspectorAction::ResetState,
            HitTarget::ActionPen => InspectorAction::TogglePen,
            HitTarget::ActionFork => InspectorAction::ForkCapsule,
            HitTarget::PenSwatch(idx) => InspectorAction::SetPenColor(idx),
            HitTarget::PenUndo => InspectorAction::PenUndo,
            HitTarget::PenClear => InspectorAction::PenClear,
            HitTarget::StageGrid => InspectorAction::ToggleStageGrid,
            HitTarget::StageLive => InspectorAction::ToggleStageBackground,
            HitTarget::SelectPreviewNode(node) => InspectorAction::SelectPreviewNode(node),
            HitTarget::StartServe => InspectorAction::StartServe(None),
            HitTarget::CopyMcp => match protocol.attach_command() {
                Some(cmd) => InspectorAction::CopyAttachCommand(cmd),
                None => InspectorAction::Consumed,
            },
            HitTarget::ClearProtocol => {
                self.protocol_events.clear();
                self.protocol_scroll = 0;
                self.selected_event = None;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SelectProtocolEvent(seq) => {
                self.selected_event = if self.selected_event == Some(seq) {
                    None
                } else {
                    Some(seq)
                };
                self.bump();
                InspectorAction::Consumed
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
            HitTarget::DrawerBody => InspectorAction::Consumed,
        }
    }

    fn reset_cmd_selection(&mut self) {
        self.cmd_selected = 0;
        self.cmd_suggest_scroll = 0;
        self.cmd_navigated = false;
    }

    fn submit_cmd_line(&mut self, raw: String) -> InspectorAction {
        let line = raw.trim().to_owned();
        self.cmd_input.clear();
        self.cmd_cursor = 0;
        self.cmd_history_pos = None;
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

        if self.tab == InspectorTab::Params
            && let Some(HitTarget::ParamScrub { name, component }) =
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

        match self.tab {
            InspectorTab::Params => {
                let total = session.graph().map(|g| g.params.len()).unwrap_or(0);
                let max_scroll = total.saturating_sub(self.layout.visible_param_rows.max(1));
                if steps > 0 {
                    self.param_scroll = self.param_scroll.saturating_sub(1);
                } else {
                    self.param_scroll = (self.param_scroll + 1).min(max_scroll);
                }
                self.bump();
            }
            InspectorTab::Debug => {
                let total = session.graph().map(|g| g.nodes.len() + 1).unwrap_or(1);
                let max_scroll = total.saturating_sub(self.layout.visible_debug_nodes.max(1));
                if steps > 0 {
                    self.debug_preview_scroll = self.debug_preview_scroll.saturating_sub(1);
                } else {
                    self.debug_preview_scroll = (self.debug_preview_scroll + 1).min(max_scroll);
                }
                self.bump();
            }
            InspectorTab::Protocol => {
                let total = self.protocol_events.len();
                let max_scroll = total.saturating_sub(self.layout.visible_protocol_rows.max(1));
                if steps > 0 {
                    self.protocol_scroll = self.protocol_scroll.saturating_sub(1);
                } else {
                    self.protocol_scroll = (self.protocol_scroll + 1).min(max_scroll);
                }
                self.bump();
            }
            InspectorTab::Cmd => {
                if matches!(self.layout.hit_test(ux, uy), Some(HitTarget::CmdLogArea)) {
                    let total = self.cmd_lines.len();
                    let max_scroll = total.saturating_sub(self.layout.visible_cmd_lines.max(1));
                    if steps > 0 {
                        self.cmd_scroll_from_bottom =
                            (self.cmd_scroll_from_bottom + 2).min(max_scroll);
                    } else {
                        self.cmd_scroll_from_bottom = self.cmd_scroll_from_bottom.saturating_sub(2);
                    }
                } else {
                    let total = self.cmd_suggestions.len();
                    let max_scroll =
                        total.saturating_sub(self.layout.visible_cmd_suggestions.max(1));
                    if steps > 0 {
                        self.cmd_suggest_scroll = self.cmd_suggest_scroll.saturating_sub(1);
                    } else {
                        self.cmd_suggest_scroll = (self.cmd_suggest_scroll + 1).min(max_scroll);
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
                self.cmd_focused = false;
                self.bump();
                InspectorAction::Consumed
            }
            "Enter" => {
                let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                if self.cmd_input.trim().is_empty() {
                    if let Some(sug) = suggestions.get(sel) {
                        return self.apply_cmd_suggestion(sug, true);
                    }
                    return InspectorAction::Consumed;
                }
                if self.cmd_navigated
                    && let Some(sug) = suggestions.get(sel)
                {
                    return self.apply_cmd_suggestion(sug, true);
                }
                let line = self.cmd_input.clone();
                self.submit_cmd_line(line)
            }
            "Tab" => {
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
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            "Delete" => {
                delete_at(&mut self.cmd_input, self.cmd_cursor);
                self.cmd_history_pos = None;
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
                if self.cmd_cursor == len && !self.cmd_input.is_empty() {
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
                if let Some(pos) = self.cmd_history_pos {
                    let next = pos.saturating_sub(1);
                    self.cmd_history_pos = Some(next);
                    self.cmd_input = self.cmd_history[next].clone();
                    self.cmd_cursor = self.cmd_input.chars().count();
                    self.reset_cmd_selection();
                    self.bump();
                    return InspectorAction::Consumed;
                }
                let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                if (suggestions.is_empty()
                    || (self.cmd_input.is_empty() && self.cmd_selected == 0 && !self.cmd_navigated))
                    && !self.cmd_history.is_empty()
                {
                    let last = self.cmd_history.len() - 1;
                    self.cmd_history_pos = Some(last);
                    self.cmd_input = self.cmd_history[last].clone();
                    self.cmd_cursor = self.cmd_input.chars().count();
                    self.reset_cmd_selection();
                    self.bump();
                    return InspectorAction::Consumed;
                }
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
                }
                InspectorAction::Consumed
            }
            "ArrowDown" => {
                if let Some(pos) = self.cmd_history_pos {
                    if pos + 1 < self.cmd_history.len() {
                        let next = pos + 1;
                        self.cmd_history_pos = Some(next);
                        self.cmd_input = self.cmd_history[next].clone();
                    } else {
                        self.cmd_history_pos = None;
                        self.cmd_input.clear();
                    }
                    self.cmd_cursor = self.cmd_input.chars().count();
                    self.reset_cmd_selection();
                    self.bump();
                    return InspectorAction::Consumed;
                }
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
    /// translucent right-docked Studio Inspector drawer.
    pub fn render_panel(
        &mut self,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        scale: u32,
    ) -> hud::Panel {
        self.layout.hits.clear();
        self.layout.bounds = None;
        let s = scale.max(1);
        self.layout.scale = s;
        if win_w < 80 * s || win_h < 60 * s {
            return hud::Panel::default();
        }

        if !self.open {
            return self.render_collapsed_pill(info, win_w, s);
        }
        self.render_drawer(session, info, win_w, win_h, s)
    }

    fn render_collapsed_pill(
        &mut self,
        info: &InspectorFrameInfo,
        win_w: u32,
        s: u32,
    ) -> hud::Panel {
        let (cell_w, _) = hud::glyph_cell();
        let ms_tag = info
            .frame_ms
            .map(|m| format!("{m:.1}ms"))
            .unwrap_or_else(|| "studio".to_owned());
        let label = match &info.protocol.listen_addr {
            Some(addr) => {
                let port = addr.rsplit(':').next().unwrap_or(addr.as_str());
                format!("< :{port} · {ms_tag}")
            }
            None if info.protocol.serving => format!("< live · {ms_tag}"),
            None if info.pen_active => format!("< pen · {ms_tag}"),
            None => format!("< {ms_tag}"),
        };
        let pad_x = 8 * s;
        let has_dot = info.protocol.serving || info.pen_active;
        let dot_space = if has_dot { 8 * s } else { 0 };
        let w = (pad_x * 2 + dot_space + label.len() as u32 * cell_w * s).min(win_w);
        let h = 17 * s;
        let margin = 8 * s;
        let ox = win_w.saturating_sub(w + margin);
        let oy = margin;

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

        let mut panel = hud::Panel {
            width: w,
            height: h,
            pixels: vec![bg; (w as usize).saturating_mul(h as usize)],
            centered: false,
            origin: Some((ox, oy)),
        };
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
        panel
    }

    fn render_drawer(
        &mut self,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        s: u32,
    ) -> hud::Panel {
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let max_w = ((win_w as f32) * 0.46) as u32;
        let width = (364 * s).min(max_w.max(240 * s)).min(win_w);
        let height = win_h;
        let ox = win_w.saturating_sub(width);
        let oy = 0;

        let drawer_rect = Rect {
            x: ox,
            y: oy,
            w: width,
            h: height,
        };
        self.layout.bounds = Some(drawer_rect);

        let mut panel = hud::Panel {
            width,
            height,
            pixels: vec![GLASS_BG; (width as usize).saturating_mul(height as usize)],
            centered: false,
            origin: Some((ox, oy)),
        };
        hud::fill_rect_argb(&mut panel, 0, 0, s, height, BORDER_GOLD);

        let pad_x = 10 * s;
        let inner_w = width.saturating_sub(pad_x * 2);
        let max_cols = (inner_w / char_w).max(12) as usize;

        // ---- Header band (Row 1: title + timing + collapse; Row 2: unified F4/F5/F7/F8/F9 transport) ----
        let header_h = 38 * s;
        hud::fill_rect_argb(
            &mut panel,
            s,
            0,
            width.saturating_sub(s),
            header_h,
            HEADER_BG,
        );

        let close_w = 22 * s;
        let close_h = 13 * s;
        let close_x = width.saturating_sub(pad_x + close_w);
        let close_y = 4 * s;
        self.draw_button(
            &mut panel,
            ox,
            oy,
            close_x,
            close_y,
            close_w,
            close_h,
            ">",
            s,
            false,
            HitTarget::ToggleCollapsed,
        );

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
        let header_line = format!("{title} · {timing}");
        let header_cols = ((close_x.saturating_sub(pad_x + 4 * s)) / char_w).max(6) as usize;
        hud::draw_text_argb(
            &mut panel,
            &header_line,
            pad_x,
            7 * s,
            s,
            header_cols,
            IVORY,
        );

        // Row 2: Unified Minimalist Transport strip ([<] [pause/play] [>] [rst] [pen] + badge).
        let row2_y = 21 * s;
        let mut bx = pad_x;
        let btn_h = 13 * s;

        let step_w = 18 * s;
        self.draw_button(
            &mut panel,
            ox,
            oy,
            bx,
            row2_y,
            step_w,
            btn_h,
            "<",
            s,
            false,
            HitTarget::ActionStepBack,
        );
        bx += step_w + 3 * s;

        let pause_lbl = if info.paused { "play" } else { "pause" };
        let pause_w = (pause_lbl.len() as u32 * cell_w + 8) * s;
        self.draw_button(
            &mut panel,
            ox,
            oy,
            bx,
            row2_y,
            pause_w,
            btn_h,
            pause_lbl,
            s,
            info.paused,
            HitTarget::ActionPause,
        );
        bx += pause_w + 3 * s;

        self.draw_button(
            &mut panel,
            ox,
            oy,
            bx,
            row2_y,
            step_w,
            btn_h,
            ">",
            s,
            false,
            HitTarget::ActionStepForward,
        );
        bx += step_w + 4 * s;

        let rst_w = (3 * cell_w + 8) * s;
        self.draw_button(
            &mut panel,
            ox,
            oy,
            bx,
            row2_y,
            rst_w,
            btn_h,
            "rst",
            s,
            false,
            HitTarget::ActionReset,
        );
        bx += rst_w + 4 * s;

        let pen_w = (3 * cell_w + 8) * s;
        self.draw_button(
            &mut panel,
            ox,
            oy,
            bx,
            row2_y,
            pen_w,
            btn_h,
            "pen",
            s,
            info.pen_active,
            HitTarget::ActionPen,
        );
        bx += pen_w + 4 * s;

        if let Some(trust) = session.capsule_trust() {
            if trust.forkable {
                let fork_w = (4 * cell_w + 8) * s;
                self.draw_button(
                    &mut panel,
                    ox,
                    oy,
                    bx,
                    row2_y,
                    fork_w,
                    btn_h,
                    "fork",
                    s,
                    true,
                    HitTarget::ActionFork,
                );
                bx += fork_w + 5 * s;
            }
            let avail_cols = (width.saturating_sub(bx + pad_x) / char_w) as usize;
            if avail_cols >= 6 {
                hud::draw_text_argb(
                    &mut panel,
                    &trust.author_fingerprint,
                    bx,
                    row2_y + 3 * s,
                    s,
                    avail_cols,
                    EMERALD,
                );
            }
        } else if let Some(parent_bytes) = session.forked_from() {
            let avail_cols = (width.saturating_sub(bx + pad_x) / char_w) as usize;
            if avail_cols >= 8 {
                let badge = format!(
                    "fork:{:02x}{:02x}{:02x}{:02x}",
                    parent_bytes[0], parent_bytes[1], parent_bytes[2], parent_bytes[3]
                );
                hud::draw_text_argb(&mut panel, &badge, bx, row2_y + 3 * s, s, avail_cols, GOLD);
            }
        } else if let Some(prev) = &info.preview_node {
            let avail_cols = (width.saturating_sub(bx + pad_x) / char_w) as usize;
            if avail_cols >= 6 {
                let badge = format!("pv:{prev}");
                hud::draw_text_argb(&mut panel, &badge, bx, row2_y + 3 * s, s, avail_cols, CYAN);
            }
        }

        hud::fill_rect_argb(&mut panel, s, header_h, width.saturating_sub(s), s, DIVIDER);

        // ---- Tab strip: PARAMS | DEBUG | PROTO | CMD ----
        let tab_y = header_h + s;
        let tab_h = 18 * s;
        let param_count = session.graph().map(|g| g.params.len()).unwrap_or(0);
        let tabs = [
            (InspectorTab::Params, format!("params({param_count})")),
            (InspectorTab::Debug, "debug".to_owned()),
            (
                InspectorTab::Protocol,
                if info.protocol.serving {
                    format!("proto({})", self.protocol_events.len())
                } else {
                    "proto".to_owned()
                },
            ),
            (InspectorTab::Cmd, "cmd".to_owned()),
        ];
        let tab_w = width.saturating_sub(s) / 4;
        for (idx, (tab, lbl)) in tabs.iter().enumerate() {
            let tx = s + idx as u32 * tab_w;
            let tw = if idx == 3 {
                width.saturating_sub(tx)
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
            let text_w = (lbl.len() as u32 * cell_w * s).min(tw.saturating_sub(4 * s));
            let text_x = tx + tw.saturating_sub(text_w) / 2;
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
                text_x,
                tab_y + 5 * s,
                s,
                (tw / char_w).max(3) as usize,
                ink,
            );
            self.layout.hits.push((rect, HitTarget::Tab(*tab)));
        }
        hud::fill_rect_argb(
            &mut panel,
            s,
            tab_y + tab_h,
            width.saturating_sub(s),
            s,
            DIVIDER,
        );

        // ---- Active tab body ----
        let body_y = tab_y + tab_h + s;
        let footer_h = 14 * s;
        let body_h = height.saturating_sub(body_y + footer_h);
        match self.tab {
            InspectorTab::Params => {
                self.render_params_tab(&mut panel, session, ox, oy, body_y, body_h, width, s);
            }
            InspectorTab::Debug => {
                self.render_debug_tab(&mut panel, session, info, ox, oy, body_y, body_h, width, s);
            }
            InspectorTab::Protocol => {
                self.render_protocol_tab(&mut panel, info, ox, oy, body_y, body_h, width, s);
            }
            InspectorTab::Cmd => {
                self.render_cmd_tab(&mut panel, session, ox, oy, body_y, body_h, width, s);
            }
        }

        // ---- Bottom footer hint strip ----
        let footer_y = height.saturating_sub(footer_h);
        hud::fill_rect_argb(&mut panel, s, footer_y, width.saturating_sub(s), s, DIVIDER);
        hud::fill_rect_argb(
            &mut panel,
            s,
            footer_y + s,
            width.saturating_sub(s),
            footer_h.saturating_sub(s),
            HEADER_BG,
        );
        let footer = match self.tab {
            InspectorTab::Params => {
                if self.param_edit.is_some() {
                    "type value · enter apply · esc cancel"
                } else {
                    "drag/wheel scrub · click type · shift fine · f12 hide"
                }
            }
            InspectorTab::Debug => "click node to preview · f10/f12 toggle · cmd+k cmd",
            InspectorTab::Protocol => "click row inspect · wheel scroll · f12 hide",
            InspectorTab::Cmd => {
                if self.cmd_focused {
                    "enter run · tab/right fill · up/dn pick · esc scene"
                } else {
                    "click command or input · cmd+k focus · f12 hide"
                }
            }
        };
        hud::draw_text_argb(
            &mut panel,
            footer,
            pad_x,
            footer_y + 4 * s,
            s,
            max_cols,
            MUTED,
        );

        self.layout.hits.push((drawer_rect, HitTarget::DrawerBody));
        panel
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
        let inner_w = width.saturating_sub(pad_x * 2);
        let max_cols = (inner_w / char_w).max(12) as usize;
        let body_bottom = body_y.saturating_add(body_h);
        let mut y = body_y + 5 * s;

        // 1. Telemetry summary card (Upgraded F10 frame + GPU/CPU/Wait + Memory).
        let card1_h = 46 * s;
        hud::fill_rect_argb(panel, pad_x, y, inner_w, card1_h, CARD_BG);
        hud::stroke_rect_argb(panel, pad_x, y, inner_w, card1_h, s, BORDER_SUBTLE);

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
            pad_x + 6 * s,
            y + 5 * s,
            s,
            max_cols.saturating_sub(2),
            GOLD,
        );

        let timing_row = format!(
            "cpu {:.2}ms · wait {:.2}ms · pres {:.1}ms",
            st.cpu_ms, st.wait_ms, st.present_ms
        );
        hud::draw_text_argb(
            panel,
            &timing_row,
            pad_x + 6 * s,
            y + 18 * s,
            s,
            max_cols.saturating_sub(2),
            TEXT,
        );

        let mem = session.memory_map();
        let nodes_n = session.graph().map(|g| g.nodes.len()).unwrap_or(0);
        let mem_row = format!(
            "host {} · gpu {} · {}f · {}n",
            fmt_bytes(mem.census.host),
            fmt_bytes(mem.census.device),
            mem.census.fields,
            nodes_n
        );
        hud::draw_text_argb(
            panel,
            &mem_row,
            pad_x + 6 * s,
            y + 31 * s,
            s,
            max_cols.saturating_sub(2),
            MUTED,
        );
        y += card1_h + 6 * s;

        // 2. GPU Node Hotspots (visual Solar-Gold heat bars!).
        hud::draw_text_argb(panel, "gpu hotspots", pad_x, y, s, max_cols, GOLD);
        if st.between_ms >= 0.01 {
            let bw = format!("gap {:.2}ms", st.between_ms);
            let bx = pad_x + inner_w.saturating_sub(bw.len() as u32 * char_w);
            hud::draw_text_argb(panel, &bw, bx, y, s, bw.len(), MUTED);
        }
        y += 11 * s;

        let max_hot = 6usize;
        if st.busiest_nodes.is_empty() {
            hud::draw_text_argb(
                panel,
                "collecting gpu timestamps...",
                pad_x + 4 * s,
                y,
                s,
                max_cols.saturating_sub(1),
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
                hud::fill_rect_argb(panel, pad_x, y, inner_w, row_h.saturating_sub(s), CARD_BG);
                let frac = (*ms / peak).clamp(0.0, 1.0) as f32;
                let bar_w = ((inner_w as f32) * frac) as u32;
                if bar_w > 0 {
                    hud::fill_rect_argb(
                        panel,
                        pad_x,
                        y,
                        bar_w,
                        row_h.saturating_sub(s),
                        0x38FF_B000,
                    );
                }
                let pct = (*ms / total_gpu * 100.0).clamp(0.0, 100.0);
                let right = format!("{ms:.2}ms {pct:.0}%");
                let rx = pad_x + inner_w.saturating_sub(right.len() as u32 * char_w + 4 * s);
                hud::draw_text_argb(panel, &right, rx, y + 2 * s, s, right.len(), IVORY);
                let ncols = (rx.saturating_sub(pad_x + 8 * s) / char_w).max(4) as usize;
                hud::draw_text_argb(panel, name, pad_x + 4 * s, y + 2 * s, s, ncols, TEXT);
                y += row_h;
            }
            if let Some((w_node, w_ms)) = st.wait_nodes.first()
                && *w_ms >= 0.05
                && y + 11 * s <= body_bottom
            {
                let wtxt = format!("wait bottleneck: {w_node} {w_ms:.2}ms");
                hud::draw_text_argb(panel, &wtxt, pad_x + 2 * s, y + s, s, max_cols, CRIMSON);
                y += 11 * s;
            }
        }
        y += 5 * s;

        // 3. Unified Controls card: Atom Pen (F4) + Multiverse Stage (F2 / F3).
        let tools_h = 36 * s;
        if y + tools_h <= body_bottom {
            hud::fill_rect_argb(panel, pad_x, y, inner_w, tools_h, CARD_BG);
            hud::stroke_rect_argb(panel, pad_x, y, inner_w, tools_h, s, BORDER_SUBTLE);

            // Row A: Pen + 4 color swatches + undo + clr.
            let ry1 = y + 4 * s;
            let mut bx = pad_x + 5 * s;
            let pen_lbl = if info.pen_active { "pen:on" } else { "pen" };
            let pen_w = (pen_lbl.len() as u32 * cell_w + 8) * s;
            self.draw_button(
                panel,
                ox,
                oy,
                bx,
                ry1,
                pen_w,
                12 * s,
                pen_lbl,
                s,
                info.pen_active,
                HitTarget::ActionPen,
            );
            bx += pen_w + 5 * s;

            for (idx, rgb) in PEN_SWATCH_RGB.iter().enumerate() {
                let sw = 11 * s;
                let rect = Rect {
                    x: ox + bx,
                    y: oy + ry1,
                    w: sw,
                    h: 12 * s,
                };
                hud::fill_rect_argb(panel, bx, ry1, sw, 12 * s, 0xFF00_0000 | *rgb);
                let border = if info.pen_color_idx as usize == idx {
                    IVORY
                } else {
                    BORDER_SUBTLE
                };
                hud::stroke_rect_argb(panel, bx, ry1, sw, 12 * s, s, border);
                self.layout
                    .hits
                    .push((rect, HitTarget::PenSwatch(idx as u8)));
                bx += sw + 3 * s;
            }
            bx += 2 * s;

            let undo_w = (4 * cell_w + 6) * s;
            self.draw_button(
                panel,
                ox,
                oy,
                bx,
                ry1,
                undo_w,
                12 * s,
                "undo",
                s,
                false,
                HitTarget::PenUndo,
            );
            bx += undo_w + 3 * s;

            let clr_w = (3 * cell_w + 6) * s;
            self.draw_button(
                panel,
                ox,
                oy,
                bx,
                ry1,
                clr_w,
                12 * s,
                "clr",
                s,
                false,
                HitTarget::PenClear,
            );
            bx += clr_w + 4 * s;
            if info.pen_strokes > 0 {
                let cnt = format!("{}s", info.pen_strokes);
                let rem = (pad_x + inner_w).saturating_sub(bx) / char_w;
                if rem >= 2 {
                    hud::draw_text_argb(panel, &cnt, bx, ry1 + 2 * s, s, rem as usize, MUTED);
                }
            }

            // Row B: Multiverse Stage Grid (F2) + Live/Hold (F3) + Branch info.
            let ry2 = y + 20 * s;
            let mut sx = pad_x + 5 * s;
            let grid_lbl = if info.stage_grid { "grid:on" } else { "grid" };
            let grid_w = (grid_lbl.len() as u32 * cell_w + 8) * s;
            self.draw_button(
                panel,
                ox,
                oy,
                sx,
                ry2,
                grid_w,
                12 * s,
                grid_lbl,
                s,
                info.stage_grid,
                HitTarget::StageGrid,
            );
            sx += grid_w + 4 * s;

            let live_lbl = if info.stage_live {
                "bg:live"
            } else {
                "bg:hold"
            };
            let live_w = (live_lbl.len() as u32 * cell_w + 8) * s;
            self.draw_button(
                panel,
                ox,
                oy,
                sx,
                ry2,
                live_w,
                12 * s,
                live_lbl,
                s,
                !info.stage_live,
                HitTarget::StageLive,
            );
            sx += live_w + 6 * s;

            let stage_txt = format!(
                "{} · {}w",
                if info.stage_branch.is_empty() {
                    "main"
                } else {
                    info.stage_branch.as_str()
                },
                info.stage_worlds.max(1)
            );
            let srem = (pad_x + inner_w).saturating_sub(sx + 4 * s) / char_w;
            if srem >= 4 {
                hud::draw_text_argb(panel, &stage_txt, sx, ry2 + 2 * s, s, srem as usize, MUTED);
            }
            y += tools_h + 6 * s;
        }

        // 4. Direct Graph Node Preview Picker (upgraded F6!).
        if y + 18 * s > body_bottom {
            return;
        }
        let cur_pv = info.preview_node.as_deref().unwrap_or("output");
        hud::draw_text_argb(
            panel,
            &format!("preview node · {cur_pv}"),
            pad_x,
            y,
            s,
            max_cols,
            GOLD,
        );
        y += 11 * s;

        let mut items: Vec<(Option<String>, String)> = vec![(None, "output (final)".to_owned())];
        if let Some(graph) = session.graph() {
            for node in &graph.nodes {
                let id = node.id.to_string();
                items.push((Some(id.clone()), id));
            }
        }
        let row_h = 13 * s;
        let list_h = body_bottom.saturating_sub(y + 2 * s);
        let visible = (list_h / row_h).max(1) as usize;
        self.layout.visible_debug_nodes = visible;
        let start = self
            .debug_preview_scroll
            .min(items.len().saturating_sub(visible));
        let end = (start + visible).min(items.len());
        for (target_opt, label) in &items[start..end] {
            let rect = Rect {
                x: ox + pad_x,
                y: oy + y,
                w: inner_w,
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
            hud::fill_rect_argb(panel, pad_x, y, inner_w, row_h.saturating_sub(s), bg);
            if active {
                hud::fill_rect_argb(panel, pad_x, y, 2 * s, row_h.saturating_sub(s), GOLD);
            }
            let ink = if active {
                GOLD
            } else if hovered {
                IVORY
            } else {
                TEXT
            };
            hud::draw_text_argb(
                panel,
                label,
                pad_x + 6 * s,
                y + 3 * s,
                s,
                max_cols.saturating_sub(2),
                ink,
            );
            self.layout
                .hits
                .push((rect, HitTarget::SelectPreviewNode(target_opt.clone())));
            y += row_h;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_params_tab(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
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
        let max_cols = (inner_w / char_w).max(12) as usize;

        let Some(graph) = session.graph() else {
            hud::draw_text_argb(
                panel,
                "no scene loaded",
                pad_x,
                body_y + 10 * s,
                s,
                max_cols,
                MUTED,
            );
            return;
        };
        if graph.params.is_empty() {
            hud::draw_text_argb(
                panel,
                "no declared graph params",
                pad_x,
                body_y + 10 * s,
                s,
                max_cols,
                MUTED,
            );
            hud::draw_text_argb(
                panel,
                "add `param gain: Float = 1.0;` in .esn",
                pad_x,
                body_y + 24 * s,
                s,
                max_cols,
                MUTED,
            );
            return;
        }

        let overrides = session.params();
        let now = Instant::now();
        let row_h = 30 * s;
        let visible = (body_h / row_h).max(1) as usize;
        self.layout.visible_param_rows = visible;
        let total = graph.params.len();
        let start = self.param_scroll.min(total.saturating_sub(visible));
        let end = (start + visible).min(total);

        let mut y = body_y + 4 * s;
        for param in &graph.params[start..end] {
            let val = overrides.get(&param.name).unwrap_or(&param.default);
            let is_overridden = overrides.contains_key(&param.name);
            let is_ai_flash = self
                .param_ai_touch
                .get(&param.name)
                .is_some_and(|at| now.duration_since(*at) < AI_TOUCH_FLASH);

            let card_h = row_h.saturating_sub(4 * s);
            hud::fill_rect_argb(panel, pad_x, y, inner_w, card_h, CARD_BG);
            if is_ai_flash {
                hud::fill_rect_argb(panel, pad_x, y, 2 * s, card_h, EMERALD);
            } else if is_overridden {
                hud::fill_rect_argb(panel, pad_x, y, 2 * s, card_h, GOLD);
            }

            let name_x = pad_x + 6 * s;
            let line1_y = y + 3 * s;
            let mut right_edge = pad_x + inner_w - 4 * s;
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
            let ctrl_w = inner_w.saturating_sub(10 * s);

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
    fn render_protocol_tab(
        &mut self,
        panel: &mut hud::Panel,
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
        let max_cols = (inner_w / char_w).max(12) as usize;

        let card_y = body_y + 5 * s;
        let card_h = if info.protocol.serving {
            46 * s
        } else {
            36 * s
        };
        hud::fill_rect_argb(panel, pad_x, card_y, inner_w, card_h, CARD_BG);
        hud::stroke_rect_argb(
            panel,
            pad_x,
            card_y,
            inner_w,
            card_h,
            s,
            if info.protocol.serving {
                EMERALD
            } else {
                BORDER_SUBTLE
            },
        );

        let dot_col = if info.protocol.serving {
            EMERALD
        } else {
            MUTED
        };
        hud::fill_rect_argb(panel, pad_x + 6 * s, card_y + 6 * s, 5 * s, 5 * s, dot_col);
        let status_txt = match &info.protocol.listen_addr {
            Some(addr) => format!("live · {addr}"),
            None if info.protocol.serving => "live · stdin/stdout".to_owned(),
            None => "protocol offline".to_owned(),
        };
        hud::draw_text_argb(
            panel,
            &status_txt,
            pad_x + 15 * s,
            card_y + 5 * s,
            s,
            max_cols.saturating_sub(3),
            if info.protocol.serving { IVORY } else { MUTED },
        );

        if info.protocol.serving {
            let mut bx = pad_x + 6 * s;
            let by = card_y + 16 * s;
            if let Some(cmd) = info.protocol.attach_command() {
                let copy_w = (8 * cell_w + 10) * s;
                self.draw_button(
                    panel,
                    ox,
                    oy,
                    bx,
                    by,
                    copy_w,
                    12 * s,
                    "copy mcp",
                    s,
                    true,
                    HitTarget::CopyMcp,
                );
                bx += copy_w + 5 * s;
                let clear_w = (5 * cell_w + 8) * s;
                self.draw_button(
                    panel,
                    ox,
                    oy,
                    bx,
                    by,
                    clear_w,
                    12 * s,
                    "clear",
                    s,
                    false,
                    HitTarget::ClearProtocol,
                );
                hud::draw_text_argb(
                    panel,
                    &cmd,
                    pad_x + 6 * s,
                    card_y + 33 * s,
                    s,
                    max_cols.saturating_sub(2),
                    CYAN,
                );
            } else {
                let start_w = (12 * cell_w + 10) * s;
                self.draw_button(
                    panel,
                    ox,
                    oy,
                    bx,
                    by,
                    start_w,
                    12 * s,
                    "listen :7788",
                    s,
                    true,
                    HitTarget::StartServe,
                );
                bx += start_w + 5 * s;
                let clear_w = (5 * cell_w + 8) * s;
                self.draw_button(
                    panel,
                    ox,
                    oy,
                    bx,
                    by,
                    clear_w,
                    12 * s,
                    "clear",
                    s,
                    false,
                    HitTarget::ClearProtocol,
                );
                hud::draw_text_argb(
                    panel,
                    "stdio active · click listen for mcp attach",
                    pad_x + 6 * s,
                    card_y + 33 * s,
                    s,
                    max_cols.saturating_sub(2),
                    MUTED,
                );
            }
        } else {
            let start_w = (16 * cell_w + 10) * s;
            self.draw_button(
                panel,
                ox,
                oy,
                pad_x + 6 * s,
                card_y + 17 * s,
                start_w,
                13 * s,
                "start serve :7788",
                s,
                true,
                HitTarget::StartServe,
            );
        }

        let stats_y = card_y + card_h + 5 * s;
        let stats_txt = format!(
            "ops {} · ok {} · err {}",
            self.protocol_seq, self.protocol_ok_count, self.protocol_err_count
        );
        hud::draw_text_argb(panel, &stats_txt, pad_x, stats_y, s, max_cols, MUTED);

        let selected_ev = self
            .selected_event
            .and_then(|seq| self.protocol_events.iter().find(|e| e.seq == seq))
            .cloned();
        let detail_h = if selected_ev.is_some() { 34 * s } else { 0 };
        let list_y = stats_y + 12 * s;
        let list_h = body_y
            .saturating_add(body_h)
            .saturating_sub(list_y + detail_h + 2 * s);
        let row_h = 15 * s;
        let visible = (list_h / row_h).max(1) as usize;
        self.layout.visible_protocol_rows = visible;

        if self.protocol_events.is_empty() {
            hud::draw_text_argb(
                panel,
                "waiting for protocol ops...",
                pad_x,
                list_y + 6 * s,
                s,
                max_cols,
                MUTED,
            );
        } else {
            let total = self.protocol_events.len();
            let start = self.protocol_scroll.min(total.saturating_sub(visible));
            let end = (start + visible).min(total);
            let mut y = list_y;
            for ev in self.protocol_events.iter().skip(start).take(end - start) {
                let rect = Rect {
                    x: ox + pad_x,
                    y: oy + y,
                    w: inner_w,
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
                    CARD_BG
                };
                hud::fill_rect_argb(panel, pad_x, y, inner_w, row_h.saturating_sub(s), bg);
                let dot = if ev.ok { EMERALD } else { CRIMSON };
                hud::fill_rect_argb(panel, pad_x + 4 * s, y + 5 * s, 4 * s, 4 * s, dot);

                let right_meta = format!("{} {:.1}ms", short_from(&ev.from), ev.elapsed_ms);
                let right_w = (right_meta.len() as u32 * char_w).min(inner_w / 2);
                let right_x = pad_x + inner_w.saturating_sub(right_w + 4 * s);
                hud::draw_text_argb(
                    panel,
                    &right_meta,
                    right_x,
                    y + 4 * s,
                    s,
                    right_meta.len(),
                    MUTED,
                );

                let left_txt = if ev.detail.is_empty() {
                    ev.op.clone()
                } else {
                    format!("{} {}", ev.op, ev.detail)
                };
                let left_x = pad_x + 12 * s;
                let left_cols = (right_x.saturating_sub(left_x + 4 * s) / char_w).max(4) as usize;
                hud::draw_text_argb(
                    panel,
                    &left_txt,
                    left_x,
                    y + 4 * s,
                    s,
                    left_cols,
                    if ev.ok { IVORY } else { CRIMSON },
                );
                self.layout
                    .hits
                    .push((rect, HitTarget::SelectProtocolEvent(ev.seq)));
                y += row_h;
            }
        }

        if let Some(ev) = selected_ev {
            let dy = body_y + body_h - detail_h;
            hud::fill_rect_argb(
                panel,
                pad_x,
                dy,
                inner_w,
                detail_h.saturating_sub(2 * s),
                HEADER_BG,
            );
            hud::stroke_rect_argb(
                panel,
                pad_x,
                dy,
                inner_w,
                detail_h.saturating_sub(2 * s),
                s,
                if ev.ok { BORDER_GOLD } else { CRIMSON },
            );
            let hdr = format!(
                "#{} {} · {} · {:.1}ms",
                ev.seq, ev.op, ev.from, ev.elapsed_ms
            );
            hud::draw_text_argb(
                panel,
                &hdr,
                pad_x + 5 * s,
                dy + 4 * s,
                s,
                max_cols.saturating_sub(2),
                GOLD,
            );
            let msg = if ev.summary.is_empty() {
                if ev.ok { "ok" } else { "error" }
            } else {
                ev.summary.as_str()
            };
            hud::draw_text_argb(
                panel,
                msg,
                pad_x + 5 * s,
                dy + 16 * s,
                s,
                max_cols.saturating_sub(2),
                if ev.ok { TEXT } else { CRIMSON },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_cmd_tab(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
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

        // Refresh live command / argument / JSON suggestions against current session.
        self.cmd_suggestions =
            crate::cmd::CommandPalette::default().suggest(&self.cmd_input, session);
        if self.cmd_suggestions.is_empty() {
            self.cmd_selected = 0;
            self.cmd_suggest_scroll = 0;
        } else {
            self.cmd_selected = self.cmd_selected.min(self.cmd_suggestions.len() - 1);
        }

        // ---- Top console micro-toolbar ----
        let bar_y = body_y + 4 * s;
        let clear_w = (5 * cell_w + 8) * s;
        let help_w = (4 * cell_w + 8) * s;
        let clear_x = pad_x + inner_w.saturating_sub(clear_w);
        let help_x = clear_x.saturating_sub(help_w + 4 * s);
        self.draw_button(
            panel,
            ox,
            oy,
            help_x,
            bar_y,
            help_w,
            11 * s,
            "help",
            s,
            false,
            HitTarget::CmdHelp,
        );
        self.draw_button(
            panel,
            ox,
            oy,
            clear_x,
            bar_y,
            clear_w,
            11 * s,
            "clear",
            s,
            false,
            HitTarget::CmdClear,
        );
        let hdr_label = if self.cmd_lines.len() > 1 {
            format!("console · {}", self.cmd_lines.len())
        } else {
            "console · cmd / json".to_owned()
        };
        let hint_cols = (help_x.saturating_sub(pad_x + 4 * s) / char_w).max(6) as usize;
        hud::draw_text_argb(panel, &hdr_label, pad_x, bar_y + 2 * s, s, hint_cols, MUTED);

        // ---- Vertical split: compact output log + live autocomplete catalog + bottom input ----
        let input_h = 18 * s;
        let input_y = body_y + body_h.saturating_sub(input_h + 4 * s);
        let log_y = bar_y + 14 * s;
        let avail_h = input_y.saturating_sub(log_y + 4 * s);
        let tray_hdr_h = 12 * s;
        let row_h = 13 * s;

        let (log_h, tray_h) = if self.cmd_suggestions.is_empty() {
            let empty_tray = 18 * s;
            let lh = avail_h.saturating_sub(tray_hdr_h + empty_tray + 4 * s);
            (lh, empty_tray)
        } else if self.cmd_lines.len() <= 1 {
            // Fresh/cleared console: keep log compact so full command catalog breathes.
            let lh = (28 * s).min(avail_h / 4);
            let th = avail_h.saturating_sub(lh + tray_hdr_h + 4 * s);
            (lh, th)
        } else {
            // Active console output: balance scrollable output and live completion tray.
            let min_tray = (row_h * 5 + 6 * s).min(avail_h / 2);
            let desired_log = (avail_h * 44 / 100).max(52 * s);
            let lh = desired_log.min(avail_h.saturating_sub(tray_hdr_h + min_tray + 4 * s));
            let th = avail_h.saturating_sub(lh + tray_hdr_h + 4 * s);
            (lh, th)
        };

        // ---- 1. Output log ----
        let line_h = 11 * s;
        let visible_log = (log_h.saturating_sub(4 * s) / line_h).max(1) as usize;
        self.layout.visible_cmd_lines = visible_log;

        hud::fill_rect_argb(panel, pad_x, log_y, inner_w, log_h, CARD_BG);
        hud::stroke_rect_argb(panel, pad_x, log_y, inner_w, log_h, s, BORDER_SUBTLE);
        let log_rect = Rect {
            x: ox + pad_x,
            y: oy + log_y,
            w: inner_w,
            h: log_h,
        };
        self.layout.hits.push((log_rect, HitTarget::CmdLogArea));

        let total_log = self.cmd_lines.len();
        let log_end = total_log.saturating_sub(self.cmd_scroll_from_bottom.min(total_log));
        let log_start = log_end.saturating_sub(visible_log);
        let log_cols = (inner_w.saturating_sub(10 * s) / char_w).max(8) as usize;
        let mut y = log_y + 3 * s;
        for line in self
            .cmd_lines
            .iter()
            .skip(log_start)
            .take(log_end - log_start)
        {
            let col = match line.kind {
                ConsoleLineKind::Prompt => GOLD,
                ConsoleLineKind::Info => TEXT,
                ConsoleLineKind::Ok => EMERALD,
                ConsoleLineKind::Err => CRIMSON,
            };
            hud::draw_text_argb(panel, &line.text, pad_x + 4 * s, y, s, log_cols, col);
            y += line_h;
        }
        if total_log > visible_log && log_h > 8 * s {
            let track_h = log_h.saturating_sub(6 * s);
            let thumb_h = ((visible_log as u32 * track_h) / total_log as u32).max(8 * s);
            let max_sc = total_log.saturating_sub(visible_log).max(1);
            let top_frac = max_sc.saturating_sub(self.cmd_scroll_from_bottom.min(max_sc));
            let thumb_y = log_y
                + 3 * s
                + ((top_frac as u32 * track_h.saturating_sub(thumb_h)) / max_sc as u32);
            hud::fill_rect_argb(
                panel,
                pad_x + inner_w.saturating_sub(3 * s),
                thumb_y,
                2 * s,
                thumb_h,
                BORDER_GOLD,
            );
        }

        // ---- 2. Live Command Catalog & Autocomplete Tray ----
        let tray_hdr_y = log_y + log_h + 4 * s;
        let is_json = self.cmd_input.trim_start().starts_with('{');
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
        let hint_x = pad_x + inner_w.saturating_sub(hint_w);
        let title_cols = (hint_x.saturating_sub(pad_x + 4 * s) / char_w).max(6) as usize;
        hud::draw_text_argb(
            panel,
            &tray_title,
            pad_x,
            tray_hdr_y + 2 * s,
            s,
            title_cols,
            tray_ink,
        );
        hud::draw_text_argb(
            panel,
            tray_hint,
            hint_x,
            tray_hdr_y + 2 * s,
            s,
            tray_hint.len(),
            MUTED,
        );

        let tray_y = tray_hdr_y + tray_hdr_h;
        hud::fill_rect_argb(panel, pad_x, tray_y, inner_w, tray_h, CARD_BG);
        hud::stroke_rect_argb(
            panel,
            pad_x,
            tray_y,
            inner_w,
            tray_h,
            s,
            if is_json { CYAN } else { BORDER_SUBTLE },
        );

        let visible_sugs = (tray_h.saturating_sub(4 * s) / row_h).max(1) as usize;
        self.layout.visible_cmd_suggestions = visible_sugs;

        if self.cmd_suggestions.is_empty() {
            let empty_msg = if is_json {
                "press enter to send raw json protocol op"
            } else {
                "no completion · press enter to execute"
            };
            hud::draw_text_argb(
                panel,
                empty_msg,
                pad_x + 6 * s,
                tray_y + 5 * s,
                s,
                log_cols,
                MUTED,
            );
        } else {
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

            // Compute a razor-sharp aligned column split across visible rows.
            let total_cols = (inner_w.saturating_sub(14 * s) / char_w).max(16) as usize;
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
            let detail_x = pad_x + 8 * s + (primary_cols as u32 + 2) * char_w;
            let detail_cols =
                (pad_x + inner_w.saturating_sub(6 * s)).saturating_sub(detail_x) / char_w;

            let mut ry = tray_y + 2 * s;
            for idx in start..end {
                let sug = &self.cmd_suggestions[idx];
                let row_rect = Rect {
                    x: ox + pad_x + s,
                    y: oy + ry,
                    w: inner_w.saturating_sub(2 * s),
                    h: row_h.saturating_sub(s),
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
                        pad_x + s,
                        ry,
                        inner_w.saturating_sub(2 * s),
                        row_h.saturating_sub(s),
                        bg,
                    );
                }
                if is_sel {
                    hud::fill_rect_argb(
                        panel,
                        pad_x + s,
                        ry,
                        2 * s,
                        row_h.saturating_sub(s),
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
                    pad_x + 7 * s,
                    ry + 3 * s,
                    s,
                    primary_cols,
                    primary_ink,
                );
                if detail_cols >= 4 && !sug.detail.is_empty() {
                    hud::draw_text_argb(
                        panel,
                        &sug.detail,
                        detail_x,
                        ry + 3 * s,
                        s,
                        detail_cols as usize,
                        detail_ink,
                    );
                }
                self.layout
                    .hits
                    .push((row_rect, HitTarget::CmdSuggestionRow(idx)));
                ry += row_h;
            }
            if total_sugs > visible_sugs && tray_h > 8 * s {
                let track_h = tray_h.saturating_sub(6 * s);
                let thumb_h = ((visible_sugs as u32 * track_h) / total_sugs as u32).max(8 * s);
                let thumb_y = tray_y
                    + 3 * s
                    + ((self.cmd_suggest_scroll as u32 * track_h.saturating_sub(thumb_h))
                        / max_sc.max(1) as u32);
                hud::fill_rect_argb(
                    panel,
                    pad_x + inner_w.saturating_sub(3 * s),
                    thumb_y,
                    2 * s,
                    thumb_h,
                    BORDER_GOLD,
                );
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
        if shown.is_empty() && !self.cmd_focused {
            hud::draw_text_argb(
                panel,
                "type cmd, param, or {\"op\":...}",
                text_x,
                prompt_y,
                s,
                input_cols,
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
            if cursor == chars.len()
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
                  let s = select(0.0, gain, enabled);\n\
                  return vec4(tint * s, 1.0);\n\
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
        let _ = session.sync();
        assert!(
            session.graph().is_some(),
            "test scene failed to load: {:?}",
            session.why_no_scene()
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
        assert_eq!(drawer.height, 720);
        assert!(drawer.origin.unwrap().0 > 0);
        assert_eq!(
            insp.on_mouse_button(40.0, 200.0, true, true, &mut session, &info.protocol),
            InspectorAction::PassThrough
        );
    }

    #[test]
    fn debug_tab_renders_gpu_hotspots_pen_stage_and_preview_picker() {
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
            stage_live: true,
            stage_branch: "main".into(),
            stage_worlds: 1,
            ..Default::default()
        };
        let panel = insp.render_panel(&session, &info, 1280, 720, 2);
        assert_eq!(panel.height, 720);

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

        // Clicking Pen color swatch #1 emits SetPenColor(1).
        let sw_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::PenSwatch(1)).then_some(*r))
            .expect("pen swatch 1 rect");
        assert_eq!(
            insp.on_mouse_button(
                (sw_rect.x + 4) as f64,
                (sw_rect.y + 4) as f64,
                true,
                true,
                &mut session,
                &info.protocol
            ),
            InspectorAction::SetPenColor(1)
        );

        // Clicking Stage grid button emits ToggleStageGrid.
        let grid_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| matches!(t, HitTarget::StageGrid).then_some(*r))
            .expect("stage grid button rect");
        assert_eq!(
            insp.on_mouse_button(
                (grid_rect.x + 4) as f64,
                (grid_rect.y + 4) as f64,
                true,
                true,
                &mut session,
                &info.protocol
            ),
            InspectorAction::ToggleStageGrid
        );
    }

    #[test]
    fn params_tab_scrubs_toggles_and_resets_live_params() {
        let mut session = make_param_session();
        let mut insp = Inspector::default();
        insp.open_tab(InspectorTab::Params);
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

        insp.open_tab(InspectorTab::Protocol);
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

        // Opening CMD immediately surfaces the live command catalog.
        insp.open_tab(InspectorTab::Cmd);
        assert!(insp.wants_keyboard());
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        assert!(
            insp.cmd_suggestions.len() >= 20,
            "expected full command catalog, got {}",
            insp.cmd_suggestions.len()
        );

        // Clicking a zero-arg command (`ls`) executes it directly.
        let ls_rect = insp
            .layout
            .hits
            .iter()
            .find_map(|(r, t)| match t {
                HitTarget::CmdSuggestionRow(i)
                    if insp
                        .cmd_suggestions
                        .get(*i)
                        .and_then(|s| s.quick_exec.as_deref())
                        == Some("ls") =>
                {
                    Some(*r)
                }
                _ => None,
            })
            .expect("ls command row hit rect");
        assert_eq!(
            insp.on_mouse_button(
                (ls_rect.x + 8) as f64,
                (ls_rect.y + 4) as f64,
                true,
                true,
                &mut session,
                &info.protocol,
            ),
            InspectorAction::SubmitCommand("ls".into())
        );
        assert!(
            insp.wants_keyboard(),
            "clicking suggestion keeps CMD focused"
        );

        // Typing `pa` filters prefix matches (`param`, `pause`) and ArrowRight accepts ghost `param `.
        assert_eq!(
            insp.on_key("p", Some("p"), false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        assert_eq!(
            insp.on_key("a", Some("a"), false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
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
        assert!(
            insp.cmd_suggestions.iter().any(|s| s.primary == "gain"),
            "expected live param `gain` in suggestions"
        );
        assert!(
            insp.cmd_suggestions.iter().any(|s| s.primary == "enabled"),
            "expected live param `enabled` in suggestions"
        );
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

        // Typing `{` shows live JSON Creation Protocol templates; Enter after ArrowDown runs one.
        assert_eq!(
            insp.on_key("{", Some("{"), false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        let _ = insp.render_panel(&session, &info, 1280, 720, 2);
        assert!(
            insp.cmd_suggestions
                .iter()
                .any(|s| s.primary == r#"{"op":"status"}"#),
            "expected JSON status template"
        );
        assert_eq!(
            insp.on_key("Tab", None, false, &mut session, &pal, None),
            InspectorAction::Consumed
        );
        assert_eq!(insp.cmd_input, r#"{"op":"status"}"#);
    }
}
