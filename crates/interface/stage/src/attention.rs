//! Device-free human-AI shared attention state for live Player sessions.
//!
//! Passively observes the person's pointer, clicks, drags, scroll wheel,
//! hotkeys, window focus, and preview state without altering any input
//! delivered to the running scene. Also holds an optional AI attention mark
//! rendered by the presenter overlay (without mutating the scene's rendered
//! output Field) so a person and an AI can point at the same spot on screen.

use std::collections::VecDeque;

use entelechy_rules::placement::{PlacedRect, Placement};

/// Maximum number of recent semantic interaction events retained in memory.
pub const MAX_ATTENTION_EVENTS: usize = 16;

/// Maximum number of points stored in one Atom Pen stroke.
pub const MAX_STROKE_POINTS: usize = 128;

/// Maximum number of committed Atom Pen strokes retained simultaneously.
pub const MAX_STROKES: usize = 16;

/// Maximum number of world-level `@agent` mentions and replies retained in
/// shared session memory.
pub const MAX_MENTIONS: usize = 32;

/// Heartbeat time-to-live (in seconds) for considering a connected AI agent
/// online in the live Player `SESSION` bar.
pub const AGENT_ONLINE_TTL_S: f64 = 45.0;

/// Maximum UTF-8 character count stored for a single `@agent` mention or reply.
const MAX_MENTION_CHARS: usize = 2000;

/// Maximum UTF-8 character count stored for an ephemeral live `progress` stream
/// (supports clean multi-line activity logs, code previews, and streaming replies).
const MAX_PROGRESS_CHARS: usize = 1200;

/// Minimum squared distance (in output pixels) between consecutive Atom Pen
/// samples so freehand loops stay smooth and compact.
const STROKE_SAMPLE_DIST_SQ: f32 = 6.25;

/// Squared distance (in output pixels) past which a pointer press + move
/// graduates from a point-click to a drag gesture.
const DRAG_THRESHOLD_SQ: f32 = 16.0;

/// Default lifetime (in seconds) for a transient AI attention reticle.
pub const DEFAULT_MARK_TTL_S: f64 = 6.0;

/// Maximum finite lifetime (in seconds) for a transient AI attention reticle.
pub const MAX_MARK_TTL_S: f64 = 60.0;

/// Fade-out tail duration (in seconds) at the end of a finite mark lifetime.
const MARK_FADE_S: f64 = 0.5;

/// A point in the scene's output image coordinates together with normalized
/// `[0..1]` UV coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttentionPoint {
    /// Horizontal coordinate in output pixels (`0..width`).
    pub x: f32,
    /// Vertical coordinate in output pixels (`0..height`).
    pub y: f32,
    /// Normalized horizontal coordinate (`0.0..=1.0`).
    pub u: f32,
    /// Normalized vertical coordinate (`0.0..=1.0`).
    pub v: f32,
    /// Whether the pointer landed inside the presented picture rectangle.
    pub inside: bool,
}

impl AttentionPoint {
    /// Constructs an [`AttentionPoint`] from output pixel coordinates and the
    /// output dimensions `(width, height)`.
    pub fn from_output(x: f32, y: f32, size: (u32, u32), inside: bool) -> Self {
        let w = size.0.max(1) as f32;
        let h = size.1.max(1) as f32;
        Self {
            x,
            y,
            u: (x / w).clamp(0.0, 1.0),
            v: (y / h).clamp(0.0, 1.0),
            inside,
        }
    }

    /// Constructs an [`AttentionPoint`] from normalized `[u, v]` coordinates.
    pub fn from_uv(u: f32, v: f32, size: (u32, u32)) -> Self {
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        let w = size.0.max(1) as f32;
        let h = size.1.max(1) as f32;
        Self {
            x: u * (w - 1.0).max(0.0),
            y: v * (h - 1.0).max(0.0),
            u,
            v,
            inside: true,
        }
    }

    /// Reprojects this point into physical window coordinates inside `place`.
    pub fn to_window(self, place: &Placement) -> (f32, f32) {
        self.to_window_rect(PlacedRect::from(*place))
    }

    /// Reprojects this point into physical window coordinates inside signed `rect`.
    pub fn to_window_rect(self, rect: PlacedRect) -> (f32, f32) {
        (rect.x + self.u * rect.width, rect.y + self.v * rect.height)
    }
}

/// Ink color palette for the native viewport Atom Pen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PenColor {
    /// High-contrast crimson ink (`#FF3B30`, default).
    #[default]
    Crimson,
    /// Solar-Gold ink (`#FFB000`).
    Gold,
    /// Electric cyan ink (`#38BDF8`).
    Cyan,
    /// Vivid emerald ink (`#34D399`).
    Emerald,
}

impl PenColor {
    /// Canonical lowercase color name used in protocol JSON and `:pen`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Crimson => "crimson",
            Self::Gold => "gold",
            Self::Cyan => "cyan",
            Self::Emerald => "emerald",
        }
    }

    /// Parses a color name or common alias (`red`, `yellow`, `blue`, `green`).
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "crimson" | "red" => Some(Self::Crimson),
            "gold" | "yellow" | "amber" => Some(Self::Gold),
            "cyan" | "blue" | "sky" => Some(Self::Cyan),
            "emerald" | "green" | "mint" => Some(Self::Emerald),
            _ => None,
        }
    }

    /// Cycles to the next Atom Pen ink color.
    pub const fn next(self) -> Self {
        match self {
            Self::Crimson => Self::Gold,
            Self::Gold => Self::Cyan,
            Self::Cyan => Self::Emerald,
            Self::Emerald => Self::Crimson,
        }
    }

    /// Packed `0x00RRGGBB` sRGB color for presenter HUD overlays.
    pub const fn rgb24(self) -> u32 {
        match self {
            Self::Crimson => 0x00FF_3B30,
            Self::Gold => 0x00FF_B000,
            Self::Cyan => 0x0038_BDF8,
            Self::Emerald => 0x0034_D399,
        }
    }

    /// Linear-ish RGBA color used when burning strokes onto PNG crops.
    pub const fn rgba_f32(self) -> [f32; 4] {
        match self {
            Self::Crimson => [1.0, 0.231, 0.188, 1.0],
            Self::Gold => [1.0, 0.690, 0.0, 1.0],
            Self::Cyan => [0.220, 0.741, 0.973, 1.0],
            Self::Emerald => [0.204, 0.827, 0.600, 1.0],
        }
    }
}

/// Live in-progress Atom Pen stroke while the human drags in Pen mode.
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveStroke {
    /// Active universe branch name when the stroke started, if any.
    pub universe: Option<String>,
    /// Selected ink color.
    pub color: PenColor,
    /// Sampled stroke polyline in output pixel + normalized UV coordinates.
    pub points: Vec<AttentionPoint>,
    /// Host clock timestamp when the stroke began.
    pub started_at: f64,
}

/// Committed non-invasive viewport annotation stroke drawn by a human with the
/// native Atom Pen (`F4`), preserved across window resizes and layout flips.
#[derive(Clone, Debug, PartialEq)]
pub struct StrokeRecord {
    /// Monotonic stroke identifier (`1`, `2`, ...), rendered on its badge.
    pub id: u64,
    /// Universe branch name where the stroke was drawn, if any.
    pub universe: Option<String>,
    /// Ink color of the stroke.
    pub color: PenColor,
    /// Sampled polyline points in output pixels and normalized `[0..1]` UV.
    pub points: Vec<AttentionPoint>,
    /// Bounding-box minimum corner `(min_x, min_y)` / `(min_u, min_v)`.
    pub lo: AttentionPoint,
    /// Bounding-box maximum corner `(max_x, max_y)` / `(max_u, max_v)`.
    pub hi: AttentionPoint,
    /// Bounding-box center used as the default probe/crop anchor.
    pub center: AttentionPoint,
    /// Whether the stroke formed a closed loop/lasso (or single-tap pin).
    pub closed: bool,
    /// Session frame index when committed.
    pub frame: u64,
    /// Host clock timestamp (seconds) when committed.
    pub at: f64,
}

impl StrokeRecord {
    /// Whether this stroke belongs to `universe`.
    ///
    /// Strokes recorded in single-universe mode default to `"main"` so they
    /// stay pinned to `main` after forking into a Multiverse Stage without
    /// bleeding onto other branches.
    pub fn matches_universe(&self, universe: Option<&str>) -> bool {
        match (self.universe.as_deref(), universe) {
            (Some(mine), Some(active)) => mine == active,
            (None, Some("main")) | (None, None) | (Some(_), None) => true,
            (None, Some(_)) => false,
        }
    }
}

/// Most recent click gesture (press + release without exceeding the drag
/// threshold). Preserved even after the window loses focus so the human can
/// click a detail in the viewport and then type a question to the AI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClickRecord {
    /// Where the click landed in output coordinates.
    pub point: AttentionPoint,
    /// Mouse button (`0` left, `1` right, `2` middle).
    pub button: u8,
    /// Host clock timestamp (seconds) when released.
    pub at: f64,
    /// Session frame index when recorded.
    pub frame: u64,
}

/// Live in-progress drag gesture while a mouse button is held.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragState {
    /// Press origin in output coordinates.
    pub start: AttentionPoint,
    /// Current pointer location in output coordinates.
    pub current: AttentionPoint,
    /// Held mouse button (`0` left, `1` right, `2` middle).
    pub button: u8,
    /// Host clock timestamp (seconds) when the drag began.
    pub started_at: f64,
    /// Whether pointer travel has exceeded the click/drag threshold.
    pub moved: bool,
}

/// Completed drag gesture (such as orbiting the camera or sculpting).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragRecord {
    /// Where the drag started in output coordinates.
    pub from: AttentionPoint,
    /// Where the drag ended in output coordinates.
    pub to: AttentionPoint,
    /// Mouse button (`0` left, `1` right, `2` middle).
    pub button: u8,
    /// Host clock timestamp (seconds) when released.
    pub at: f64,
    /// Duration of the drag in seconds.
    pub duration_s: f64,
    /// Session frame index when completed.
    pub frame: u64,
}

/// Most recent scroll-wheel gesture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelRecord {
    /// Scroll delta `[dx, dy]`.
    pub delta: [f32; 2],
    /// Pointer location at the time of scroll.
    pub point: AttentionPoint,
    /// Host clock timestamp (seconds).
    pub at: f64,
    /// Session frame index when recorded.
    pub frame: u64,
}

/// Most recent key press observed in the window.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyRecord {
    /// Key name (`"F6"`, `"Space"`, `"a"`, etc.).
    pub name: String,
    /// Numeric key code when mapped for `key()`.
    pub code: Option<i32>,
    /// Host clock timestamp (seconds).
    pub at: f64,
    /// Session frame index when recorded.
    pub frame: u64,
}

/// Semantic human interaction event captured in [`Attention::events`].
#[derive(Clone, Debug, PartialEq)]
pub enum AttentionEventKind {
    /// Clean pointer click (without dragging).
    Click {
        /// Output pixel and UV location.
        point: AttentionPoint,
        /// Button index (`0` left, `1` right, `2` middle).
        button: u8,
    },
    /// Completed drag gesture.
    Drag {
        /// Start point.
        from: AttentionPoint,
        /// End point.
        to: AttentionPoint,
        /// Button index.
        button: u8,
        /// Duration in seconds.
        duration_s: f64,
    },
    /// Scroll wheel tick (coalesced when consecutive).
    Wheel {
        /// Accumulated wheel delta `[dx, dy]`.
        delta: [f32; 2],
        /// Pointer location.
        point: AttentionPoint,
    },
    /// Key press.
    Key {
        /// Key name.
        name: String,
        /// Mapped key code, if any.
        code: Option<i32>,
    },
    /// F6 node preview changed.
    Preview {
        /// Previewed node name, or `None` for the main scene output.
        node: Option<String>,
    },
    /// F8 time pause toggled.
    Pause {
        /// Whether scene time is paused.
        paused: bool,
    },
    /// Window focus gained or lost.
    Focus {
        /// Whether the window is focused.
        focused: bool,
    },
    /// Committed Atom Pen viewport annotation stroke.
    Stroke {
        /// Monotonic stroke identifier.
        id: u64,
        /// Active universe branch name when drawn, if any.
        universe: Option<String>,
        /// Stroke ink color.
        color: PenColor,
        /// Number of recorded polyline points.
        point_count: usize,
        /// Bounding-box center.
        center: AttentionPoint,
        /// Bounding-box top-left corner.
        lo: AttentionPoint,
        /// Bounding-box bottom-right corner.
        hi: AttentionPoint,
        /// Whether the stroke formed a closed loop or pin.
        closed: bool,
    },
    /// Human `@agent` mention or agent reply appended to world-level shared memory.
    Mention {
        /// Monotonic mention identifier.
        id: u64,
        /// Author role (`human` or `agent`).
        role: MentionRole,
        /// Sender name (`human` or agent identifier).
        sender: String,
        /// Target recipient (`agent`, named agent, or `human`).
        target: String,
        /// Natural-language message text.
        text: String,
        /// Attached Atom Pen stroke identifiers, if any.
        stroke_ids: Vec<u64>,
        /// Selected Node Graph node identifier at mention time, if any.
        selected_node: Option<String>,
        /// Mention id this message replies to, if any.
        reply_to: Option<u64>,
    },
    /// Lifecycle status transition on an existing `@agent` mention.
    MentionStatus {
        /// Mention identifier whose status changed.
        id: u64,
        /// Updated lifecycle status.
        status: MentionStatus,
        /// Agent name reporting the transition, if provided.
        agent: Option<String>,
    },
}

/// Author role of a shared-memory `@agent` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MentionRole {
    /// Prompt authored by the human inside Player `SESSION`.
    Human,
    /// Reply authored by a connected AI partner over the Creation Protocol.
    Agent,
}

impl MentionRole {
    /// Canonical lowercase role label used in protocol JSON.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Agent => "agent",
        }
    }
}

/// Lifecycle state of a human `@agent` mention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MentionStatus {
    /// Queued in world memory, waiting for an AI partner to pick it up.
    Pending,
    /// Claimed by an AI partner that is actively evolving/inspecting the scene.
    Working,
    /// Completed cleanly by an AI partner.
    Done,
    /// Ended with an error or could not satisfy verification gates.
    Failed,
    /// Interrupted by the human (or superseded by a newer `@agent` prompt).
    Cancelled,
}

impl MentionStatus {
    /// Canonical lowercase status label used in protocol JSON and `SESSION` badges.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Working => "working",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    /// Parses a protocol `intent_status` value (`working`, `done`, `failed`, `cancelled`, or `pending`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pending" => Some(Self::Pending),
            "working" => Some(Self::Working),
            "done" => Some(Self::Done),
            "failed" => Some(Self::Failed),
            "cancelled" | "canceled" => Some(Self::Cancelled),
            _ => None,
        }
    }
}

/// One human `@agent` prompt or AI reply stored in world-level shared memory so
/// any connected or newly attached AI partner inherits recent creative intent.
#[derive(Clone, Debug, PartialEq)]
pub struct MentionRecord {
    /// Monotonic mention identifier (`1`, `2`, ...).
    pub id: u64,
    /// Attention sequence number emitted when this record was created.
    pub seq: u64,
    /// Author role (`human` or `agent`).
    pub role: MentionRole,
    /// Sender name (`"human"` or the replying agent's name).
    pub sender: String,
    /// Target recipient (`"agent"`, a named agent like `"gemini"`, or `"human"`).
    pub target: String,
    /// UTF-8 message body.
    pub text: String,
    /// Current lifecycle status.
    pub status: MentionStatus,
    /// Parent human mention id when this entry is an AI reply.
    pub reply_to: Option<u64>,
    /// Agent name that claimed or completed this mention, if any.
    pub claimed_by: Option<String>,
    /// Ephemeral live progress / streaming status text while `status == Working`.
    pub progress: Option<String>,
    /// Atom Pen stroke ids attached to this mention.
    pub stroke_ids: Vec<u64>,
    /// Graph node selected in the Studio Inspector when this mention was sent.
    pub selected_node: Option<String>,
    /// Active F6 preview node when this mention was sent, if any.
    pub preview_node: Option<String>,
    /// Active Multiverse branch when this mention was sent, if any.
    pub universe: Option<String>,
    /// Session frame index when created.
    pub frame: u64,
    /// Host clock timestamp (seconds) when created.
    pub at: f64,
    /// Host clock timestamp (seconds) of the latest status update.
    pub updated_at: f64,
}

impl MentionRecord {
    /// Whether this pending human mention is routed to `agent` (`None` matches any).
    pub fn matches_agent(&self, agent: Option<&str>) -> bool {
        if self.role != MentionRole::Human || self.status != MentionStatus::Pending {
            return false;
        }
        if self.target == "agent" || self.target == "all" {
            return true;
        }
        match agent {
            Some(name) => self.target.eq_ignore_ascii_case(name.trim()),
            None => true,
        }
    }
}

/// Live presence record for an AI partner heartbeating via `attention({ agent })`.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentPresence {
    /// Normalized agent identifier (e.g. `"gemini"`, `"claude"`, `"codex"`).
    pub name: String,
    /// Host clock timestamp (seconds) of the latest `attention` heartbeat.
    pub last_seen: f64,
    /// Mention id currently marked `working` by this agent, if any.
    pub active_intent: Option<u64>,
    /// Latest live progress line reported by this agent while working, if any.
    pub progress: Option<String>,
}

/// Normalizes an `@agent` target or agent identifier to a clean lowercase token.
pub fn normalize_agent_name(raw: &str) -> String {
    let trimmed = raw.trim().trim_start_matches('@').trim();
    let mut out = String::new();
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
            if out.len() >= 24 {
                break;
            }
        }
    }
    if out.is_empty() {
        "agent".to_owned()
    } else {
        out
    }
}

/// Extracts explicit Atom Pen stroke references (`#1`, `#2`, ...) from text
/// without mistaking hex color codes (`#FF8800`) for stroke ids.
pub fn extract_stroke_refs(text: &str) -> Vec<u64> {
    let mut ids = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            let next_ok = j >= bytes.len() || !bytes[j].is_ascii_alphanumeric();
            if prev_ok
                && j > i + 1
                && j - (i + 1) <= 4
                && next_ok
                && let Ok(id) = text[i + 1..j].parse::<u64>()
                && id > 0
                && !ids.contains(&id)
            {
                ids.push(id);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    ids
}

/// One timestamped, sequence-numbered human interaction event.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionEvent {
    /// Monotonically increasing event sequence number (starting at `1`).
    pub seq: u64,
    /// Host clock timestamp (seconds).
    pub at: f64,
    /// Session frame index when captured.
    pub frame: u64,
    /// Event payload.
    pub kind: AttentionEventKind,
}

/// Visual co-creation attention marker placed by an AI (or tool) onto the
/// viewport overlay without modifying the scene's own output pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct AiMark {
    /// Target location in output pixel / UV coordinates.
    pub point: AttentionPoint,
    /// Optional short label rendered beside the reticle.
    pub label: Option<String>,
    /// Host clock timestamp when placed.
    pub created_at: f64,
    /// Host clock timestamp when the mark expires (`None` = persistent).
    pub expires_at: Option<f64>,
}

/// Rendered screen-space geometry of an active [`AiMark`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActiveMark {
    /// Center X in physical window pixels.
    pub x: f32,
    /// Center Y in physical window pixels.
    pub y: f32,
    /// Outer ring radius in physical window pixels.
    pub radius: f32,
    /// Effective opacity in `0.0..=1.0`.
    pub alpha: f32,
}

/// Passive human interaction state and active AI reticle owned by [`super::Play`].
#[derive(Clone, Debug)]
pub struct Attention {
    focused: bool,
    pointer_mode: &'static str,
    window: [f32; 2],
    scale: f32,
    output_size: (u32, u32),
    pointer: AttentionPoint,
    pointer_moved_at: f64,
    dragging: Option<DragState>,
    last_click: Option<ClickRecord>,
    last_drag: Option<DragRecord>,
    last_wheel: Option<WheelRecord>,
    last_key: Option<KeyRecord>,
    last_activity_at: Option<f64>,
    seq: u64,
    events: VecDeque<AttentionEvent>,
    mark: Option<AiMark>,
    pen_active: bool,
    pen_color: PenColor,
    active_stroke: Option<ActiveStroke>,
    strokes: Vec<StrokeRecord>,
    next_stroke_id: u64,
    pen_revision: u64,
    selected_node: Option<String>,
    mentions: VecDeque<MentionRecord>,
    next_mention_id: u64,
    mentions_revision: u64,
    agents: Vec<AgentPresence>,
    frame: u64,
}

impl Default for Attention {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl Attention {
    /// Creates a fresh attention tracker initialized at host clock `now`.
    pub fn new(now: f64) -> Self {
        Self {
            focused: true,
            pointer_mode: "free",
            window: [0.0, 0.0],
            scale: 1.0,
            output_size: (0, 0),
            pointer: AttentionPoint::default(),
            pointer_moved_at: now,
            dragging: None,
            last_click: None,
            last_drag: None,
            last_wheel: None,
            last_key: None,
            last_activity_at: None,
            seq: 0,
            events: VecDeque::with_capacity(MAX_ATTENTION_EVENTS),
            mark: None,
            pen_active: false,
            pen_color: PenColor::Crimson,
            active_stroke: None,
            strokes: Vec::new(),
            next_stroke_id: 1,
            pen_revision: 0,
            selected_node: None,
            mentions: VecDeque::with_capacity(MAX_MENTIONS),
            next_mention_id: 1,
            mentions_revision: 0,
            agents: Vec::new(),
            frame: 0,
        }
    }

    /// Updates the current frame index and physical window geometry.
    pub fn sync_frame(
        &mut self,
        frame: u64,
        window: [f32; 2],
        scale: f32,
        output_size: (u32, u32),
    ) {
        self.frame = frame;
        self.window = window;
        self.scale = scale.max(1.0);
        if output_size.0 > 0 && output_size.1 > 0 {
            self.output_size = output_size;
        }
    }

    /// Sets the active pointer capture mode label (`"free"`, `"hold"`, `"lock"`).
    pub fn set_pointer_mode(&mut self, mode: &'static str) {
        self.pointer_mode = mode;
    }

    /// Records a window focus change.
    pub fn on_focus(&mut self, focused: bool, now: f64) {
        if self.focused == focused {
            return;
        }
        self.focused = focused;
        if !focused {
            self.dragging = None;
        }
        self.push_event(now, AttentionEventKind::Focus { focused });
    }

    /// Records a pointer move in mapped output coordinates.
    pub fn on_pointer(&mut self, point: AttentionPoint, now: f64) {
        let dx = point.x - self.pointer.x;
        let dy = point.y - self.pointer.y;
        if dx * dx + dy * dy >= 0.25 || point.inside != self.pointer.inside {
            self.pointer_moved_at = now;
            self.last_activity_at = Some(now);
        }
        self.pointer = point;
        if let Some(drag) = &mut self.dragging {
            drag.current = point;
            let sdx = point.x - drag.start.x;
            let sdy = point.y - drag.start.y;
            if sdx * sdx + sdy * sdy >= DRAG_THRESHOLD_SQ {
                drag.moved = true;
            }
        }
    }

    /// Records a mouse button press or release.
    pub fn on_button(&mut self, button: u8, down: bool, point: AttentionPoint, now: f64) {
        self.pointer = point;
        self.last_activity_at = Some(now);
        if down {
            self.dragging = Some(DragState {
                start: point,
                current: point,
                button,
                started_at: now,
                moved: false,
            });
            return;
        }
        let Some(drag) = self.dragging.take() else {
            return;
        };
        if drag.button != button {
            return;
        }
        let sdx = point.x - drag.start.x;
        let sdy = point.y - drag.start.y;
        let is_drag = drag.moved || (sdx * sdx + sdy * sdy >= DRAG_THRESHOLD_SQ);
        if is_drag {
            let duration_s = (now - drag.started_at).max(0.0);
            self.last_drag = Some(DragRecord {
                from: drag.start,
                to: point,
                button,
                at: now,
                duration_s,
                frame: self.frame,
            });
            self.push_event(
                now,
                AttentionEventKind::Drag {
                    from: drag.start,
                    to: point,
                    button,
                    duration_s,
                },
            );
        } else {
            self.last_click = Some(ClickRecord {
                point,
                button,
                at: now,
                frame: self.frame,
            });
            self.push_event(now, AttentionEventKind::Click { point, button });
        }
    }

    /// Records a scroll-wheel impulse (coalescing rapid consecutive scroll events).
    pub fn on_wheel(&mut self, dx: f32, dy: f32, now: f64) {
        if dx == 0.0 && dy == 0.0 {
            return;
        }
        self.last_activity_at = Some(now);
        let point = self.pointer;
        self.last_wheel = Some(WheelRecord {
            delta: [dx, dy],
            point,
            at: now,
            frame: self.frame,
        });
        if let Some(last) = self.events.back_mut()
            && now - last.at <= 0.25
            && let AttentionEventKind::Wheel { delta, point: pt } = &mut last.kind
        {
            delta[0] += dx;
            delta[1] += dy;
            *pt = point;
            last.at = now;
            last.frame = self.frame;
            return;
        }
        self.push_event(
            now,
            AttentionEventKind::Wheel {
                delta: [dx, dy],
                point,
            },
        );
    }

    /// Records a key press.
    pub fn on_key(&mut self, name: &str, code: Option<i32>, now: f64) {
        self.last_activity_at = Some(now);
        self.last_key = Some(KeyRecord {
            name: name.to_owned(),
            code,
            at: now,
            frame: self.frame,
        });
        self.push_event(
            now,
            AttentionEventKind::Key {
                name: name.to_owned(),
                code,
            },
        );
    }

    /// Records an F6 preview node switch.
    pub fn on_preview(&mut self, node: Option<String>, now: f64) {
        self.last_activity_at = Some(now);
        self.push_event(now, AttentionEventKind::Preview { node });
    }

    /// Records an F8 / protocol pause state change.
    pub fn on_pause(&mut self, paused: bool, now: f64) {
        self.last_activity_at = Some(now);
        self.push_event(now, AttentionEventKind::Pause { paused });
    }

    /// Places a visual AI attention mark at `point` with an optional short
    /// label and lifetime (`ttl_s`: `Some(0.0)` = persistent, `None` =
    /// [`DEFAULT_MARK_TTL_S`]).
    pub fn set_mark(
        &mut self,
        point: AttentionPoint,
        label: Option<String>,
        ttl_s: Option<f64>,
        now: f64,
    ) {
        let label = label
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(|s| s.chars().take(40).collect());
        let expires_at = match ttl_s {
            Some(t) if t <= 0.0 => None,
            Some(t) => Some(now + t.clamp(0.5, MAX_MARK_TTL_S)),
            None => Some(now + DEFAULT_MARK_TTL_S),
        };
        self.mark = Some(AiMark {
            point,
            label,
            created_at: now,
            expires_at,
        });
    }

    /// Removes any active AI attention mark.
    pub fn clear_mark(&mut self) {
        self.mark = None;
    }

    /// Whether the native Atom Pen annotation mode (`F4`) is armed.
    pub fn pen_active(&self) -> bool {
        self.pen_active
    }

    /// Arms or disarms the native Atom Pen mode. Disarming while a stroke is
    /// in flight commits that stroke cleanly at `now`.
    pub fn set_pen_active(&mut self, active: bool, now: f64) {
        if self.pen_active == active {
            return;
        }
        if !active && self.active_stroke.is_some() {
            let _ = self.pen_end(now);
        }
        self.pen_active = active;
        self.pen_revision = self.pen_revision.wrapping_add(1);
    }

    /// Selected Atom Pen ink color.
    pub fn pen_color(&self) -> PenColor {
        self.pen_color
    }

    /// Sets the Atom Pen ink color.
    pub fn set_pen_color(&mut self, color: PenColor) {
        if self.pen_color != color {
            self.pen_color = color;
            self.pen_revision = self.pen_revision.wrapping_add(1);
        }
    }

    /// Cycles to the next Atom Pen ink color and returns it.
    pub fn cycle_pen_color(&mut self) -> PenColor {
        self.pen_color = self.pen_color.next();
        self.pen_revision = self.pen_revision.wrapping_add(1);
        self.pen_color
    }

    /// Monotonic revision bumped whenever Atom Pen state or strokes change.
    pub fn pen_revision(&self) -> u64 {
        self.pen_revision
    }

    /// Starts a new live Atom Pen stroke at `point` on `universe`.
    pub fn pen_begin(&mut self, point: AttentionPoint, universe: Option<String>, now: f64) {
        self.pointer = point;
        self.last_activity_at = Some(now);
        self.active_stroke = Some(ActiveStroke {
            universe,
            color: self.pen_color,
            points: vec![point],
            started_at: now,
        });
        self.pen_revision = self.pen_revision.wrapping_add(1);
    }

    /// Appends a sample to the live Atom Pen stroke when past the sample distance.
    pub fn pen_move(&mut self, point: AttentionPoint, now: f64) {
        self.pointer = point;
        self.last_activity_at = Some(now);
        let Some(stroke) = &mut self.active_stroke else {
            return;
        };
        if stroke.points.len() >= MAX_STROKE_POINTS {
            return;
        }
        let far_enough = match stroke.points.last() {
            None => true,
            Some(prev) => {
                let dx = point.x - prev.x;
                let dy = point.y - prev.y;
                let du = point.u - prev.u;
                let dv = point.v - prev.v;
                dx * dx + dy * dy >= STROKE_SAMPLE_DIST_SQ || du * du + dv * dv >= 1.5e-5
            }
        };
        if far_enough {
            stroke.points.push(point);
            self.pen_revision = self.pen_revision.wrapping_add(1);
        }
    }

    /// Commits the live Atom Pen stroke, computing its bounding box, center,
    /// and automatic loop-closure flag, and emits an `AttentionEventKind::Stroke`.
    pub fn pen_end(&mut self, now: f64) -> Option<&StrokeRecord> {
        let active = self.active_stroke.take()?;
        if active.points.is_empty() {
            self.pen_revision = self.pen_revision.wrapping_add(1);
            return None;
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut min_u = f32::INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for pt in &active.points {
            min_x = min_x.min(pt.x);
            min_y = min_y.min(pt.y);
            max_x = max_x.max(pt.x);
            max_y = max_y.max(pt.y);
            min_u = min_u.min(pt.u);
            min_v = min_v.min(pt.v);
            max_u = max_u.max(pt.u);
            max_v = max_v.max(pt.v);
        }
        let lo = AttentionPoint {
            x: min_x,
            y: min_y,
            u: min_u,
            v: min_v,
            inside: true,
        };
        let hi = AttentionPoint {
            x: max_x,
            y: max_y,
            u: max_u,
            v: max_v,
            inside: true,
        };
        let center = AttentionPoint {
            x: (min_x + max_x) * 0.5,
            y: (min_y + max_y) * 0.5,
            u: ((min_u + max_u) * 0.5).clamp(0.0, 1.0),
            v: ((min_v + max_v) * 0.5).clamp(0.0, 1.0),
            inside: true,
        };
        let closed = if active.points.len() == 1 {
            true
        } else if active.points.len() >= 6 {
            let mut perimeter = 0.0f32;
            for w in active.points.windows(2) {
                perimeter += (w[1].x - w[0].x).hypot(w[1].y - w[0].y);
            }
            let first = active.points[0];
            let last = *active.points.last().unwrap_or(&first);
            let gap = (last.x - first.x).hypot(last.y - first.y);
            let diag = (max_x - min_x).hypot(max_y - min_y);
            diag >= 12.0 && (gap <= (perimeter * 0.24).max(20.0) || gap <= diag * 0.42)
        } else {
            false
        };
        let id = self.next_stroke_id;
        self.next_stroke_id += 1;
        let record = StrokeRecord {
            id,
            universe: active.universe.clone(),
            color: active.color,
            points: active.points,
            lo,
            hi,
            center,
            closed,
            frame: self.frame,
            at: now,
        };
        if self.strokes.len() == MAX_STROKES {
            self.strokes.remove(0);
        }
        self.strokes.push(record);
        self.last_activity_at = Some(now);
        self.pen_revision = self.pen_revision.wrapping_add(1);
        let pushed = self.strokes.last()?;
        let kind = AttentionEventKind::Stroke {
            id: pushed.id,
            universe: pushed.universe.clone(),
            color: pushed.color,
            point_count: pushed.points.len(),
            center: pushed.center,
            lo: pushed.lo,
            hi: pushed.hi,
            closed: pushed.closed,
        };
        self.push_event(now, kind);
        self.strokes.last()
    }

    /// Removes the most recent committed stroke on `universe` (or overall when
    /// `universe` is `None`). Returns whether a stroke was removed.
    pub fn pen_undo(&mut self, universe: Option<&str>) -> bool {
        let idx = match universe {
            Some(u) => self
                .strokes
                .iter()
                .rposition(|s| s.matches_universe(Some(u))),
            None => self.strokes.len().checked_sub(1),
        };
        if let Some(i) = idx {
            self.strokes.remove(i);
            self.pen_revision = self.pen_revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Clears committed strokes on `universe` (or all universes when `None`),
    /// returning the number of strokes removed.
    pub fn pen_clear(&mut self, universe: Option<&str>) -> usize {
        let before = self.strokes.len();
        match universe {
            Some(u) => self.strokes.retain(|s| !s.matches_universe(Some(u))),
            None => self.strokes.clear(),
        }
        let had_active = match (&self.active_stroke, universe) {
            (Some(a), Some(u)) => a.universe.as_deref() == Some(u) || a.universe.is_none(),
            (Some(_), None) => true,
            (None, _) => false,
        };
        if had_active {
            self.active_stroke = None;
        }
        let removed = before.saturating_sub(self.strokes.len());
        if removed > 0 || had_active {
            self.pen_revision = self.pen_revision.wrapping_add(1);
        }
        removed
    }

    /// Live in-progress stroke while the human is dragging, if any.
    pub fn active_stroke(&self) -> Option<&ActiveStroke> {
        self.active_stroke.as_ref()
    }

    /// All committed Atom Pen strokes in chronological order.
    pub fn strokes(&self) -> &[StrokeRecord] {
        &self.strokes
    }

    /// Looks up a committed Atom Pen stroke by its monotonic `id`.
    pub fn stroke_by_id(&self, id: u64) -> Option<&StrokeRecord> {
        self.strokes.iter().find(|s| s.id == id)
    }

    /// Most recent committed Atom Pen stroke matching `universe` (or overall
    /// when `universe` is `None`).
    pub fn latest_stroke(&self, universe: Option<&str>) -> Option<&StrokeRecord> {
        self.strokes
            .iter()
            .rev()
            .find(|s| s.matches_universe(universe))
    }

    /// Whether there are any committed or in-progress strokes for `universe`.
    pub fn has_strokes_for(&self, universe: Option<&str>) -> bool {
        if self.strokes.iter().any(|s| s.matches_universe(universe)) {
            return true;
        }
        match (&self.active_stroke, universe) {
            (Some(a), Some(u)) => a.universe.as_deref() == Some(u) || a.universe.is_none(),
            (Some(_), None) => true,
            (None, _) => false,
        }
    }

    /// Drops an expired mark at host clock `now`; returns whether a mark
    /// remains active.
    pub fn expire_mark(&mut self, now: f64) -> bool {
        if let Some(mark) = &self.mark
            && let Some(end) = mark.expires_at
            && now >= end
        {
            self.mark = None;
        }
        self.mark.is_some()
    }

    /// Computes the live screen-space reticle geometry for `placement` and
    /// `output_size` at host clock `now`, or `None` when no mark is active.
    pub fn active_mark(
        &self,
        placement: &Placement,
        output_size: (u32, u32),
        now: f64,
    ) -> Option<ActiveMark> {
        self.active_mark_rect(&PlacedRect::from(*placement), output_size, now)
    }

    /// Computes the live screen-space reticle geometry for signed `rect`
    /// (supporting Backdrop pan/zoom) and `output_size` at host clock `now`.
    pub fn active_mark_rect(
        &self,
        rect: &PlacedRect,
        output_size: (u32, u32),
        now: f64,
    ) -> Option<ActiveMark> {
        let mark = self.mark.as_ref()?;
        if let Some(end) = mark.expires_at
            && now >= end
        {
            return None;
        }
        if rect.width <= 0.0 || rect.height <= 0.0 {
            return None;
        }
        let w = output_size.0.max(1) as f32;
        let h = output_size.1.max(1) as f32;
        let x = rect.x + (mark.point.x + 0.5) * rect.width / w;
        let y = rect.y + (mark.point.y + 0.5) * rect.height / h;
        let age = (now - mark.created_at).max(0.0);
        let fade_in = (age / 0.14).clamp(0.0, 1.0);
        let fade_out = match mark.expires_at {
            Some(end) => ((end - now) / MARK_FADE_S).clamp(0.0, 1.0),
            None => 1.0,
        };
        let pulse = 0.90 + 0.10 * ((age * 5.2).sin() as f32);
        let alpha = (fade_in * fade_out) as f32 * pulse;
        let radius = (18.0 * self.scale) * (1.0 + 0.08 * (1.0 - fade_in as f32));
        Some(ActiveMark {
            x,
            y,
            radius,
            alpha: alpha.clamp(0.0, 1.0),
        })
    }

    /// Whether the window is currently focused.
    pub fn focused(&self) -> bool {
        self.focused
    }

    /// Active pointer capture mode (`"free"`, `"hold"`, or `"lock"`).
    pub fn pointer_mode(&self) -> &'static str {
        self.pointer_mode
    }

    /// Physical window dimensions `[w, h]`.
    pub fn window(&self) -> [f32; 2] {
        self.window
    }

    /// Display scale factor.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Output image size `(width, height)`.
    pub fn output_size(&self) -> (u32, u32) {
        self.output_size
    }

    /// Current pointer location in output coordinates.
    pub fn pointer(&self) -> AttentionPoint {
        self.pointer
    }

    /// Seconds the pointer has dwelled near its current location.
    pub fn dwell_s(&self, now: f64) -> f64 {
        (now - self.pointer_moved_at).max(0.0)
    }

    /// Seconds since the last human interaction (`None` if none observed yet).
    pub fn active_age_s(&self, now: f64) -> Option<f64> {
        self.last_activity_at.map(|t| (now - t).max(0.0))
    }

    /// Current active drag gesture, if a button is held.
    pub fn dragging(&self) -> Option<&DragState> {
        self.dragging.as_ref()
    }

    /// Most recent clean click gesture.
    pub fn last_click(&self) -> Option<&ClickRecord> {
        self.last_click.as_ref()
    }

    /// Most recent completed drag gesture.
    pub fn last_drag(&self) -> Option<&DragRecord> {
        self.last_drag.as_ref()
    }

    /// Most recent scroll-wheel gesture.
    pub fn last_wheel(&self) -> Option<&WheelRecord> {
        self.last_wheel.as_ref()
    }

    /// Most recent key press.
    pub fn last_key(&self) -> Option<&KeyRecord> {
        self.last_key.as_ref()
    }

    /// Active AI attention mark (if any and not expired at `now`).
    pub fn mark(&self, now: f64) -> Option<&AiMark> {
        let mark = self.mark.as_ref()?;
        if let Some(end) = mark.expires_at
            && now >= end
        {
            return None;
        }
        Some(mark)
    }

    /// Latest monotonic event sequence number (`0` when no events occurred).
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Currently selected Node Graph node identifier mirrored from Player UI.
    pub fn selected_node(&self) -> Option<&str> {
        self.selected_node.as_deref()
    }

    /// Mirrors the Studio Inspector `GRAPH` tab's selected node into shared attention.
    pub fn set_selected_node(&mut self, node: Option<String>) {
        if self.selected_node != node {
            self.selected_node = node;
        }
    }

    /// Monotonic revision bumped whenever mentions, mention statuses, or online
    /// agent presence changes.
    pub fn mentions_revision(&self) -> u64 {
        self.mentions_revision
    }

    /// World-level shared `@agent` conversation memory (oldest first).
    pub fn mentions(&self) -> &VecDeque<MentionRecord> {
        &self.mentions
    }

    /// Looks up a shared-memory mention by its monotonic `id`.
    pub fn mention_by_id(&self, id: u64) -> Option<&MentionRecord> {
        self.mentions.iter().find(|m| m.id == id)
    }

    /// Human `@agent` mentions currently waiting (`status == Pending`).
    pub fn pending_mentions(&self) -> Vec<&MentionRecord> {
        self.mentions
            .iter()
            .filter(|m| m.role == MentionRole::Human && m.status == MentionStatus::Pending)
            .collect()
    }

    /// Whether there is a pending human mention matching `agent` whose `seq`
    /// exceeds `since` (or any pending mention when `since == 0`).
    pub fn has_pending_mention_for(&self, agent: Option<&str>, since: u64) -> bool {
        self.mentions
            .iter()
            .any(|m| m.matches_agent(agent) && (since == 0 || m.seq > since))
    }

    /// Whether any human `@agent` mention is currently `Pending` or `Working`.
    pub fn has_active_mentions(&self) -> bool {
        self.mentions.iter().any(|m| {
            m.role == MentionRole::Human
                && matches!(m.status, MentionStatus::Pending | MentionStatus::Working)
        })
    }

    /// Cancels active (`Pending` or `Working`) human `@agent` mentions across
    /// all universes, either all of them (`target_filter == None`) or those
    /// overlapping `target_filter`.
    ///
    /// Emits `MentionStatus::Cancelled` events so waiting `watch_ms` listeners
    /// wake immediately and abort in-flight model or CLI calls.
    pub fn cancel_active_mentions(&mut self, target_filter: Option<&str>, now: f64) -> Vec<u64> {
        self.cancel_active_mentions_in_universe(target_filter, None, now)
    }

    /// Cancels active (`Pending` or `Working`) human `@agent` mentions filtered
    /// by optional `target_filter` and optional `universe_filter` (so a new
    /// `@agent` prompt on universe `B` never interrupts an in-flight turn on
    /// universe `A`).
    pub fn cancel_active_mentions_in_universe(
        &mut self,
        target_filter: Option<&str>,
        universe_filter: Option<&str>,
        now: f64,
    ) -> Vec<u64> {
        let filter = target_filter.map(normalize_agent_name);
        let u_filter = universe_filter.map(str::trim).filter(|s| !s.is_empty());
        let mut cancelled_ids = Vec::new();
        for m in &mut self.mentions {
            if m.role != MentionRole::Human
                || !matches!(m.status, MentionStatus::Pending | MentionStatus::Working)
            {
                continue;
            }
            if let Some(uf) = u_filter {
                let mu = m.universe.as_deref().unwrap_or("main");
                if !mu.eq_ignore_ascii_case(uf) {
                    continue;
                }
            }
            let matches = match filter.as_deref() {
                None => true,
                Some("agent") | Some("all") => true,
                Some(f) => {
                    m.target == "agent"
                        || m.target == "all"
                        || m.target.eq_ignore_ascii_case(f)
                        || m.claimed_by
                            .as_deref()
                            .is_some_and(|c| c.eq_ignore_ascii_case(f))
                }
            };
            if matches {
                m.status = MentionStatus::Cancelled;
                m.progress = None;
                m.updated_at = now;
                cancelled_ids.push(m.id);
            }
        }
        if !cancelled_ids.is_empty() {
            for pres in &mut self.agents {
                if pres
                    .active_intent
                    .is_some_and(|aid| cancelled_ids.contains(&aid))
                {
                    let next_active = self.mentions.iter().rev().find(|m| {
                        m.role == MentionRole::Human
                            && m.status == MentionStatus::Working
                            && m.claimed_by
                                .as_deref()
                                .is_some_and(|c| c.eq_ignore_ascii_case(&pres.name))
                    });
                    pres.active_intent = next_active.map(|m| m.id);
                    pres.progress = next_active
                        .and_then(|m| m.progress.as_deref())
                        .and_then(|p| {
                            p.lines()
                                .map(str::trim)
                                .find(|l| !l.is_empty())
                                .map(|l| l.chars().take(120).collect())
                        });
                }
            }
            for &id in &cancelled_ids {
                self.push_event(
                    now,
                    AttentionEventKind::MentionStatus {
                        id,
                        status: MentionStatus::Cancelled,
                        agent: None,
                    },
                );
            }
            self.mentions_revision = self.mentions_revision.wrapping_add(1);
        }
        cancelled_ids
    }

    /// Cancels any active mentions on dropped universe `branch` and advances
    /// [`Self::seq`] so waiting `watch_ms` agent workers wake immediately and
    /// reclaim any per-universe child processes or cached sessions.
    pub fn note_universe_dropped(&mut self, branch: &str, now: f64) -> Vec<u64> {
        let cancelled = self.cancel_active_mentions_in_universe(None, Some(branch), now);
        if cancelled.is_empty() {
            self.seq += 1;
            self.last_activity_at = Some(now);
        }
        cancelled
    }

    /// Records a new human `@agent` mention into world-level shared memory and
    /// advances [`Self::seq`] so any waiting `watch_ms` listener wakes immediately.
    #[allow(clippy::too_many_arguments)]
    pub fn push_human_mention(
        &mut self,
        target: &str,
        text: &str,
        stroke_ids: Vec<u64>,
        selected_node: Option<String>,
        preview_node: Option<String>,
        universe: Option<String>,
        now: f64,
    ) -> MentionRecord {
        let target = normalize_agent_name(target);
        let text: String = text.trim().chars().take(MAX_MENTION_CHARS).collect();
        let id = self.next_mention_id;
        self.next_mention_id += 1;
        self.last_activity_at = Some(now);
        self.push_event(
            now,
            AttentionEventKind::Mention {
                id,
                role: MentionRole::Human,
                sender: "human".to_owned(),
                target: target.clone(),
                text: text.clone(),
                stroke_ids: stroke_ids.clone(),
                selected_node: selected_node.clone(),
                reply_to: None,
            },
        );
        let record = MentionRecord {
            id,
            seq: self.seq,
            role: MentionRole::Human,
            sender: "human".to_owned(),
            target,
            text,
            status: MentionStatus::Pending,
            reply_to: None,
            claimed_by: None,
            progress: None,
            stroke_ids,
            selected_node,
            preview_node,
            universe,
            frame: self.frame,
            at: now,
            updated_at: now,
        };
        if self.mentions.len() == MAX_MENTIONS {
            self.mentions.pop_front();
        }
        self.mentions.push_back(record.clone());
        self.mentions_revision = self.mentions_revision.wrapping_add(1);
        record
    }

    /// Registers or refreshes a connected AI partner's presence heartbeat.
    pub fn heartbeat_agent(&mut self, raw_name: &str, now: f64) {
        let trimmed = raw_name.trim().trim_start_matches('@').trim();
        if trimmed.is_empty() {
            return;
        }
        let name = normalize_agent_name(trimmed);
        let stale_cutoff = now - AGENT_ONLINE_TTL_S * 5.0;
        let prev_len = self.agents.len();
        self.agents.retain(|a| a.last_seen >= stale_cutoff);
        let mut changed = self.agents.len() != prev_len;
        if let Some(existing) = self.agents.iter_mut().find(|a| a.name == name) {
            if now - existing.last_seen > AGENT_ONLINE_TTL_S {
                changed = true;
            }
            existing.last_seen = now;
        } else {
            self.agents.push(AgentPresence {
                name,
                last_seen: now,
                active_intent: None,
                progress: None,
            });
            changed = true;
        }
        if changed {
            self.mentions_revision = self.mentions_revision.wrapping_add(1);
        }
    }

    /// Updates a human mention's lifecycle status, ephemeral live progress line,
    /// and/or appends an agent reply into shared memory, waking observers via [`Self::seq`].
    #[allow(clippy::too_many_arguments)]
    pub fn update_mention(
        &mut self,
        intent_id: Option<u64>,
        status: Option<MentionStatus>,
        agent: Option<&str>,
        progress: Option<&str>,
        reply: Option<&str>,
        now: f64,
    ) -> Result<(Option<MentionRecord>, Option<MentionRecord>), String> {
        let agent_name = agent
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(normalize_agent_name);
        if let Some(ref name) = agent_name {
            self.heartbeat_agent(name, now);
        }
        let progress_clean = progress
            .map(|s| {
                let normalized = s.replace("\r\n", "\n").replace('\r', "\n");
                let trimmed = normalized.trim();
                let count = trimmed.chars().count();
                if count <= MAX_PROGRESS_CHARS {
                    trimmed.to_owned()
                } else {
                    trimmed
                        .chars()
                        .skip(count - MAX_PROGRESS_CHARS)
                        .collect::<String>()
                }
            })
            .filter(|s| !s.is_empty());
        let progress_headline = progress_clean.as_deref().and_then(|p| {
            p.lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .map(|l| l.chars().take(120).collect::<String>())
        });
        let reply_clean = reply
            .map(|s| s.trim().chars().take(MAX_MENTION_CHARS).collect::<String>())
            .filter(|s| !s.is_empty());

        let effective_status = match (status, reply_clean.is_some(), progress_clean.is_some()) {
            (Some(st), _, _) => Some(st),
            (None, true, _) if intent_id.is_some() => Some(MentionStatus::Done),
            (None, false, true) if intent_id.is_some() => Some(MentionStatus::Working),
            (None, _, _) => None,
        };

        let mut updated_intent = None;
        if let Some(id) = intent_id {
            let Some(slot) = self.mentions.iter_mut().find(|m| m.id == id) else {
                return Err(format!("no @agent mention with id {id}"));
            };
            // Once a human mention has been cancelled, ignore any late stale
            // progress updates, status transitions, or replies from the
            // interrupted turn so the UI and world memory stay clean.
            if slot.status == MentionStatus::Cancelled {
                let snapshot = slot.clone();
                if let Some(ref name) = agent_name
                    && let Some(pres) = self.agents.iter_mut().find(|a| a.name == *name)
                    && pres.active_intent == Some(id)
                {
                    pres.active_intent = None;
                    pres.progress = None;
                    self.mentions_revision = self.mentions_revision.wrapping_add(1);
                }
                return Ok((Some(snapshot), None));
            }
            // Prevent a second different agent from stealing an already-claimed
            // `Working` mention when racing on a broadcast `@agent` prompt.
            if effective_status == Some(MentionStatus::Working)
                && slot.status == MentionStatus::Working
                && let (Some(owner), Some(caller)) =
                    (slot.claimed_by.as_deref(), agent_name.as_deref())
                && !owner.eq_ignore_ascii_case(caller)
            {
                return Ok((Some(slot.clone()), None));
            }
            let prev_status = slot.status;
            if let Some(st) = effective_status {
                slot.status = st;
                slot.updated_at = now;
                if matches!(
                    st,
                    MentionStatus::Done | MentionStatus::Failed | MentionStatus::Cancelled
                ) {
                    slot.progress = None;
                }
            }
            if let Some(ref prog) = progress_clean
                && slot.status == MentionStatus::Working
            {
                slot.progress = Some(prog.clone());
                slot.updated_at = now;
            }
            if let Some(ref name) = agent_name {
                slot.claimed_by = Some(name.clone());
            }
            updated_intent = Some(slot.clone());
            if let Some(st) = effective_status {
                if st != prev_status {
                    self.push_event(
                        now,
                        AttentionEventKind::MentionStatus {
                            id,
                            status: st,
                            agent: agent_name.clone(),
                        },
                    );
                }
                if let Some(ref name) = agent_name
                    && let Some(pres) = self.agents.iter_mut().find(|a| a.name == *name)
                {
                    match st {
                        MentionStatus::Working => {
                            pres.active_intent = Some(id);
                            if let Some(ref prog) = progress_headline {
                                pres.progress = Some(prog.clone());
                            }
                        }
                        MentionStatus::Done
                        | MentionStatus::Failed
                        | MentionStatus::Cancelled
                        | MentionStatus::Pending => {
                            if pres.active_intent == Some(id) {
                                let remaining = self.mentions.iter().rev().find(|m| {
                                    m.id != id
                                        && m.role == MentionRole::Human
                                        && m.status == MentionStatus::Working
                                        && m.claimed_by
                                            .as_deref()
                                            .is_some_and(|c| c.eq_ignore_ascii_case(name))
                                });
                                pres.active_intent = remaining.map(|m| m.id);
                                pres.progress =
                                    remaining.and_then(|m| m.progress.as_deref()).and_then(|p| {
                                        p.lines()
                                            .map(str::trim)
                                            .find(|l| !l.is_empty())
                                            .map(|l| l.chars().take(120).collect())
                                    });
                            }
                        }
                    }
                }
            }
            self.mentions_revision = self.mentions_revision.wrapping_add(1);
        } else if let Some(ref prog) = progress_headline
            && let Some(ref name) = agent_name
            && let Some(pres) = self.agents.iter_mut().find(|a| a.name == *name)
        {
            pres.progress = Some(prog.clone());
            self.mentions_revision = self.mentions_revision.wrapping_add(1);
        }

        let mut reply_record = None;
        if let Some(text) = reply_clean {
            let id = self.next_mention_id;
            self.next_mention_id += 1;
            let sender = agent_name.clone().unwrap_or_else(|| "agent".to_owned());
            self.push_event(
                now,
                AttentionEventKind::Mention {
                    id,
                    role: MentionRole::Agent,
                    sender: sender.clone(),
                    target: "human".to_owned(),
                    text: text.clone(),
                    stroke_ids: Vec::new(),
                    selected_node: None,
                    reply_to: intent_id,
                },
            );
            let rec = MentionRecord {
                id,
                seq: self.seq,
                role: MentionRole::Agent,
                sender,
                target: "human".to_owned(),
                text,
                status: MentionStatus::Done,
                reply_to: intent_id,
                claimed_by: agent_name,
                progress: None,
                stroke_ids: Vec::new(),
                selected_node: None,
                preview_node: None,
                universe: updated_intent.as_ref().and_then(|m| m.universe.clone()),
                frame: self.frame,
                at: now,
                updated_at: now,
            };
            if self.mentions.len() == MAX_MENTIONS {
                self.mentions.pop_front();
            }
            self.mentions.push_back(rec.clone());
            self.mentions_revision = self.mentions_revision.wrapping_add(1);
            reply_record = Some(rec);
        }

        Ok((updated_intent, reply_record))
    }

    /// Carries online agent presence across scene switches on the same live
    /// Player window so resident partners stay visibly connected.
    pub fn carry_agents_from(&mut self, prev: &Attention, now: f64) {
        let mut carried = false;
        for a in prev.online_agents(now) {
            if !self.agents.iter().any(|cur| cur.name == a.name) {
                self.agents.push(AgentPresence {
                    name: a.name.clone(),
                    last_seen: a.last_seen,
                    active_intent: None,
                    progress: None,
                });
                carried = true;
            }
        }
        if carried {
            self.mentions_revision = self.mentions_revision.wrapping_add(1);
        }
    }

    /// AI partners that have heartbeated within [`AGENT_ONLINE_TTL_S`] of `now`.
    pub fn online_agents(&self, now: f64) -> Vec<&AgentPresence> {
        self.agents
            .iter()
            .filter(|a| (now - a.last_seen).max(0.0) <= AGENT_ONLINE_TTL_S)
            .collect()
    }

    /// Events with `event.seq > since`, in chronological order.
    pub fn events_since(&self, since: u64) -> Vec<&AttentionEvent> {
        self.events.iter().filter(|e| e.seq > since).collect()
    }

    fn push_event(&mut self, at: f64, kind: AttentionEventKind) {
        self.seq += 1;
        if self.events.len() == MAX_ATTENTION_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(AttentionEvent {
            seq: self.seq,
            at,
            frame: self.frame,
            kind,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_clean_click_from_drag_and_preserves_last_click_on_blur() {
        let mut att = Attention::new(10.0);
        att.sync_frame(5, [1152.0, 648.0], 2.0, (1152, 648));
        let p0 = AttentionPoint::from_output(400.0, 300.0, (1152, 648), true);
        att.on_pointer(p0, 10.5);
        att.on_button(0, true, p0, 10.6);
        let p1 = AttentionPoint::from_output(401.0, 301.0, (1152, 648), true);
        att.on_button(0, false, p1, 10.7);

        let click = att.last_click().expect("clean click recorded");
        assert_eq!(click.button, 0);
        assert_eq!(click.point.x, 401.0);
        assert!(att.last_drag().is_none());

        // Dragging further records a drag without erasing `last_click`.
        att.on_button(0, true, p1, 11.0);
        let p2 = AttentionPoint::from_output(520.0, 260.0, (1152, 648), true);
        att.on_pointer(p2, 11.2);
        assert!(att.dragging().is_some_and(|d| d.moved));
        att.on_button(0, false, p2, 11.3);
        let drag = att.last_drag().expect("drag recorded");
        assert_eq!(drag.from.x, 401.0);
        assert_eq!(drag.to.x, 520.0);
        assert_eq!(att.last_click().unwrap().point.x, 401.0);

        // Losing window focus keeps `last_click` intact for chat follow-up.
        att.on_focus(false, 12.0);
        assert!(!att.focused());
        assert_eq!(att.last_click().unwrap().point.x, 401.0);
        assert_eq!(att.events_since(0).len(), 3);
    }

    #[test]
    fn ai_mark_maps_through_placement_and_expires_cleanly() {
        let mut att = Attention::new(1.0);
        att.sync_frame(1, [1280.0, 720.0], 2.0, (640, 360));
        let pt = AttentionPoint::from_uv(0.5, 0.5, (640, 360));
        att.set_mark(pt, Some("rim glint".into()), Some(2.0), 1.0);

        let place = Placement {
            x: 0,
            y: 0,
            width: 1280,
            height: 720,
        };
        let active = att
            .active_mark(&place, (640, 360), 1.5)
            .expect("mark active");
        assert!((active.x - 640.0).abs() < 2.0);
        assert!((active.y - 360.0).abs() < 2.0);
        assert!(active.alpha > 0.7);
        assert!(att.active_mark(&place, (640, 360), 3.1).is_none());
        assert!(!att.expire_mark(3.1));
    }

    #[test]
    fn atom_pen_records_closed_loop_open_line_undo_and_per_universe_clear() {
        let mut att = Attention::new(1.0);
        att.sync_frame(10, [1280.0, 720.0], 2.0, (640, 360));
        att.set_pen_active(true, 1.0);
        assert!(att.pen_active());
        assert_eq!(att.pen_color(), PenColor::Crimson);

        // Draw a rough circle on universe "voxel" around (200, 150) radius 40.
        let steps = 16usize;
        for i in 0..steps {
            let a = (i as f32 / steps as f32) * std::f32::consts::TAU * 0.92;
            let pt = AttentionPoint::from_output(
                200.0 + 40.0 * a.cos(),
                150.0 + 40.0 * a.sin(),
                (640, 360),
                true,
            );
            if i == 0 {
                att.pen_begin(pt, Some("voxel".into()), 2.0);
            } else {
                att.pen_move(pt, 2.0 + i as f64 * 0.01);
            }
        }
        let s1 = att.pen_end(2.3).expect("stroke committed").clone();
        assert_eq!(s1.id, 1);
        assert_eq!(s1.universe.as_deref(), Some("voxel"));
        assert!(s1.closed, "circular gesture should auto-close");
        assert!((s1.center.x - 200.0).abs() < 6.0);
        assert!((s1.center.y - 150.0).abs() < 6.0);

        // Draw a straight underline on universe "nebula" in Cyan.
        assert_eq!(att.cycle_pen_color(), PenColor::Gold);
        att.set_pen_color(PenColor::Cyan);
        att.pen_begin(
            AttentionPoint::from_output(100.0, 200.0, (640, 360), true),
            Some("nebula".into()),
            3.0,
        );
        for step in 1..=8 {
            att.pen_move(
                AttentionPoint::from_output(100.0 + step as f32 * 18.0, 200.0, (640, 360), true),
                3.0 + step as f64 * 0.01,
            );
        }
        let s2 = att.pen_end(3.2).expect("line committed").clone();
        assert_eq!(s2.id, 2);
        assert_eq!(s2.color, PenColor::Cyan);
        assert!(!s2.closed, "straight line should remain open");
        assert_eq!(att.latest_stroke(Some("voxel")).unwrap().id, 1);
        assert_eq!(att.latest_stroke(Some("nebula")).unwrap().id, 2);

        // Clearing "voxel" leaves "nebula" untouched.
        assert_eq!(att.pen_clear(Some("voxel")), 1);
        assert!(att.latest_stroke(Some("voxel")).is_none());
        assert_eq!(att.latest_stroke(Some("nebula")).unwrap().id, 2);
        assert_eq!(att.stroke_by_id(2).unwrap().color, PenColor::Cyan);
        assert!(att.stroke_by_id(1).is_none());

        // A pre-multiverse stroke pinned to "main" never bleeds onto "nebula".
        att.pen_begin(
            AttentionPoint::from_output(50.0, 50.0, (640, 360), true),
            Some("main".into()),
            3.5,
        );
        let s3 = att.pen_end(3.6).unwrap().clone();
        assert!(s3.matches_universe(Some("main")));
        assert!(s3.matches_universe(None));
        assert!(!s3.matches_universe(Some("nebula")));
        assert!(att.pen_undo(Some("main")));

        // Undo removes remaining stroke on "nebula".
        assert!(att.pen_undo(Some("nebula")));
        assert!(att.strokes().is_empty());
        assert_eq!(
            att.events_since(0)
                .iter()
                .filter(|e| matches!(e.kind, AttentionEventKind::Stroke { .. }))
                .count(),
            3
        );
    }

    #[test]
    fn shared_mentions_presence_and_lifecycle_round_trip() {
        let mut att = Attention::new(1.0);
        att.sync_frame(42, [1280.0, 720.0], 2.0, (640, 360));
        att.set_selected_node(Some("fire_sim".into()));
        assert_eq!(att.selected_node(), Some("fire_sim"));

        assert_eq!(
            extract_stroke_refs("把 #1 和 #2 改成 #FF8800 暖橙色"),
            vec![1, 2]
        );
        assert_eq!(normalize_agent_name("@Gemini"), "gemini");
        assert_eq!(normalize_agent_name("  "), "agent");

        let m1 = att.push_human_mention(
            "@gemini",
            "把火焰边缘调柔和一点",
            vec![1],
            att.selected_node().map(str::to_owned),
            None,
            Some("main".into()),
            2.0,
        );
        assert_eq!(m1.id, 1);
        assert_eq!(m1.target, "gemini");
        assert_eq!(m1.status, MentionStatus::Pending);
        assert!(att.has_pending_mention_for(Some("gemini"), 0));
        assert!(!att.has_pending_mention_for(Some("claude"), 0));

        att.heartbeat_agent("gemini", 2.5);
        assert_eq!(att.online_agents(3.0).len(), 1);
        assert!(att.online_agents(60.0).is_empty());

        let (updated, reply) = att
            .update_mention(
                Some(1),
                Some(MentionStatus::Working),
                Some("gemini"),
                Some("正在查阅 kernels/fire8.ent..."),
                None,
                3.0,
            )
            .expect("working status accepted");
        let u = updated.unwrap();
        assert_eq!(u.status, MentionStatus::Working);
        assert_eq!(u.progress.as_deref(), Some("正在查阅 kernels/fire8.ent..."));
        assert!(reply.is_none());
        assert_eq!(att.online_agents(3.0)[0].active_intent, Some(1));
        assert_eq!(
            att.online_agents(3.0)[0].progress.as_deref(),
            Some("正在查阅 kernels/fire8.ent...")
        );
        assert!(!att.has_pending_mention_for(Some("gemini"), 0));

        let (done, reply) = att
            .update_mention(
                Some(1),
                None,
                Some("gemini"),
                None,
                Some("已柔化火焰外缘并保持 0.1ms 帧耗"),
                4.0,
            )
            .expect("reply accepted");
        let d = done.unwrap();
        assert_eq!(d.status, MentionStatus::Done);
        assert!(
            d.progress.is_none(),
            "progress clears automatically on done"
        );
        let reply = reply.expect("reply record appended");
        assert_eq!(reply.role, MentionRole::Agent);
        assert_eq!(reply.reply_to, Some(1));
        assert_eq!(att.online_agents(4.0)[0].active_intent, None);
        assert_eq!(att.mentions().len(), 2);

        // Cancelling an in-flight mention clears active progress, emits an event,
        // and drops late stale progress/reply packets for that cancelled id.
        let m3 = att.push_human_mention("@gemini", "错误指令", vec![], None, None, None, 5.0);
        assert_eq!(m3.id, 3);
        att.update_mention(
            Some(3),
            Some(MentionStatus::Working),
            Some("gemini"),
            Some("thinking..."),
            None,
            5.1,
        )
        .expect("working");
        assert!(att.has_active_mentions());
        let seq_before = att.seq();
        let cancelled = att.cancel_active_mentions(Some("gemini"), 5.2);
        assert_eq!(cancelled, vec![3]);
        assert!(!att.has_active_mentions());
        assert!(att.seq() > seq_before);
        assert_eq!(
            att.mention_by_id(3).unwrap().status,
            MentionStatus::Cancelled
        );
        assert!(att.mention_by_id(3).unwrap().progress.is_none());
        assert_eq!(att.online_agents(5.2)[0].active_intent, None);

        let (late_intent, late_reply) = att
            .update_mention(
                Some(3),
                Some(MentionStatus::Done),
                Some("gemini"),
                Some("late progress"),
                Some("late stale reply"),
                5.3,
            )
            .expect("cancelled update returns cleanly");
        assert_eq!(late_intent.unwrap().status, MentionStatus::Cancelled);
        assert!(late_reply.is_none(), "stale reply must not be appended");
        assert_eq!(att.mentions().len(), 3);
    }

    #[test]
    fn universe_scoped_cancellation_and_parallel_agent_presence_stay_isolated() {
        let mut att = Attention::default();
        let m_main = att.push_human_mention(
            "agy",
            "add fireballs on main",
            vec![],
            None,
            None,
            Some("main".into()),
            1.0,
        );
        att.update_mention(
            Some(m_main.id),
            Some(MentionStatus::Working),
            Some("agy"),
            Some("working: editing main"),
            None,
            1.1,
        )
        .unwrap();

        // Prompting the same `@agy` on universe `vfx` must NOT cancel `main`.
        let sup_vfx = att.cancel_active_mentions_in_universe(Some("agy"), Some("vfx"), 1.2);
        assert!(sup_vfx.is_empty());
        assert_eq!(
            att.mention_by_id(m_main.id).unwrap().status,
            MentionStatus::Working
        );

        let m_vfx = att.push_human_mention(
            "agy",
            "build volcano on vfx",
            vec![],
            None,
            None,
            Some("vfx".into()),
            1.2,
        );
        att.update_mention(
            Some(m_vfx.id),
            Some(MentionStatus::Working),
            Some("agy"),
            Some("working: editing vfx"),
            None,
            1.3,
        )
        .unwrap();

        // Superseding `@agy` on `vfx` cancels only `vfx`, leaving `main` alive.
        let sup_vfx2 = att.cancel_active_mentions_in_universe(Some("agy"), Some("vfx"), 1.4);
        assert_eq!(sup_vfx2, vec![m_vfx.id]);
        assert_eq!(
            att.mention_by_id(m_main.id).unwrap().status,
            MentionStatus::Working
        );
        assert_eq!(
            att.online_agents(1.4)[0].active_intent,
            Some(m_main.id),
            "agent presence falls back to remaining active universe"
        );

        // Agent reply inherits its parent mention's universe tag.
        let (_, reply) = att
            .update_mention(
                Some(m_main.id),
                Some(MentionStatus::Done),
                Some("agy"),
                None,
                Some("Added fireballs."),
                1.5,
            )
            .unwrap();
        assert_eq!(reply.unwrap().universe.as_deref(), Some("main"));
        assert_eq!(att.online_agents(1.5)[0].active_intent, None);
    }
}
