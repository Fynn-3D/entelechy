//! Device-free human-AI shared attention state for live Player sessions.
//!
//! Passively observes the person's pointer, clicks, drags, scroll wheel,
//! hotkeys, window focus, and preview state without altering any input
//! delivered to the running scene. Also holds an optional AI attention mark
//! rendered by the presenter overlay (without mutating the scene's rendered
//! output Field) so a person and an AI can point at the same spot on screen.

use std::collections::VecDeque;

use entelechy_rules::placement::Placement;

/// Maximum number of recent semantic interaction events retained in memory.
pub const MAX_ATTENTION_EVENTS: usize = 16;

/// Maximum number of points stored in one Atom Pen stroke.
pub const MAX_STROKE_POINTS: usize = 128;

/// Maximum number of committed Atom Pen strokes retained simultaneously.
pub const MAX_STROKES: usize = 16;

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
        (
            place.x as f32 + self.u * place.width as f32,
            place.y as f32 + self.v * place.height as f32,
        )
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
        let mark = self.mark.as_ref()?;
        if let Some(end) = mark.expires_at
            && now >= end
        {
            return None;
        }
        if placement.width == 0 || placement.height == 0 {
            return None;
        }
        let w = output_size.0.max(1) as f32;
        let h = output_size.1.max(1) as f32;
        let x = placement.x as f32 + (mark.point.x + 0.5) * placement.width as f32 / w;
        let y = placement.y as f32 + (mark.point.y + 0.5) * placement.height as f32 / h;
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
}
