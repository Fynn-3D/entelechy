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
}
