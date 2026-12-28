//! Unified hardware-independent [`StudioHost`] coordinator shared verbatim by
//! Native Rust `entelechy-player` and WebAssembly / C ABI hosts (`entelechy-ffi`).
//!
//! Owns the Inspector, Command Palette, overlay dirty-key caches, exact
//! row-diffing partial upload tracker, Atom Pen composite layer, maximized
//! 3D-occlusion viewport throttling, keyboard shortcut routing, and `:inspector`
//! command execution — eliminating duplicate host glue across desktop and web.

use entelechy_kernel::clock::{Moment, now as clock_now};
use entelechy_session::{Session, StageFrame};
use entelechy_stage::attention::PenColor;
use entelechy_stage::{self as play, BackdropTransform, PlacedRect, Placement, Play, View, hud};

use crate::cmd::{CommandOutcome, CommandPalette};
use crate::graph_canvas::GraphLayoutMode;
use crate::inspector::{
    ConsoleLineKind, DockBlend, GraphPaneMode, Inspector, InspectorAction, InspectorCursor,
    InspectorDock, InspectorFrameInfo, InspectorMouseButton, InspectorTab, ProtocolStatus,
    is_global_console_command,
};
use crate::stage::{StageClickOutcome, StageComposer};
use crate::theme::InspectorTheme;

mod commands;
mod input;
mod overlays;
#[cfg(test)]
mod tests;

pub use overlays::panel_sig;

/// Minimal 1×1 black scene opened by Native Rust Player and Web Player when
/// launched with no target file so the live Rust `hud::stage_card` and mounted
/// Studio (`F12`, `:`, drag-and-drop) run immediately on the real runtime.
pub const EMPTY_STAGE: &str = "\
node void: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(1, 1);
    compute { return vec4(0.0, 0.0, 0.0, 1.0); }
}
output result <- void.result;
";

/// Platform-appropriate empty-stage prompt shown beneath the Living Seed card.
pub const fn empty_stage_prompt(is_macos: bool) -> &'static str {
    if is_macos {
        "cmd+o or drop a .esn / .entc / .replay"
    } else {
        "ctrl+o or drop a .esn / .entc / .replay"
    }
}

/// Builds the centered minimalist empty-stage [`hud::StageCard`] shared by
/// Native Rust Player and Web Player.
pub fn empty_stage_card(
    badge: impl Into<String>,
    error: Option<&str>,
    is_macos: bool,
) -> hud::StageCard {
    hud::StageCard {
        badge: badge.into(),
        title: None,
        progress: None,
        failed: error.is_some(),
        detail: error
            .map(str::to_owned)
            .unwrap_or_else(|| empty_stage_prompt(is_macos).to_owned()),
    }
}

/// Returns the active Multiverse branch name for `session`, defaulting to `"main"`.
pub fn active_universe_name(session: &Session) -> Option<String> {
    session
        .multiverse_head()
        .and_then(|(b, ..)| b.map(str::to_owned))
        .or_else(|| session.stage_status().focused_branch)
        .or_else(|| Some("main".to_owned()))
}

fn active_universe_cow<'a>(session: &'a Session, stage_branch: &'a Option<String>) -> &'a str {
    session
        .multiverse_head()
        .and_then(|(b, ..)| b)
        .or(stage_branch.as_deref())
        .unwrap_or("main")
}

/// Maps an [`InspectorCursor`] + Atom Pen active state to a standard CSS cursor
/// keyword (for browsers and WebView hosts).
pub const fn cursor_to_css(cursor: InspectorCursor, pen_active: bool) -> &'static str {
    match cursor {
        InspectorCursor::Grab => "grab",
        InspectorCursor::Grabbing => "grabbing",
        InspectorCursor::ResizeEW => "ew-resize",
        InspectorCursor::ResizeNS => "ns-resize",
        InspectorCursor::ResizeNWSE => "nwse-resize",
        InspectorCursor::Crosshair => "crosshair",
        InspectorCursor::Text => "text",
        InspectorCursor::Default => {
            if pen_active {
                "crosshair"
            } else {
                "default"
            }
        }
    }
}

/// Borrowed reference to the cached Inspector overlay panel + dirty row band.
#[derive(Clone, Copy, Debug)]
pub struct InspectorOverlayRef<'a> {
    /// Alpha-keyed `0xAARRGGBB` Studio Inspector panel pixels.
    pub panel: &'a hud::Panel,
    /// Monotonic upload revision.
    pub rev: u64,
    /// Tight changed row range `(y0, y1)` for partial GPU buffer uploads.
    pub dirty_rows: Option<(u32, u32)>,
}

/// Backend-neutral resolved overlay ready to hand to `entelechy_gpu::present::Overlay`
/// or software blitting.
#[derive(Clone, Copy, Debug)]
pub struct ResolvedOverlay<'a> {
    /// Pixel buffer (`0xAARRGGBB` when `keyed`, else `0x00RRGGBB`).
    pub pixels: &'a [u32],
    /// Panel width in physical pixels.
    pub width: u32,
    /// Panel height in physical pixels.
    pub height: u32,
    /// Whether the panel is centered in the window.
    pub centered: bool,
    /// Explicit top-left physical window pixel origin when `!centered`.
    pub origin: Option<(u32, u32)>,
    /// Whether top byte carries straight alpha (`0xAARRGGBB`).
    pub keyed: bool,
    /// Optional monotonic revision for GPU upload deduplication.
    pub revision: Option<u64>,
    /// Optional tight dirty row band `(y0, y1)` for incremental GPU uploads.
    pub dirty_rows: Option<(u32, u32)>,
}

/// Outcome returned by [`StudioHost::handle_button`] for the platform shell.
#[derive(Debug, PartialEq)]
pub enum StudioButtonResult {
    /// Button was not consumed by Studio, Atom Pen, or Multiverse Stage tiles.
    PassThrough,
    /// Studio Inspector / Command Palette / Atom Pen handled the button.
    Inspector(InspectorAction),
    /// Atom Pen started drawing on an unfocused Multiverse Stage tile and focused it.
    PenFocusedStage,
    /// Single-click switched Multiverse Stage focus to tile `index`.
    StageFocused(usize),
    /// Double-click toggled Multiverse Stage fullscreen zoom on tile `index`.
    StageToggledZoom(usize),
}

/// Outcome returned by [`StudioHost::handle_key_ext`] for the platform shell
/// (Native `winit` or Web C ABI) to execute host-specific effects.
#[derive(Debug)]
pub enum StudioKeyResult {
    /// Key was not consumed by Studio, Atom Pen, or Multiverse Stage hotkeys.
    PassThrough,
    /// Key was handled completely inside Studio or Atom Pen.
    Consumed {
        /// Whether the host should release any active OS/browser pointer lock.
        release_pointer: bool,
    },
    /// `Shift+F12` mounted (`true`) or unmounted (`false`) Studio at runtime.
    MountedChanged(bool),
    /// Multiverse Stage hotkey (`F2`/`F3`/`PageUp`/`PageDown`/`Ctrl+1..9`) mutated stage state.
    StageChanged {
        /// Whether background audio workers should flush/stop (focus or zoom changed).
        stop_audio: bool,
    },
    /// The Command Palette or `SESSION` console produced a [`CommandOutcome`].
    CommandOutcome {
        /// Parsed command outcome.
        outcome: CommandOutcome,
        /// `true` when submitted from the `SESSION` console instead of `:` bar.
        from_console: bool,
    },
    /// Focused Inspector keyboard interaction produced an [`InspectorAction`].
    InspectorAction(InspectorAction),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CmdOverlayKey {
    width: u32,
    height: u32,
    scale: u32,
    cmd_rev: u64,
    focused_branch: Option<String>,
    stage_page: usize,
    total_branches: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InspectorStaticKey {
    width: u32,
    height: u32,
    scale: u32,
    chrome_rev: u64,
    theme: InspectorTheme,
    open: bool,
    paused: bool,
    resting: bool,
    fullscreen: bool,
    serving: bool,
    listen_sig: u64,
    ms_tenths: Option<u32>,
    debug_tick: u64,
    working_tick: u64,
    preview_sig: u64,
    pen_active: bool,
    pen_color_idx: u8,
    mentions_rev: u64,
    active_strokes_sig: u64,
    selected_node_sig: u64,
    agents_sig: u64,
    stage_branch_sig: u64,
    stage_worlds: usize,
    scene_sig: u64,
    param_count: usize,
    overrides_sig: u64,
    capsule_sig: u64,
    backdrop_zoom_pct: Option<u32>,
    probe_rev: u64,
    compare_rev: u64,
    field_scope_rev: u64,
    wave_rev: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InspectorOverlayKey {
    base: InspectorStaticKey,
    canvas_rev: u64,
    graph_tick: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PenOverlayKey {
    width: u32,
    height: u32,
    scale: u32,
    place: [i32; 4],
    pen_rev: u64,
    universe: Option<String>,
    cmd_rev: u64,
    has_cmd: bool,
    insp_rev: u64,
    has_insp: bool,
    hud_sig: Option<(u32, u32, u64)>,
    mark_label: Option<(i32, i32, u8, String)>,
    probe_rev: u64,
    compare_rev: u64,
    field_scope_rev: u64,
}

/// Hardware-independent Studio Host shared by Native Rust Player and Web Player.
pub struct StudioHost {
    /// Whether the built-in Studio layer is mounted (`--studio` / `Shift+F12`).
    pub mounted: bool,
    /// Collapsible `CAPSULE | GRAPH | DEBUG | SESSION` Studio Inspector.
    pub inspector: Inspector,
    /// Tmux/Vim-style `:` Command Palette + toast bar.
    pub cmd: CommandPalette,
    /// Unified Multiverse Stage compositor (tile badges, clipped pen strokes, Studio overlay).
    pub stage: StageComposer,
    /// Live Player canvas Pixel / Field Probe (strictly zero GPU readback when inactive).
    pub probe: crate::probe::PixelProbe,
    /// Live Multiverse A/B Wipe Curtain comparison over the Player viewport.
    pub compare: crate::compare::CompareCurtain,
    /// Live non-image Typed Field visualizer (zero GPU readback when inactive).
    pub field_scope: crate::field_scope::FieldScope,
    cmd_overlay: Option<(CmdOverlayKey, hud::Panel)>,
    inspector_overlay: Option<(InspectorOverlayKey, hud::Panel)>,
    inspector_prev_pixels: Vec<u32>,
    inspector_prev_dims: (u32, u32),
    inspector_overlay_rev: u64,
    inspector_uploaded_rev: u64,
    inspector_dirty_rows: Option<(u32, u32)>,
    pen_overlay: Option<(PenOverlayKey, hud::Panel)>,
    pen_overlay_rev: u64,
    frame_ms: Option<f32>,
    ms_tick_s: Option<f64>,
    last_eval_s: Option<f64>,
    last_user_rev: u64,
    last_mentions_rev: u64,
    cursor: InspectorCursor,
    cursor_pos: (f64, f64),
    modifiers: (bool, bool, bool, bool),
    pen_drag: Option<(PlacedRect, (u32, u32))>,
    frozen_resize_dims: Option<[f32; 2]>,
    fullscreen: bool,
    /// Presentation-only Blender-style 2D Backdrop pan/zoom transform.
    backdrop: BackdropTransform,
    /// Optional smooth damped Backdrop glide target `(target, last_tick)`.
    backdrop_glide: Option<(BackdropTransform, Moment)>,
    /// Active Backdrop drag `(start_x, start_y, start_pan_x, start_pan_y, button_which)`.
    backdrop_drag: Option<(f64, f64, f32, f32, u8)>,
    /// Last known scene viewport `(scene_vp)` for cursor-anchored zoom.
    last_backdrop_vp: Placement,
    /// Last known scene output resolution `(w, h)` for `:backdrop 1:1`.
    last_output_size: (u32, u32),
    /// Monotonic counter bumped on every Backdrop transform change.
    backdrop_rev: u64,
    last_seen_backdrop_rev: u64,
    /// Bitmask (`1 << which`) of mouse buttons pressed inside the live scene
    /// (outside Studio) and not yet released, ensuring Studio never swallows
    /// their matching release or steals pointer moves mid-scene-drag.
    scene_buttons: u8,
    /// Bitmask (`1 << which`) of mouse buttons pressed inside Studio / Atom Pen
    /// and not yet released, locking pointer, wheel, and release strictly to
    /// Studio even if a drag crosses out over the live scene.
    studio_buttons: u8,
}

impl Default for StudioHost {
    fn default() -> Self {
        Self::new(false)
    }
}

impl StudioHost {
    /// Creates a new [`StudioHost`] with initial mount state `mounted`.
    pub fn new(mounted: bool) -> Self {
        Self {
            mounted,
            inspector: Inspector::default(),
            cmd: CommandPalette::default(),
            stage: StageComposer::new(),
            probe: crate::probe::PixelProbe::default(),
            compare: crate::compare::CompareCurtain::default(),
            field_scope: crate::field_scope::FieldScope::default(),
            cmd_overlay: None,
            inspector_overlay: None,
            inspector_prev_pixels: Vec::new(),
            inspector_prev_dims: (0, 0),
            inspector_overlay_rev: 0,
            inspector_uploaded_rev: 0,
            inspector_dirty_rows: None,
            pen_overlay: None,
            pen_overlay_rev: 0,
            frame_ms: None,
            ms_tick_s: None,
            last_eval_s: None,
            last_user_rev: 0,
            last_mentions_rev: u64::MAX,
            cursor: InspectorCursor::Default,
            cursor_pos: (0.0, 0.0),
            modifiers: (false, false, false, false),
            pen_drag: None,
            frozen_resize_dims: None,
            fullscreen: false,
            backdrop: BackdropTransform::IDENTITY,
            backdrop_glide: None,
            backdrop_drag: None,
            last_backdrop_vp: Placement::default(),
            last_output_size: (0, 0),
            backdrop_rev: 0,
            last_seen_backdrop_rev: 0,
            scene_buttons: 0,
            studio_buttons: 0,
        }
    }

    /// Current presentation-only Player Backdrop 2D pan/zoom transform
    /// (always [`BackdropTransform::IDENTITY`] in standalone/suppressed mode).
    #[inline]
    pub fn backdrop_transform(&self, suppressed: bool) -> BackdropTransform {
        if self.is_active(suppressed) {
            self.backdrop
        } else {
            BackdropTransform::IDENTITY
        }
    }

    /// Non-default Backdrop zoom percentage (`Some(pct)` when panned or zoomed
    /// away from 100% Fit; `None` at resting default).
    #[inline]
    pub fn backdrop_zoom_pct(&self, suppressed: bool) -> Option<u32> {
        let t = self.backdrop_transform(suppressed);
        if t.is_identity() {
            None
        } else {
            Some((t.zoom * 100.0).round().max(1.0) as u32)
        }
    }

    /// True while a smooth Backdrop reset/1:1 glide is settling.
    #[inline]
    pub fn is_backdrop_gliding(&self) -> bool {
        self.backdrop_glide.is_some()
    }

    /// Returns `true` if the Backdrop transform changed since the previous check
    /// (used to trigger lightweight GPU re-presents even when paused/resting).
    #[inline]
    pub fn take_backdrop_changed(&mut self) -> bool {
        let changed = self.backdrop_rev != self.last_seen_backdrop_rev;
        self.last_seen_backdrop_rev = self.backdrop_rev;
        changed
    }

    /// Whether the live Player Backdrop is currently visible and accepts 2D
    /// pan/zoom gestures (disabled in standalone mode, opaque maximized Studio,
    /// or 0×0 occluded Split viewports).
    #[inline]
    fn backdrop_visible(&self, suppressed: bool) -> bool {
        self.is_active(suppressed)
            && !self.inspector.is_maximized()
            && (self.last_backdrop_vp.width == 0
                || (self.last_backdrop_vp.width > 0 && self.last_backdrop_vp.height > 0))
            && !(self.inspector.is_open()
                && self.inspector.dock_blend() == DockBlend::Split
                && self.last_backdrop_vp.width == 0)
    }

    /// Immediately sets the Backdrop transform (cancelling any glide and softly
    /// clamping pan so at least 48px always remains visible inside the viewport).
    pub fn set_backdrop_transform(&mut self, next: BackdropTransform) {
        let mut clean = next.sanitized();
        if self.last_backdrop_vp.width > 0 && self.last_backdrop_vp.height > 0 {
            clean = clean.clamped_in(
                self.last_output_size.0,
                self.last_output_size.1,
                self.last_backdrop_vp,
            );
        }
        let clean = if clean.is_identity() {
            BackdropTransform::IDENTITY
        } else {
            clean
        };
        self.backdrop_glide = None;
        if self.backdrop != clean {
            self.backdrop = clean;
            self.backdrop_rev = self.backdrop_rev.wrapping_add(1);
        }
    }

    /// Starts a smooth damped glide toward `target` (falls back to immediate set
    /// when monotonic host clock is unavailable).
    pub fn glide_backdrop_to(&mut self, target: BackdropTransform) {
        let clean = target.sanitized();
        let clean = if clean.is_identity() {
            BackdropTransform::IDENTITY
        } else {
            clean
        };
        if self.backdrop == clean {
            self.backdrop_glide = None;
            return;
        }
        if let Some(now) = clock_now() {
            self.backdrop_glide = Some((clean, now));
        } else {
            self.set_backdrop_transform(clean);
        }
    }

    /// Starts a smooth damped glide back to default 100% Fit Backdrop.
    pub fn glide_backdrop_reset(&mut self) {
        self.glide_backdrop_to(BackdropTransform::IDENTITY);
    }

    /// Advances any active Backdrop camera glide; returns `true` if Backdrop moved.
    pub fn tick_backdrop(&mut self, suppressed: bool) -> bool {
        if !self.is_active(suppressed) {
            self.backdrop_glide = None;
            return false;
        }
        let Some((target, prev)) = self.backdrop_glide else {
            return false;
        };
        let Some(now) = clock_now() else {
            self.set_backdrop_transform(target);
            return true;
        };
        let dt = now.since(prev).as_secs_f32().clamp(0.008, 0.08);
        let alpha = 1.0 - (-dt * 22.0).exp();
        self.backdrop.pan_x += (target.pan_x - self.backdrop.pan_x) * alpha;
        self.backdrop.pan_y += (target.pan_y - self.backdrop.pan_y) * alpha;
        self.backdrop.zoom += (target.zoom - self.backdrop.zoom) * alpha;
        let settled = (target.pan_x - self.backdrop.pan_x).abs() < 0.35
            && (target.pan_y - self.backdrop.pan_y).abs() < 0.35
            && (target.zoom - self.backdrop.zoom).abs() < 0.002;
        if settled {
            self.backdrop = target;
            self.backdrop_glide = None;
        } else {
            self.backdrop_glide = Some((target, now));
        }
        self.backdrop_rev = self.backdrop_rev.wrapping_add(1);
        true
    }

    fn backdrop_viewport_center(&self, play: &Play) -> (f32, f32) {
        let vp = self.last_backdrop_vp;
        if vp.width > 0 && vp.height > 0 {
            (
                vp.x as f32 + vp.width as f32 * 0.5,
                vp.y as f32 + vp.height as f32 * 0.5,
            )
        } else {
            let win = play.attention().window();
            (win[0].max(1.0) * 0.5, win[1].max(1.0) * 0.5)
        }
    }

    fn zoom_backdrop_at_cursor(&mut self, factor: f32, play: &Play) {
        let (cx, cy) = self.backdrop_viewport_center(play);
        let next = self.backdrop.zoom_at(
            self.cursor_pos.0 as f32,
            self.cursor_pos.1 as f32,
            factor,
            cx,
            cy,
        );
        self.set_backdrop_transform(next);
    }

    /// Whether the host Player window is currently in OS/browser fullscreen mode.
    #[inline]
    pub fn is_fullscreen(&self) -> bool {
        self.fullscreen
    }

    /// Synchronizes the host Player window's fullscreen state into Studio chrome.
    #[inline]
    pub fn set_fullscreen(&mut self, fullscreen: bool) {
        self.fullscreen = fullscreen;
    }

    /// Whether any mouse button pressed inside the live scene is still held.
    #[inline]
    pub fn has_scene_pointer_capture(&self) -> bool {
        self.scene_buttons != 0
    }

    /// Whether any mouse button pressed inside Studio / Atom Pen is still held.
    #[inline]
    pub fn has_studio_pointer_capture(&self) -> bool {
        self.studio_buttons != 0
    }

    /// Whether either Studio or the live scene currently holds a captured mouse button.
    #[inline]
    pub fn has_any_pointer_capture(&self) -> bool {
        (self.scene_buttons | self.studio_buttons) != 0
    }

    /// Bitmask (`1 << which`) of currently held Studio-captured mouse buttons.
    #[inline]
    pub fn held_studio_buttons(&self) -> u8 {
        self.studio_buttons
    }

    /// Returns and clears the bitmask (`1 << which`) of currently held scene-captured mouse buttons.
    #[inline]
    pub fn take_scene_buttons(&mut self) -> u8 {
        std::mem::take(&mut self.scene_buttons)
    }

    /// Clears both Studio and scene pointer-button capture bitmasks (e.g. on OS pointer lock transitions).
    #[inline]
    pub fn clear_pointer_capture(&mut self) {
        self.scene_buttons = 0;
        self.studio_buttons = 0;
    }

    /// Whether Studio is mounted and not suppressed by standalone/replay mode.
    #[inline]
    pub fn is_active(&self, suppressed: bool) -> bool {
        self.mounted && !suppressed
    }

    /// Latest smoothed frame time in milliseconds, if measured.
    #[inline]
    pub fn frame_ms(&self) -> Option<f32> {
        self.frame_ms
    }

    /// Timestamp (in host seconds) of the most recent scene evaluation.
    #[inline]
    pub fn last_eval_s(&self) -> Option<f64> {
        self.last_eval_s
    }

    /// Current logical cursor shape requested by the Inspector.
    #[inline]
    pub fn cursor(&self) -> InspectorCursor {
        self.cursor
    }

    /// Updates cached cursor shape from [`Inspector::cursor_hint`] and returns
    /// whether it changed.
    pub fn sync_cursor_hint(&mut self) -> bool {
        let next = if !self.mounted {
            InspectorCursor::Default
        } else if self.backdrop_drag.is_some() {
            InspectorCursor::Grabbing
        } else if self.compare.dragging || self.compare.hover_divider {
            InspectorCursor::ResizeEW
        } else if self.cmd.is_open() {
            InspectorCursor::Default
        } else {
            let insp = self.inspector.cursor_hint();
            if insp != InspectorCursor::Default {
                insp
            } else if self.probe.active
                && !self.inspector.is_maximized()
                && !self
                    .inspector
                    .contains_point(self.cursor_pos.0, self.cursor_pos.1)
                && self
                    .field_scope
                    .hit_test(self.cursor_pos.0, self.cursor_pos.1)
                    .is_none()
            {
                InspectorCursor::Crosshair
            } else {
                InspectorCursor::Default
            }
        };
        if next != self.cursor {
            self.cursor = next;
            true
        } else {
            false
        }
    }

    /// Clears transient hover & cursor state when the OS pointer leaves the
    /// window without an active Studio drag so edge-hover cursors never stick.
    pub fn on_cursor_left(&mut self, play: &mut Play) {
        if self.studio_buttons != 0
            || self.backdrop_drag.is_some()
            || self.compare.dragging
            || self.pen_drag.is_some()
        {
            return;
        }
        let mut changed = self.inspector.clear_hover();
        if self.compare.hover_divider {
            self.compare.hover_divider = false;
            changed = true;
        }
        changed |= self.sync_cursor_hint();
        if changed {
            play.wake();
        }
    }

    /// Samples either Universe A (`left`) or Universe B (`right`) under the
    /// live Pixel / Field Probe according to which side of the A/B Wipe Curtain
    /// the probed pixel sits on.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_probe_compare_if_due(
        &mut self,
        suppressed: bool,
        session: &mut Session,
        play: &Play,
        vp: Placement,
        left: (Option<entelechy_kernel::Handle>, &str),
        right: (Option<entelechy_kernel::Handle>, &str),
        now_s: f64,
    ) -> bool {
        if !self.is_active(suppressed)
            || !self.probe.active
            || self.inspector.is_maximized()
            || session.stage_is_active()
        {
            return false;
        }
        let place = play.placed_rect();
        let out_sz = play.output_size();
        let probe_wx = if let Some((lx, _)) = self.probe.locked
            && out_sz.0 > 0
            && place.width > 0.0
        {
            f64::from(place.x + (lx as f32 + 0.5) / out_sz.0 as f32 * place.width)
        } else {
            self.cursor_pos.0
        };
        let on_right = self.compare.is_right_side(probe_wx, vp);
        let (handle_opt, label) = if on_right {
            (right.0.or(left.0), format!("B:{}", right.1))
        } else {
            (left.0.or(right.0), format!("A:{}", left.1))
        };
        let Some(handle) = handle_opt else {
            return false;
        };
        let over_insp = self
            .inspector
            .contains_point(self.cursor_pos.0, self.cursor_pos.1)
            || self
                .field_scope
                .hit_test(self.cursor_pos.0, self.cursor_pos.1)
                .is_some();
        self.probe.sample_if_due(
            session,
            handle,
            out_sz,
            place,
            self.cursor_pos,
            over_insp,
            &label,
            now_s,
        )
    }

    /// Samples the live scene output pixel when the Pixel / Field Probe is armed.
    /// Strictly zero GPU readbacks and zero allocations when `probe.active` is `false`.
    #[inline]
    pub fn sample_probe_if_due(
        &mut self,
        suppressed: bool,
        session: &mut Session,
        play: &Play,
        handle: entelechy_kernel::Handle,
        now_s: f64,
    ) -> bool {
        if !self.is_active(suppressed)
            || !self.probe.active
            || self.inspector.is_maximized()
            || session.stage_is_active()
        {
            return false;
        }
        let place = play.placed_rect();
        let out_sz = play.output_size();
        let over_insp = self
            .inspector
            .contains_point(self.cursor_pos.0, self.cursor_pos.1)
            || self
                .field_scope
                .hit_test(self.cursor_pos.0, self.cursor_pos.1)
                .is_some();
        let source_label = play
            .preview_node()
            .map(|n| format!("preview:{n}"))
            .unwrap_or_else(|| "output".to_owned());
        self.probe.sample_if_due(
            session,
            handle,
            out_sz,
            place,
            self.cursor_pos,
            over_insp,
            &source_label,
            now_s,
        )
    }

    /// Samples the live non-image Typed Field Scope when a non-pixel node is
    /// previewed. Strictly zero GPU readbacks (`dl: 0`) when preview is final
    /// output or an `Image` node.
    #[inline]
    pub fn sample_field_scope_if_due(
        &mut self,
        suppressed: bool,
        session: &mut Session,
        play: &Play,
        now_s: f64,
    ) -> bool {
        if !self.is_active(suppressed) || session.stage_is_active() {
            if self.field_scope.is_active() {
                self.field_scope.reset();
                return true;
            }
            return false;
        }
        self.field_scope.sample_if_due(session, play, now_s)
    }

    /// Resets the tracked cursor hint to [`InspectorCursor::Default`].
    #[inline]
    pub fn reset_cursor(&mut self) {
        self.cursor = InspectorCursor::Default;
    }

    /// Current pointer coordinates in physical window pixels.
    #[inline]
    pub fn cursor_pos(&self) -> (f64, f64) {
        self.cursor_pos
    }

    /// Sets current modifier key flags `(shift, ctrl, alt, meta)`.
    #[inline]
    pub fn set_modifiers(&mut self, shift: bool, ctrl: bool, alt: bool, meta: bool) {
        self.modifiers = (shift, ctrl, alt, meta);
        self.inspector.set_modifiers(shift, ctrl || meta);
        self.inspector.set_alt_held(alt);
    }

    /// Enables or disables touch-ergonomic Studio hit radii & gestures
    /// (called dynamically by touch-capable hosts without affecting desktop mice).
    #[inline]
    pub fn set_touch_mode(&mut self, touch: bool) {
        self.inspector.set_touch_mode(touch);
    }

    /// Whether a Studio text entry field (Command Palette, Node Picker search,
    /// Studio Find bar, inline parameter editor, or `SESSION` console input)
    /// currently holds keyboard focus — signals mobile browsers to summon the
    /// soft virtual keyboard / IME.
    #[inline]
    pub fn wants_text_input(&self, suppressed: bool) -> bool {
        self.is_active(suppressed) && (self.cmd.is_open() || self.inspector.wants_keyboard())
    }

    /// Whether the `GRAPH` canvas is actively open without a text input box
    /// focused, so browser hosts can claim graph hotkeys (`Ctrl+D`/`A`/`Z`/`Y`/`C`/`V`)
    /// without triggering browser bookmarks/select-all or clipboard prompts.
    #[inline]
    pub fn wants_graph_keys(&self, suppressed: bool) -> bool {
        self.is_active(suppressed)
            && self.inspector.is_open()
            && self.inspector.active_tab() == InspectorTab::Graph
            && !self.inspector.is_graph_canvas_solo()
            && !self.cmd.is_open()
            && !self.inspector.wants_keyboard()
    }

    /// Routes a continuous two-finger pan delta `(dx, dy)` into the `GRAPH` canvas.
    pub fn handle_pan(&mut self, dx: f32, dy: f32, suppressed: bool, play: &mut Play) -> bool {
        if !self.is_active(suppressed) || self.cmd.is_open() {
            return false;
        }
        if self.inspector.pan_graph_by(f64::from(dx), f64::from(dy)) {
            play.wake();
            return true;
        }
        false
    }

    /// Routes a continuous pinch-zoom `factor` centered at `(x, y)` into the `GRAPH` canvas.
    pub fn handle_zoom(
        &mut self,
        x: f32,
        y: f32,
        factor: f32,
        suppressed: bool,
        play: &mut Play,
    ) -> bool {
        if !self.is_active(suppressed) || self.cmd.is_open() {
            return false;
        }
        if self
            .inspector
            .zoom_graph_by(f64::from(x), f64::from(y), factor)
        {
            play.wake();
            return true;
        }
        false
    }

    /// Current modifier key flags `(shift, ctrl, alt, meta)`.
    #[inline]
    pub fn modifiers(&self) -> (bool, bool, bool, bool) {
        self.modifiers
    }

    /// Whether a dock-edge resize froze scene evaluation dimensions.
    #[inline]
    pub fn frozen_resize_dims(&self) -> Option<[f32; 2]> {
        self.frozen_resize_dims
    }

    /// Clears any frozen dock-resize dimensions.
    #[inline]
    pub fn clear_frozen_resize_dims(&mut self) {
        self.frozen_resize_dims = None;
    }

    /// Whether an Atom Pen stroke is currently being dragged.
    #[inline]
    pub fn is_pen_dragging(&self) -> bool {
        self.pen_drag.is_some()
    }

    /// Evaluates every staged Multiverse universe and builds the cached stage
    /// HUD + clipped Atom Pen + Studio composite overlay in one shared pass.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_stage_frame(
        &mut self,
        session: &mut Session,
        play: &mut Play,
        view: View,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
        now_s: f64,
        suppressed: bool,
        proto: ProtocolStatus,
        backend_label: &str,
    ) -> StageFrame {
        let mut stage = std::mem::take(&mut self.stage);
        let frame = stage.evaluate_and_compose(
            session,
            play,
            self,
            view,
            win_w,
            win_h,
            scale_px,
            now_s,
            suppressed,
            proto,
            backend_label,
        );
        self.stage = stage;
        frame
    }

    /// Mounts or unmounts Studio cleanly, clearing transient overlays and drags
    /// when unmounted. Returns `true` if mount state changed.
    pub fn set_mounted(&mut self, mounted: bool, session: &mut Session, play: &mut Play) -> bool {
        if self.mounted == mounted {
            return false;
        }
        self.mounted = mounted;
        self.stage.clear_overlay();
        if !mounted {
            self.cmd.close();
            self.inspector.cancel_drags();
            self.cmd_overlay = None;
            self.inspector_overlay = None;
            self.inspector_prev_pixels.clear();
            self.inspector_prev_dims = (0, 0);
            self.inspector_dirty_rows = None;
            self.pen_overlay = None;
            self.pen_drag = None;
            self.backdrop_drag = None;
            self.backdrop_glide = None;
            self.backdrop = BackdropTransform::IDENTITY;
            self.backdrop_rev = self.backdrop_rev.wrapping_add(1);
            self.probe.reset();
            self.compare.reset();
            self.field_scope.reset();
            self.frozen_resize_dims = None;
            self.scene_buttons = 0;
            self.studio_buttons = 0;
            self.cursor = InspectorCursor::Default;
            play.set_selected_node(None);
            play.set_telemetry_active(session, false);
        } else {
            self.pen_overlay = None;
        }
        true
    }

    /// Resets Studio caches and transient UI state after switching scenes.
    pub fn on_scene_switch(&mut self) {
        self.cmd_overlay = None;
        self.inspector_overlay = None;
        self.inspector_prev_pixels.clear();
        self.inspector_prev_dims = (0, 0);
        self.inspector_dirty_rows = None;
        self.pen_overlay = None;
        self.pen_drag = None;
        self.backdrop_drag = None;
        self.backdrop_glide = None;
        self.backdrop = BackdropTransform::IDENTITY;
        self.backdrop_rev = self.backdrop_rev.wrapping_add(1);
        self.probe.reset();
        self.compare.reset();
        self.field_scope.reset();
        self.frozen_resize_dims = None;
        self.scene_buttons = 0;
        self.studio_buttons = 0;
        self.last_mentions_rev = u64::MAX;
        self.stage.clear();
        self.inspector.on_scene_switch();
    }

    /// Exports the human's Studio mount state and Inspector workspace layout
    /// (dock, size, theme, tab, split ratios, collapsed rails, graph mode) so
    /// hosts that switch sessions (such as Web Player on `.entc` drop) preserve
    /// the exact layout identically to Native Rust Player.
    pub fn export_layout_state(&self) -> String {
        let mut out = format!("mounted={}\n", u8::from(self.mounted));
        out.push_str(&self.inspector.export_layout_state());
        out
    }

    /// Restores Studio mount state and Inspector workspace layout previously
    /// exported via [`Self::export_layout_state`].
    pub fn import_layout_state(&mut self, text: &str, session: &mut Session, play: &mut Play) {
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=')
                && k.trim() == "mounted"
            {
                let want = matches!(v.trim(), "1" | "true");
                self.set_mounted(want, session, play);
                break;
            }
        }
        self.inspector.import_layout_state(text);
        self.cmd_overlay = None;
        self.inspector_overlay = None;
        self.inspector_prev_pixels.clear();
        self.inspector_prev_dims = (0, 0);
        self.inspector_dirty_rows = None;
        self.pen_overlay = None;
        self.stage.clear_overlay();
    }

    /// Releases any active drags / modifiers (e.g. on focus loss).
    pub fn on_release(&mut self, play: &mut Play) {
        if self.pen_drag.take().is_some() {
            let _ = play.pen_end();
        }
        self.backdrop_drag = None;
        self.compare.on_release();
        self.compare.hover_divider = false;
        self.inspector.cancel_drags();
        let _ = self.inspector.clear_hover();
        self.frozen_resize_dims = None;
        self.scene_buttons = 0;
        self.studio_buttons = 0;
        self.modifiers = (false, false, false, false);
        self.inspector.set_alt_held(false);
        self.sync_cursor_hint();
    }

    /// Records a completed scene evaluation time (`elapsed_ms`) at host time `now_s`.
    pub fn record_frame_ms(&mut self, elapsed_ms: f32, now_s: f64) {
        self.last_eval_s = Some(now_s);
        self.inspector.record_frame_sample(elapsed_ms);
        if !self.inspector.is_ui_gesture_active() && self.ms_tick_s.is_none_or(|t| now_s - t >= 1.0)
        {
            self.ms_tick_s = Some(now_s);
            self.frame_ms = Some(match self.frame_ms {
                Some(prev) => prev * 0.65 + elapsed_ms * 0.35,
                None => elapsed_ms,
            });
        }
    }

    /// Marks the current Inspector overlay revision as uploaded to the GPU.
    #[inline]
    pub fn mark_inspector_uploaded(&mut self) {
        self.inspector_uploaded_rev = self.inspector_overlay_rev;
    }

    /// Records a tight dirty row band `(y0, y1)` for incremental GPU upload.
    pub fn record_inspector_partial_dirty(&mut self, dirty: (u32, u32)) {
        if self.inspector_uploaded_rev == self.inspector_overlay_rev {
            self.inspector_dirty_rows = Some(dirty);
        } else if let Some((a0, a1)) = self.inspector_dirty_rows {
            self.inspector_dirty_rows = Some((a0.min(dirty.0), a1.max(dirty.1)));
        }
        self.inspector_overlay_rev = self.inspector_overlay_rev.wrapping_add(1).max(1);
    }

    fn sync_prev_inspector_rows(&mut self, panel: &hud::Panel, y0: u32, y1: u32) {
        if self.inspector_prev_dims != (panel.width, panel.height)
            || self.inspector_prev_pixels.len() != panel.pixels.len()
        {
            self.inspector_prev_pixels.clear();
            self.inspector_prev_pixels.extend_from_slice(&panel.pixels);
            self.inspector_prev_dims = (panel.width, panel.height);
            return;
        }
        let stride = panel.width as usize;
        let start = (y0.min(panel.height) as usize).saturating_mul(stride);
        let end = ((y1.min(panel.height) as usize).saturating_mul(stride)).min(panel.pixels.len());
        if start < end {
            self.inspector_prev_pixels[start..end].copy_from_slice(&panel.pixels[start..end]);
        }
    }

    /// Monotonic Inspector overlay revision.
    #[inline]
    pub fn inspector_overlay_rev(&self) -> u64 {
        self.inspector_overlay_rev
    }

    /// Monotonic Inspector user revision delta tracker (returns `true` if the
    /// user mutated Inspector state since the last check).
    pub fn take_inspector_user_changed(&mut self) -> bool {
        let cur = self.inspector.revision();
        let changed = cur != self.last_user_rev;
        self.last_user_rev = cur;
        changed
    }

    /// Cached command-palette / toast panel, if active.
    #[inline]
    pub fn cmd_panel(&self, suppressed: bool) -> Option<&hud::Panel> {
        if self.is_active(suppressed) {
            self.cmd_overlay.as_ref().map(|(_, p)| p)
        } else {
            None
        }
    }

    /// Clears a stale command overlay when closing the palette/toast.
    pub fn clear_stale_cmd_overlay(&mut self) -> bool {
        self.cmd_overlay.take().is_some()
    }

    /// Cached Inspector panel reference + dirty row band, if active.
    #[inline]
    pub fn inspector_ref(&self, suppressed: bool) -> Option<InspectorOverlayRef<'_>> {
        if self.is_active(suppressed) {
            self.inspector_overlay
                .as_ref()
                .map(|(_, panel)| InspectorOverlayRef {
                    panel,
                    rev: self.inspector_overlay_rev,
                    dirty_rows: self.inspector_dirty_rows,
                })
        } else {
            None
        }
    }

    /// Cached composited Atom Pen + multi-layer overlay, if active.
    #[inline]
    pub fn pen_panel(&self) -> Option<(&hud::Panel, u64)> {
        self.pen_overlay
            .as_ref()
            .map(|(_, p)| (p, self.pen_overlay_rev))
    }

    /// Whether the cached pen overlay currently displays an animated mark label.
    #[inline]
    pub fn pen_has_mark_label(&self) -> bool {
        self.pen_overlay
            .as_ref()
            .is_some_and(|(k, _)| k.mark_label.is_some())
    }

    /// Clears the composited pen overlay (e.g. when toggling Studio mount).
    #[inline]
    pub fn clear_pen_overlay(&mut self) {
        self.pen_overlay = None;
    }

    /// Returns the scene presentation viewport taking the docked/maximized
    /// Studio panel into account.
    #[inline]
    pub fn scene_viewport(
        &self,
        suppressed: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
    ) -> Placement {
        if self.is_active(suppressed) {
            self.inspector.scene_viewport(win_w, win_h, scale_px)
        } else {
            Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h,
            }
        }
    }

    /// Returns the Multiverse Stage presentation viewport taking the docked
    /// Studio panel into account.
    #[inline]
    pub fn stage_viewport(
        &self,
        suppressed: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
    ) -> Placement {
        if self.is_active(suppressed) {
            self.inspector.stage_viewport(win_w, win_h, scale_px)
        } else {
            Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h,
            }
        }
    }

    /// Computes the effective scene evaluation [`View`] for one frame:
    /// - Keeps pre-drag dimensions frozen during live dock-edge resizing so heavy
    ///   3D GPU buffers are not reallocated on every pixel of drag.
    /// - When Studio is **maximized** over `CAPSULE`, `GRAPH`, or `SESSION` (100%
    ///   occluding the 3D scene while not replaying), caps the invisible 3D render
    ///   target to a tiny `[160, 90]` instead of wasting full 1080p/1440p GPU
    ///   raytracing behind an opaque full-screen panel — keeping audio & state
    ///   locked at 60 Hz with minimal GPU load. (`DEBUG` keeps full resolution so
    ///   GPU profiling stays truthful.)
    pub fn effective_scene_view(&self, raw_view: View, suppressed: bool, replaying: bool) -> View {
        if !self.is_active(suppressed) {
            return raw_view;
        }
        let win_w = raw_view.window[0].round().max(1.0) as u32;
        let win_h = raw_view.window[1].round().max(1.0) as u32;
        let scale_px = raw_view.scale.round().max(1.0) as u32;
        let window = if let Some(frozen) = self.frozen_resize_dims {
            frozen
        } else if self.inspector.is_maximized()
            && !replaying
            && !matches!(self.inspector.active_tab(), InspectorTab::Debug)
        {
            [
                raw_view.window[0].clamp(1.0, 160.0),
                raw_view.window[1].clamp(1.0, 90.0),
            ]
        } else {
            let vp = self.scene_viewport(suppressed, win_w, win_h, scale_px);
            if vp.width > 0 && vp.height > 0 {
                [vp.width as f32, vp.height as f32]
            } else {
                raw_view.window
            }
        };
        View { window, ..raw_view }
    }

    /// Whether Studio wants continuous UI redraws (open palette/toast, living
    /// graph animation, AI touch flash, or active UI gesture).
    #[inline]
    pub fn wants_ui_redraw(&self, suppressed: bool, paused: bool) -> bool {
        self.is_active(suppressed)
            && (self.cmd.is_open()
                || self.cmd.active_toast().is_some()
                || ((self.inspector.wants_graph_animation()
                    || self.inspector.wants_seam_breathing())
                    && !paused)
                || self.inspector.has_active_flash()
                || self.inspector.is_ui_gesture_active()
                || self.backdrop_glide.is_some()
                || self.backdrop_drag.is_some())
    }

    /// Whether Studio requires an unlocked cursor (drawer, palette, or Atom Pen active).
    #[inline]
    pub fn wants_pointer_free(&self, suppressed: bool, play: &Play) -> bool {
        self.is_active(suppressed)
            && (self.inspector.is_open()
                || self.cmd.is_open()
                || play.pen_active()
                || self.probe.active
                || self.compare.is_active())
    }
}
