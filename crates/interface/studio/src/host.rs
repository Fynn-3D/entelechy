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

    /// Refreshes the command palette / toast overlay panel. Returns `true` if
    /// the cached panel changed.
    pub fn refresh_cmd_overlay(
        &mut self,
        session: &Session,
        suppressed: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
    ) -> bool {
        if !self.is_active(suppressed) {
            return self.cmd_overlay.take().is_some();
        }
        self.cmd.tick_toast();
        if !self.cmd.is_open() && self.cmd.active_toast().is_none() {
            return self.cmd_overlay.take().is_some();
        }
        let st = session.stage_status();
        let key = CmdOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            cmd_rev: self.cmd.revision(),
            focused_branch: st.focused_branch,
            stage_page: st.page,
            total_branches: st.total_branches,
        };
        if self.cmd_overlay.as_ref().is_some_and(|(k, _)| *k == key) {
            return false;
        }
        self.cmd_overlay = self
            .cmd
            .render_panel(session, win_w, win_h, scale_px)
            .map(|p| (key, p));
        true
    }

    /// Refreshes the Studio Inspector overlay panel using:
    /// - Fast-Path 1: living graph animation tick (24 Hz docked; 12 Hz maximized on WASM)
    /// - Fast-Path 2: pure graph canvas interaction (pan / zoom / node drag / hover)
    /// - Full render + exact same-size row-diffing partial dirty-row detector
    ///   (cuts GPU upload bandwidth 10×–70× on hovers, slider scrubs, and drags!)
    #[allow(clippy::too_many_arguments)]
    pub fn refresh_inspector_overlay(
        &mut self,
        session: &mut Session,
        play: &mut Play,
        mut proto: ProtocolStatus,
        backend_label: &str,
        suppressed: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
        now_s: f64,
    ) {
        if !self.is_active(suppressed) {
            self.inspector_overlay = None;
            self.inspector_prev_pixels.clear();
            self.inspector_prev_dims = (0, 0);
            self.inspector_dirty_rows = None;
            play.set_selected_node(None);
            play.set_telemetry_active(session, false);
            return;
        }
        self.inspector.tick();
        {
            let selected_node_str = self.inspector.selected_graph_node();
            if play.attention().selected_node() != selected_node_str {
                play.set_selected_node(selected_node_str.map(str::to_owned));
            }
        }
        let mentions_rev = play.mentions_revision();
        if mentions_rev != self.last_mentions_rev {
            self.last_mentions_rev = mentions_rev;
            self.inspector.sync_mentions(play.attention().mentions());
        }
        play.set_telemetry_active(session, self.inspector.wants_debug_telemetry());

        let host_now = play.now();
        let st = session.stage_status();
        let active_u = active_universe_cow(session, &st.focused_branch);
        if self.inspector.session_universe() != Some(active_u) {
            self.inspector
                .set_session_universe(Some(active_u.to_owned()));
        }
        let selected_node_sig = fnv_opt_str(self.inspector.selected_graph_node());

        let online_now = play.online_agents();
        let busy_rec = play
            .attention()
            .mentions()
            .iter()
            .rev()
            .find(|m| {
                m.role == play::attention::MentionRole::Human
                    && m.status == play::attention::MentionStatus::Working
                    && m.universe
                        .as_deref()
                        .unwrap_or("main")
                        .eq_ignore_ascii_case(active_u)
            })
            .or_else(|| {
                play.attention().mentions().iter().rev().find(|m| {
                    m.role == play::attention::MentionRole::Human
                        && m.status == play::attention::MentionStatus::Working
                })
            });
        let busy_agent_ref: Option<&str> = if let Some(rec) = busy_rec {
            Some(rec.claimed_by.as_deref().unwrap_or(rec.target.as_str()))
        } else {
            online_now
                .iter()
                .find(|a| a.active_intent.is_some())
                .map(|a| a.name.as_str())
        };
        let working_tick = if busy_agent_ref.is_some() || play.attention().has_active_mentions() {
            (host_now * 4.0) as u64
        } else {
            0
        };
        let mut stroke_count = 0u64;
        let mut active_strokes_sig = 0xcbf2_9ce4_8422_2325u64;
        for s in play.attention().strokes() {
            if s.matches_universe(Some(active_u)) {
                stroke_count += 1;
                active_strokes_sig = fnv_bytes(active_strokes_sig, &s.id.to_le_bytes());
            }
        }
        active_strokes_sig ^= stroke_count;

        let mut agents_sig = 0xcbf2_9ce4_8422_2325u64
            ^ (online_now.len() as u64)
            ^ (u64::from(proto.agent_running) << 32);
        for agent in &online_now {
            agents_sig = fnv_bytes(agents_sig, agent.name.as_bytes());
        }
        if let Some(busy) = busy_agent_ref {
            agents_sig = fnv_bytes(agents_sig ^ 0x55AA, busy.as_bytes());
        }
        let scene_sig = session
            .capsule_trust()
            .map(|t| fnv_opt_str(Some(t.title.as_str())))
            .or_else(|| session.graph().map(|g| fnv_opt_str(Some(g.name.as_str()))))
            .unwrap_or(0)
            ^ session.graph().map_or(0, |g| std::ptr::from_ref(g) as u64)
            ^ u64::from(session.last_report().is_some());
        let param_count = session.graph().map_or(0, |g| g.params.len());
        let mut overrides_sig = 0xcbf2_9ce4_8422_2325u64 ^ (session.params().len() as u64);
        for (k, v) in session.params() {
            overrides_sig = fnv_bytes(overrides_sig, k.as_bytes());
            overrides_sig = fnv_value(overrides_sig, v);
        }
        let capsule_sig = session
            .capsule_trust()
            .map(|t| u64::from_le_bytes(t.world_hash[..8].try_into().unwrap_or([0; 8])))
            .or_else(|| {
                session
                    .forked_from()
                    .map(|h| u64::from_le_bytes(h[..8].try_into().unwrap_or([0; 8])) ^ 1)
            })
            .unwrap_or(0);
        let ms_tenths = self.frame_ms.map(|m| (m * 10.0).round() as u32);
        let debug_tick = if self.inspector.wants_debug_telemetry() {
            (now_s * 4.0) as u64
        } else {
            0
        };
        let graph_anim_hz = if cfg!(target_arch = "wasm32") && self.inspector.is_maximized() {
            12.0
        } else {
            24.0
        };
        let graph_tick = if self.inspector.wants_graph_animation() && !play.paused() {
            (now_s * graph_anim_hz) as u64
        } else if self.inspector.wants_seam_breathing() && !play.paused() {
            (now_s * 15.0) as u64
        } else {
            0
        };
        let preview_sig = fnv_opt_str(play.preview_node().map(|n| n.0.as_ref()));
        let pen_active = play.pen_active();
        let pen_color_idx = match play.pen_color() {
            PenColor::Crimson => 0,
            PenColor::Gold => 1,
            PenColor::Cyan => 2,
            PenColor::Emerald => 3,
        };
        let stage_branch_sig = fnv_opt_str(st.focused_branch.as_deref());
        let stage_worlds = st.total_branches.max(1);
        let next_vp = self.scene_viewport(suppressed, win_w, win_h, scale_px);
        let vp_changed = next_vp != self.last_backdrop_vp;
        self.last_backdrop_vp = next_vp;
        let out_sz = play.output_size();
        if out_sz != (0, 0) {
            self.last_output_size = out_sz;
        }
        // Keep panned Backdrop gently inside bounds after OS window resize or Overlay<->Split switch.
        if vp_changed
            && !self.backdrop.is_identity()
            && next_vp.width > 0
            && next_vp.height > 0
            && self.backdrop_glide.is_none()
        {
            let clamped =
                self.backdrop
                    .clamped_in(self.last_output_size.0, self.last_output_size.1, next_vp);
            if clamped != self.backdrop {
                self.backdrop = clamped;
                self.backdrop_rev = self.backdrop_rev.wrapping_add(1);
            }
        }
        let backdrop_zoom_pct = self.backdrop_zoom_pct(suppressed);
        let key = InspectorOverlayKey {
            base: InspectorStaticKey {
                width: win_w,
                height: win_h,
                scale: scale_px,
                chrome_rev: self.inspector.chrome_revision(),
                theme: self.inspector.theme(),
                open: self.inspector.is_open(),
                paused: play.paused(),
                resting: play.resting(),
                fullscreen: self.fullscreen,
                serving: proto.serving,
                listen_sig: fnv_opt_str(proto.listen_addr.as_deref()),
                ms_tenths,
                debug_tick,
                working_tick,
                preview_sig,
                pen_active,
                pen_color_idx,
                mentions_rev,
                active_strokes_sig,
                selected_node_sig,
                agents_sig,
                stage_branch_sig,
                stage_worlds,
                scene_sig,
                param_count,
                overrides_sig,
                capsule_sig,
                backdrop_zoom_pct,
                probe_rev: self.probe.rev(),
                compare_rev: self.compare.rev(),
                field_scope_rev: self.field_scope.rev(),
                wave_rev: if self.inspector.is_open()
                    && self.inspector.active_tab() == InspectorTab::Debug
                {
                    self.inspector.frame_wave_rev()
                } else {
                    0
                },
            },
            canvas_rev: self.inspector.canvas_revision(),
            graph_tick,
        };
        if self
            .inspector_overlay
            .as_ref()
            .is_some_and(|(k, _)| *k == key)
        {
            return;
        }
        let anim_time = if play.paused() {
            play.time() as f32
        } else {
            now_s as f32
        };

        // Fast-Path 1 & 2: living dataflow tick or pure graph canvas interaction.
        if let Some((prev_key, mut panel)) = self.inspector_overlay.take() {
            if prev_key.base == key.base
                && prev_key.canvas_rev == key.canvas_rev
                && prev_key.graph_tick != key.graph_tick
                && let Some(dirty) = self
                    .inspector
                    .render_graph_animation_only(&mut panel, anim_time)
                    .or_else(|| {
                        self.inspector
                            .render_seam_breathing_only(&mut panel, anim_time)
                    })
            {
                self.sync_prev_inspector_rows(&panel, dirty.0, dirty.1);
                self.record_inspector_partial_dirty(dirty);
                self.inspector_overlay = Some((key, panel));
                return;
            }
            if prev_key.base == key.base && prev_key.canvas_rev != key.canvas_rev {
                let info = InspectorFrameInfo {
                    preview_node: play.preview_node().map(ToString::to_string),
                    stats: play.stats_snapshot(),
                    anim_time,
                    backdrop_zoom_pct,
                    ..Default::default()
                };
                if let Some(dirty) = self
                    .inspector
                    .render_graph_canvas_only(&mut panel, session, &info)
                {
                    self.sync_prev_inspector_rows(&panel, dirty.0, dirty.1);
                    self.record_inspector_partial_dirty(dirty);
                    self.inspector_overlay = Some((key, panel));
                    return;
                }
            }
            self.inspector_overlay = Some((prev_key, panel));
        }

        // Only allocate owned strings/vectors when a full panel repaint is needed.
        proto.online_agents = online_now.iter().map(|a| a.name.clone()).collect();
        if let Some(busy_rec) = busy_rec {
            proto.busy_agent = busy_rec
                .claimed_by
                .clone()
                .or_else(|| Some(busy_rec.target.clone()));
            proto.busy_progress = busy_rec.progress.clone();
            proto.busy_elapsed_s = Some((host_now - busy_rec.at).max(0.0).floor() as u32);
        } else if let Some(busy_a) = online_now.iter().find(|a| a.active_intent.is_some()) {
            proto.busy_agent = Some(busy_a.name.clone());
            proto.busy_progress = busy_a.progress.clone();
            proto.busy_elapsed_s = None;
        }
        let active_strokes: Vec<u64> = play
            .attention()
            .strokes()
            .iter()
            .filter(|s| s.matches_universe(Some(active_u)))
            .map(|s| s.id)
            .collect();
        let selected_node = self.inspector.selected_graph_node().map(str::to_owned);
        let scene_name = session
            .capsule_trust()
            .map(|t| t.title.clone())
            .or_else(|| session.graph().map(|g| g.name.clone()))
            .unwrap_or_else(|| "entelechy".to_owned());
        let info = InspectorFrameInfo {
            title: scene_name,
            backend: backend_label.to_owned(),
            frame_ms: self.frame_ms,
            paused: play.paused(),
            resting: play.resting(),
            fullscreen: self.fullscreen,
            protocol: proto,
            stats: play.stats_snapshot(),
            preview_node: play.preview_node().map(ToString::to_string),
            pen_active,
            pen_color_idx,
            active_strokes,
            selected_node,
            mentions: play.attention().mentions().iter().cloned().collect(),
            stage_branch: st.focused_branch.unwrap_or_else(|| "main".to_owned()),
            stage_worlds,
            anim_time,
            host_now,
            backdrop_zoom_pct,
            probe_active: self.probe.active,
            probe_locked: self.probe.locked.is_some(),
            probe_sample: self.probe.sample.clone(),
            compare_branches: self
                .compare
                .branches()
                .map(|(a, b)| (a.to_owned(), b.to_owned())),
            field_scope: self.field_scope.snapshot.clone(),
        };
        let mut panel = self
            .inspector_overlay
            .take()
            .map(|(_, p)| p)
            .unwrap_or_default();
        self.inspector
            .render_into_panel(&mut panel, session, &info, win_w, win_h, scale_px);
        if panel.width == 0 || panel.height == 0 {
            self.inspector_overlay = None;
            self.inspector_prev_pixels.clear();
            self.inspector_prev_dims = (0, 0);
            self.inspector_dirty_rows = None;
            return;
        }
        // Compute tight changed row band when panel dimensions stayed identical
        // (hovers, slider scrubs, scrollbar/splitter drags), slashing GPU upload
        // bandwidth 10x–70x across BOTH Native Player and Web Player.
        let same_dims = self.inspector_prev_dims == (panel.width, panel.height)
            && self.inspector_prev_pixels.len() == panel.pixels.len()
            && self.inspector_uploaded_rev == self.inspector_overlay_rev;
        if same_dims {
            let stride = panel.width as usize;
            let h = panel.height as usize;
            let mut y0 = 0usize;
            while y0 < h {
                let off = y0 * stride;
                if panel.pixels[off..off + stride] != self.inspector_prev_pixels[off..off + stride]
                {
                    break;
                }
                y0 += 1;
            }
            if y0 == h {
                self.inspector_overlay = Some((key, panel));
                return;
            }
            let mut y1 = h;
            while y1 > y0 {
                let off = (y1 - 1) * stride;
                if panel.pixels[off..off + stride] != self.inspector_prev_pixels[off..off + stride]
                {
                    break;
                }
                y1 -= 1;
            }
            let start = y0 * stride;
            let end = y1 * stride;
            self.inspector_prev_pixels[start..end].copy_from_slice(&panel.pixels[start..end]);
            self.record_inspector_partial_dirty((y0 as u32, y1 as u32));
            self.inspector_overlay = Some((key, panel));
        } else {
            self.inspector_prev_pixels.clear();
            self.inspector_prev_pixels.extend_from_slice(&panel.pixels);
            self.inspector_prev_dims = (panel.width, panel.height);
            self.inspector_overlay_rev = self.inspector_overlay_rev.wrapping_add(1).max(1);
            self.inspector_dirty_rows = None;
            self.inspector_overlay = Some((key, panel));
        }
    }

    /// Refreshes the full-window composited Atom Pen + HUD + Inspector + Command
    /// Palette overlay only when multiple layers overlap or Atom Pen strokes/marks
    /// are visible.
    #[allow(clippy::too_many_arguments)]
    pub fn refresh_pen_overlay(
        &mut self,
        session: &Session,
        play: &Play,
        suppressed: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
        place: impl Into<PlacedRect>,
        out_sz: (u32, u32),
    ) {
        if suppressed || win_w == 0 || win_h == 0 {
            self.pen_overlay = None;
            return;
        }
        let place = place.into();
        let active_u = active_universe_name(session);
        let now_s = play.now();
        let mark_label_info = play
            .attention()
            .active_mark_rect(&place, out_sz, now_s)
            .and_then(|active| {
                let label = play.attention().mark(now_s)?.label.as_ref()?.clone();
                Some((active, label))
            });
        let mark_label_sig = mark_label_info.as_ref().map(|(m, label)| {
            (
                m.x.round() as i32,
                m.y.round() as i32,
                (m.alpha * 32.0).round() as u8,
                label.clone(),
            )
        });
        let need_probe = self.is_active(suppressed)
            && self.probe.active
            && self.probe.sample.is_some()
            && !self.inspector.is_maximized()
            && !session.stage_is_active();
        let need_compare = self.is_active(suppressed)
            && self.compare.is_active()
            && !session.stage_is_active()
            && !self.inspector.is_maximized();
        let need_field_scope = self.is_active(suppressed)
            && self.field_scope.is_active()
            && !session.stage_is_active()
            && !self.inspector.is_maximized()
            && !(self.inspector.is_open() && self.inspector.active_tab() == InspectorTab::Debug);
        let need_pen = play.pen_active()
            || play.attention().has_strokes_for(active_u.as_deref())
            || mark_label_sig.is_some();
        let has_insp = self.inspector_ref(suppressed).is_some();
        let has_hud = play.panel().is_some();
        let has_cmd = self.cmd_panel(suppressed).is_some();
        let need_composite = need_pen
            || need_probe
            || need_compare
            || need_field_scope
            || (has_insp && (has_hud || has_cmd));
        if !need_field_scope {
            self.field_scope.clear_canvas_hits();
        }
        if !need_composite {
            self.pen_overlay = None;
            return;
        }
        let hud_sig = play
            .panel()
            .map(|p| (p.width, p.height, panel_sig(&p.pixels)));
        let cmd_rev = if self.is_active(suppressed) {
            self.cmd.revision()
        } else {
            0
        };
        let insp_rev = if self.is_active(suppressed) {
            self.inspector_overlay_rev
        } else {
            0
        };
        let key = PenOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            place: [
                place.x.round() as i32,
                place.y.round() as i32,
                place.width.round() as i32,
                place.height.round() as i32,
            ],
            pen_rev: play.pen_revision(),
            universe: active_u.clone(),
            cmd_rev,
            has_cmd,
            insp_rev,
            has_insp,
            hud_sig,
            mark_label: mark_label_sig,
            probe_rev: if need_probe { self.probe.rev() } else { 0 },
            compare_rev: if need_compare { self.compare.rev() } else { 0 },
            field_scope_rev: if need_field_scope {
                self.field_scope.rev()
            } else {
                0
            },
        };
        if self.pen_overlay.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        let mut panel = self.pen_overlay.take().map(|(_, p)| p).unwrap_or_default();
        hud::reset_panel(&mut panel, win_w, win_h, 0, false, Some((0, 0)));
        let att = play.attention();
        let mut count = 0usize;
        for stroke in att.strokes() {
            if !stroke.matches_universe(active_u.as_deref()) {
                continue;
            }
            count += 1;
            let pts: Vec<(f32, f32)> = stroke
                .points
                .iter()
                .map(|pt| pt.to_window_rect(place))
                .collect();
            hud::draw_stroke_keyed(
                &mut panel,
                &pts,
                stroke.closed,
                stroke.color.rgb24(),
                scale_px,
                Some(stroke.id),
                None,
            );
        }
        if let Some(active) = att.active_stroke() {
            let matches = match (active.universe.as_deref(), active_u.as_deref()) {
                (Some(mine), Some(u)) => mine == u,
                (None, Some("main")) | (None, None) | (Some(_), None) => true,
                (None, Some(_)) => false,
            };
            if matches {
                let pts: Vec<(f32, f32)> = active
                    .points
                    .iter()
                    .map(|pt| pt.to_window_rect(place))
                    .collect();
                hud::draw_stroke_keyed(
                    &mut panel,
                    &pts,
                    false,
                    active.color.rgb24(),
                    scale_px,
                    None,
                    None,
                );
            }
        }
        if let Some((active, label)) = &mark_label_info {
            hud::draw_mark_label_keyed(
                &mut panel,
                active.x,
                active.y,
                active.radius,
                active.alpha,
                label,
                scale_px,
                None,
            );
        }
        if play.pen_active() {
            let pill = hud::pen_status_pill(
                play.pen_color().as_str(),
                play.pen_color().rgb24(),
                count,
                win_w,
                win_h,
                scale_px,
            );
            hud::stamp_panel_keyed(&mut panel, &pill);
        }
        if need_compare {
            let vp = self.scene_viewport(suppressed, win_w, win_h, scale_px);
            self.compare
                .draw_overlay(&mut panel, vp, scale_px, self.inspector.theme());
        }
        if need_field_scope {
            let vp = self.scene_viewport(suppressed, win_w, win_h, scale_px);
            self.field_scope
                .draw_canvas_overlay(&mut panel, vp, scale_px, self.inspector.theme());
        }
        if need_probe {
            self.probe.draw_canvas_overlay(
                &mut panel,
                place,
                out_sz,
                win_w,
                win_h,
                scale_px,
                self.inspector.theme(),
            );
        }
        if let Some(hud_panel) = play.panel() {
            hud::stamp_panel_keyed(&mut panel, hud_panel);
        }
        if let Some((_, insp_panel)) = &self.inspector_overlay
            && self.is_active(suppressed)
        {
            hud::stamp_panel_alpha(&mut panel, insp_panel);
        }
        if let Some((_, cmd_panel)) = &self.cmd_overlay
            && self.is_active(suppressed)
        {
            hud::stamp_panel_keyed(&mut panel, cmd_panel);
        }
        self.pen_overlay_rev = self.pen_overlay_rev.wrapping_add(1).max(1);
        self.pen_overlay = Some((key, panel));
    }

    /// Resolves the single topmost overlay to hand to a GPU presenter.
    pub fn resolve_overlay<'a>(
        &'a self,
        play: &'a Play,
        suppressed: bool,
    ) -> Option<ResolvedOverlay<'a>> {
        if let Some((panel, rev)) = self.pen_panel() {
            return Some(ResolvedOverlay {
                pixels: &panel.pixels,
                width: panel.width,
                height: panel.height,
                centered: false,
                origin: Some((0, 0)),
                keyed: true,
                revision: Some(rev),
                dirty_rows: None,
            });
        }
        if let Some(insp) = self.inspector_ref(suppressed)
            && self.cmd_panel(suppressed).is_none()
            && play.panel().is_none()
        {
            return Some(ResolvedOverlay {
                pixels: &insp.panel.pixels,
                width: insp.panel.width,
                height: insp.panel.height,
                centered: false,
                origin: insp.panel.origin,
                keyed: true,
                revision: Some(insp.rev),
                dirty_rows: insp.dirty_rows,
            });
        }
        let panel = self.cmd_panel(suppressed).or_else(|| play.panel())?;
        Some(ResolvedOverlay {
            pixels: &panel.pixels,
            width: panel.width,
            height: panel.height,
            centered: panel.centered,
            origin: panel.origin,
            keyed: false,
            revision: None,
            dirty_rows: None,
        })
    }

    /// Stamps active Studio / Atom Pen / HUD overlays into a CPU framebuffer.
    pub fn stamp_cpu_pixels(
        &self,
        play: &Play,
        suppressed: bool,
        pixels: &mut [u32],
        width: u32,
        height: u32,
    ) {
        if let Some(mark) = play.active_reticle() {
            hud::stamp_reticle(mark, pixels, width, height);
        }
        if let Some((panel, _)) = self.pen_panel() {
            hud::stamp_keyed(panel, pixels, width, height);
            return;
        }
        if let Some(panel) = play.panel() {
            hud::stamp(panel, pixels, width, height);
        }
        if let Some(insp) = self.inspector_ref(suppressed) {
            hud::stamp_keyed(insp.panel, pixels, width, height);
        }
        if let Some(panel) = self.cmd_panel(suppressed) {
            hud::stamp(panel, pixels, width, height);
        }
    }

    /// Routes pointer movement through Atom Pen / Command Palette / Inspector,
    /// honoring strict per-button capture so neither Studio drags leak into the
    /// live scene nor live-scene drags get hijacked when crossing over Studio.
    pub fn handle_pointer(
        &mut self,
        x: f32,
        y: f32,
        suppressed: bool,
        session: &mut Session,
        play: &mut Play,
    ) -> Option<InspectorAction> {
        self.cursor_pos = (f64::from(x), f64::from(y));
        if suppressed {
            self.scene_buttons = 0;
            self.studio_buttons = 0;
            return None;
        }
        // If a drag originated in the live scene, keep all pointer motion with
        // the scene until its buttons are released so Studio never steals focus.
        if self.scene_buttons != 0 {
            return Some(InspectorAction::PassThrough);
        }
        // Active Blender-style Player Backdrop drag (`Alt+Middle` anywhere or
        // `Alt+Left` on bare Player area) pans the backdrop smoothly 1:1.
        if let Some((sx, sy, spx, spy, _)) = self.backdrop_drag {
            let next = BackdropTransform {
                pan_x: spx + (f64::from(x) - sx) as f32,
                pan_y: spy + (f64::from(y) - sy) as f32,
                zoom: self.backdrop.zoom,
            };
            self.set_backdrop_transform(next);
            self.sync_cursor_hint();
            play.wake();
            return Some(InspectorAction::BackdropChanged);
        }
        if self.is_active(suppressed) && self.compare.is_active() && !self.inspector.is_maximized()
        {
            let vp = if self.last_backdrop_vp.width > 0 && self.last_backdrop_vp.height > 0 {
                self.last_backdrop_vp
            } else {
                let w = play.attention().window();
                Placement {
                    x: 0,
                    y: 0,
                    width: w[0].round().max(1.0) as u32,
                    height: w[1].round().max(1.0) as u32,
                }
            };
            let cmp_scale = self.compare.last_scale();
            let over_insp = self.inspector.contains_point(f64::from(x), f64::from(y));
            if self.compare.dragging {
                let _ = self
                    .compare
                    .on_pointer_move(f64::from(x), f64::from(y), vp, cmp_scale);
                self.sync_cursor_hint();
                play.wake();
                return Some(InspectorAction::BackdropChanged);
            } else if !over_insp
                && self
                    .compare
                    .on_pointer_move(f64::from(x), f64::from(y), vp, cmp_scale)
            {
                self.sync_cursor_hint();
                play.wake();
            }
        }
        if let Some((place, out_size)) = self.pen_drag {
            let [ox, oy] = play::to_output_rect(place, x, y, out_size.0, out_size.1);
            let inside = place.width > 0.0
                && place.height > 0.0
                && x >= place.x
                && y >= place.y
                && x < place.x + place.width
                && y < place.y + place.height;
            let pt = play::attention::AttentionPoint::from_output(ox, oy, out_size, inside);
            play.pen_move_at(pt);
            return Some(InspectorAction::Consumed);
        }
        if self.is_active(suppressed) {
            if self.cmd.is_open() {
                let _ = self.inspector.clear_hover();
                self.sync_cursor_hint();
                return Some(InspectorAction::Consumed);
            }
            let action = self.inspector.on_cursor_moved(
                f64::from(x),
                f64::from(y),
                self.modifiers.0,
                session,
            );
            self.sync_cursor_hint();
            if action != InspectorAction::PassThrough {
                return Some(action);
            }
        }
        // If a drag originated inside Studio (scrollbar, slider, resize edge,
        // splitter, or button), never leak pointer motion into the scene.
        if self.studio_buttons != 0 || play.pen_active() {
            return Some(InspectorAction::Consumed);
        }
        if self.is_active(suppressed) && self.probe.active && self.probe.locked.is_none() {
            play.wake();
            return Some(InspectorAction::Consumed);
        }
        Some(InspectorAction::PassThrough)
    }

    /// Routes a mouse button press/release through Command Palette, Inspector,
    /// dock-resize freezing, Atom Pen (single-universe & Multiverse tiles), and
    /// Multiverse Stage tile focus/double-click zoom, preserving strict
    /// per-button ownership capture from press through release.
    #[allow(clippy::too_many_arguments)]
    pub fn handle_button(
        &mut self,
        which: u8,
        down: bool,
        suppressed: bool,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
        fallback_size: (u32, u32),
        now_s: f64,
        proto: &ProtocolStatus,
        session: &mut Session,
        play: &mut Play,
    ) -> StudioButtonResult {
        if suppressed {
            self.scene_buttons = 0;
            self.studio_buttons = 0;
            return StudioButtonResult::PassThrough;
        }
        let bit = 1u8.checked_shl(u32::from(which)).unwrap_or(0);
        let active = self.is_active(suppressed);

        // 1. Release of a button captured by the live scene MUST always reach
        //    the scene even if the pointer moved inside the Studio panel.
        if !down && (self.scene_buttons & bit) != 0 {
            self.scene_buttons &= !bit;
            return StudioButtonResult::PassThrough;
        }

        // 2. Release of a button captured by Studio MUST always finish inside
        //    Studio and NEVER leak an orphan mouse-up into the scene.
        if !down && (self.studio_buttons & bit) != 0 {
            self.studio_buttons &= !bit;
            if self.backdrop_drag.is_some_and(|(_, _, _, _, b)| b == which) {
                self.backdrop_drag = None;
                self.sync_cursor_hint();
                return StudioButtonResult::Inspector(InspectorAction::BackdropChanged);
            }
            if which == 0 && self.compare.on_release() {
                self.sync_cursor_hint();
                return StudioButtonResult::Inspector(InspectorAction::BackdropChanged);
            }
            if which == 0 && self.pen_drag.take().is_some() {
                let _ = play.pen_end();
                return StudioButtonResult::Inspector(InspectorAction::Consumed);
            }
            if active && self.pen_drag.is_none() {
                let btn = match which {
                    0 => InspectorMouseButton::Left,
                    2 => InspectorMouseButton::Middle,
                    _ => InspectorMouseButton::Right,
                };
                let action = self.inspector.on_mouse_button(
                    self.cursor_pos.0,
                    self.cursor_pos.1,
                    false,
                    btn,
                    session,
                    proto,
                );
                if !self.inspector.is_resizing_dock() {
                    self.frozen_resize_dims = None;
                }
                self.sync_cursor_hint();
                let final_action = if action == InspectorAction::PassThrough {
                    InspectorAction::Consumed
                } else {
                    action
                };
                return StudioButtonResult::Inspector(final_action);
            }
            return StudioButtonResult::Inspector(InspectorAction::Consumed);
        }

        // 3. Secondary press while the live scene already owns a drag stays with the scene.
        if down && self.scene_buttons != 0 {
            self.scene_buttons |= bit;
            return StudioButtonResult::PassThrough;
        }

        // 4. Secondary press while Studio already owns a drag stays isolated in Studio.
        if down && self.studio_buttons != 0 {
            self.studio_buttons |= bit;
            if active && self.pen_drag.is_none() {
                let btn = match which {
                    0 => InspectorMouseButton::Left,
                    2 => InspectorMouseButton::Middle,
                    _ => InspectorMouseButton::Right,
                };
                let action = self.inspector.on_mouse_button(
                    self.cursor_pos.0,
                    self.cursor_pos.1,
                    true,
                    btn,
                    session,
                    proto,
                );
                self.sync_cursor_hint();
                let final_action = if action == InspectorAction::PassThrough {
                    InspectorAction::Consumed
                } else {
                    action
                };
                return StudioButtonResult::Inspector(final_action);
            }
            return StudioButtonResult::Inspector(InspectorAction::Consumed);
        }

        let res = if active && down && self.cmd.is_open() {
            self.cmd.close();
            play.wake();
            StudioButtonResult::Inspector(InspectorAction::Consumed)
        } else if active
            && down
            && which == 1
            && !self.inspector.is_open()
            && !self.backdrop.is_identity()
            && self
                .inspector
                .contains_point(self.cursor_pos.0, self.cursor_pos.1)
        {
            // Right-clicking the collapsed corner mini-pill (`bg 240% · ...`)
            // smoothly resets Backdrop back to 100% Fit without opening Studio.
            self.glide_backdrop_reset();
            play.wake();
            StudioButtonResult::Inspector(InspectorAction::BackdropChanged)
        } else if self.backdrop_visible(suppressed)
            && down
            && self.modifiers.2
            && !self.modifiers.1
            && !self.modifiers.3
            && !session.stage_is_active()
            && (which == 2
                || (which == 0
                    && !self
                        .inspector
                        .contains_point(self.cursor_pos.0, self.cursor_pos.1)))
        {
            // Blender Compositor Backdrop pan: `Alt+Middle-Drag` works anywhere
            // (even straight through translucent Studio/Node Graph), and
            // `Alt+Left-Drag` works on bare Player area outside Studio.
            let vp = self.scene_viewport(suppressed, win_w, win_h, scale_px);
            self.last_backdrop_vp = vp;
            if vp.width == 0 || vp.height == 0 {
                StudioButtonResult::PassThrough
            } else {
                self.backdrop_glide = None;
                self.backdrop_drag = Some((
                    self.cursor_pos.0,
                    self.cursor_pos.1,
                    self.backdrop.pan_x,
                    self.backdrop.pan_y,
                    which,
                ));
                self.sync_cursor_hint();
                play.wake();
                StudioButtonResult::Inspector(InspectorAction::BackdropChanged)
            }
        } else if !down && which == 0 && self.pen_drag.take().is_some() {
            let _ = play.pen_end();
            StudioButtonResult::Inspector(InspectorAction::Consumed)
        } else if active && self.pen_drag.is_none() {
            let was_resizing = self.inspector.is_resizing_dock();
            let pre_resize_dims = if !was_resizing && down {
                let vp = self.scene_viewport(suppressed, win_w, win_h, scale_px);
                Some(if vp.width > 0 && vp.height > 0 {
                    [vp.width as f32, vp.height as f32]
                } else {
                    [win_w as f32, win_h as f32]
                })
            } else {
                None
            };
            let btn = match which {
                0 => InspectorMouseButton::Left,
                2 => InspectorMouseButton::Middle,
                _ => InspectorMouseButton::Right,
            };
            let action = self.inspector.on_mouse_button(
                self.cursor_pos.0,
                self.cursor_pos.1,
                down,
                btn,
                session,
                proto,
            );
            if self.inspector.is_resizing_dock() {
                if !was_resizing {
                    self.frozen_resize_dims = pre_resize_dims;
                }
            } else {
                self.frozen_resize_dims = None;
            }
            self.sync_cursor_hint();
            if action != InspectorAction::PassThrough {
                StudioButtonResult::Inspector(action)
            } else {
                StudioButtonResult::PassThrough
            }
        } else {
            StudioButtonResult::PassThrough
        };

        let res = if res != StudioButtonResult::PassThrough {
            res
        } else if active
            && self.field_scope.is_active()
            && !self.inspector.is_maximized()
            && !(self.inspector.is_open() && self.inspector.active_tab() == InspectorTab::Debug)
            && down
            && which == 0
            && !session.stage_is_active()
            && let Some(hit) = self
                .field_scope
                .hit_test(self.cursor_pos.0, self.cursor_pos.1)
        {
            match hit {
                crate::field_scope::FieldScopeHit::Close => {
                    play.set_preview_node(session, None);
                    self.field_scope.reset();
                    self.cmd.show_toast("preview: final output", false);
                }
                crate::field_scope::FieldScopeHit::SlicePrev => {
                    if self.field_scope.step_volume_slice(-1) {
                        let _ = self.field_scope.sample_if_due(session, play, now_s);
                    }
                }
                crate::field_scope::FieldScopeHit::SliceNext => {
                    if self.field_scope.step_volume_slice(1) {
                        let _ = self.field_scope.sample_if_due(session, play, now_s);
                    }
                }
                crate::field_scope::FieldScopeHit::Body => {}
            }
            play.wake();
            StudioButtonResult::Inspector(InspectorAction::Consumed)
        } else if active
            && self.compare.is_active()
            && !self.inspector.is_maximized()
            && down
            && which == 0
            && !session.stage_is_active()
        {
            let vp = self.scene_viewport(suppressed, win_w, win_h, scale_px);
            self.last_backdrop_vp = vp;
            if let Some(hit) =
                self.compare
                    .on_press(self.cursor_pos.0, self.cursor_pos.1, vp, scale_px, now_s)
            {
                if hit == crate::compare::CompareHit::Close {
                    self.cmd.show_toast("A/B compare: closed", false);
                } else if hit == crate::compare::CompareHit::Swap
                    && let Some((a, b)) = self.compare.branches()
                {
                    self.cmd
                        .show_toast(format!("A/B compare: {a} | {b}"), false);
                }
                self.sync_cursor_hint();
                play.wake();
                StudioButtonResult::Inspector(InspectorAction::BackdropChanged)
            } else {
                StudioButtonResult::PassThrough
            }
        } else if active
            && self.probe.active
            && down
            && !session.stage_is_active()
            && !play.pen_active()
        {
            match which {
                0 => {
                    let place = play.placed_rect();
                    let out_sz = play.output_size();
                    if let Some((px, py)) = crate::probe::PixelProbe::window_to_pixel(
                        self.cursor_pos.0,
                        self.cursor_pos.1,
                        place,
                        out_sz,
                    ) {
                        self.probe.lock_at(px, py);
                        self.cmd
                            .show_toast(format!("probe pinned at ({px}, {py})"), false);
                        play.wake();
                    }
                    StudioButtonResult::Inspector(InspectorAction::Consumed)
                }
                1 => {
                    if self.probe.unlock() {
                        self.cmd.show_toast("probe unpinned (live hover)", false);
                    } else {
                        self.probe.set_active(false);
                        self.cmd.show_toast("pixel probe: off", false);
                    }
                    self.sync_cursor_hint();
                    play.wake();
                    StudioButtonResult::Inspector(InspectorAction::Consumed)
                }
                _ => StudioButtonResult::PassThrough,
            }
        } else if play.pen_active() {
            let mut pen_res = StudioButtonResult::Inspector(InspectorAction::Consumed);
            match (which, down) {
                (0, true) => {
                    let target = if let Some(hit) = self.stage.pen_target_at(
                        self.cursor_pos.0,
                        self.cursor_pos.1,
                        session,
                        fallback_size,
                    ) {
                        Some((
                            PlacedRect::from(hit.image),
                            hit.size,
                            hit.universe,
                            hit.focus_changed,
                        ))
                    } else {
                        let sz = if fallback_size != (0, 0) {
                            fallback_size
                        } else {
                            play.output_size()
                        };
                        Some((play.placed_rect(), sz, active_universe_name(session), false))
                    };
                    if let Some((place, sz, u, focus_changed)) = target
                        && place.width > 0.0
                        && place.height > 0.0
                    {
                        let [ox, oy] = play::to_output_rect(
                            place,
                            self.cursor_pos.0 as f32,
                            self.cursor_pos.1 as f32,
                            sz.0,
                            sz.1,
                        );
                        let pt = play::attention::AttentionPoint::from_output(ox, oy, sz, true);
                        self.pen_drag = Some((place, sz));
                        play.pen_begin_at(pt, u);
                        if focus_changed {
                            pen_res = StudioButtonResult::PenFocusedStage;
                        }
                    }
                }
                (1, true) => {
                    let u = active_universe_name(session);
                    if play.pen_undo(u.as_deref()) && active {
                        self.cmd.show_toast("pen: undone latest stroke", false);
                    }
                }
                _ => {}
            }
            pen_res
        } else if down && which == 0 {
            match self.stage.handle_tile_click(
                self.cursor_pos.0,
                self.cursor_pos.1,
                now_s,
                session,
                play,
            ) {
                StageClickOutcome::Focused(idx) => StudioButtonResult::StageFocused(idx),
                StageClickOutcome::ToggledZoom(idx) => StudioButtonResult::StageToggledZoom(idx),
                StageClickOutcome::NotHit | StageClickOutcome::FocusedAlready(_) => {
                    StudioButtonResult::PassThrough
                }
            }
        } else {
            StudioButtonResult::PassThrough
        };

        if down {
            if res == StudioButtonResult::PassThrough {
                self.scene_buttons |= bit;
            } else {
                self.studio_buttons |= bit;
            }
        }
        res
    }

    /// Routes mouse wheel scrolling through Command Palette / Inspector / Pen,
    /// honoring active pointer button captures.
    pub fn handle_wheel(
        &mut self,
        y: f32,
        suppressed: bool,
        session: &mut Session,
        play: &Play,
    ) -> Option<InspectorAction> {
        if suppressed {
            return None;
        }
        if self.scene_buttons != 0 {
            return Some(InspectorAction::PassThrough);
        }
        if self.studio_buttons != 0 {
            return Some(InspectorAction::Consumed);
        }
        if self.is_active(suppressed) {
            if self.cmd.is_open() {
                let _ = self.inspector.clear_hover();
                self.sync_cursor_hint();
                return Some(InspectorAction::Consumed);
            }
            // Blender Compositor Backdrop zoom: `Alt+Wheel` anywhere except
            // directly over a parameter slider row (where `Alt+Wheel` nudges values)
            // or when Player is occluded by a maximized Studio panel.
            if self.backdrop_visible(suppressed)
                && self.modifiers.2
                && !self.modifiers.1
                && !self.modifiers.3
                && !session.stage_is_active()
                && !self.inspector.is_hovering_param_row()
                && y.abs() > 1e-4
            {
                let factor = if y > 0.0 { 1.15_f32 } else { 1.0 / 1.15 };
                self.zoom_backdrop_at_cursor(factor, play);
                return Some(InspectorAction::BackdropChanged);
            }
            let action = self.inspector.on_wheel(
                self.cursor_pos.0,
                self.cursor_pos.1,
                y,
                self.modifiers.0,
                session,
            );
            if action != InspectorAction::PassThrough {
                return Some(action);
            }
        }
        if play.pen_active() {
            return Some(InspectorAction::Consumed);
        }
        Some(InspectorAction::PassThrough)
    }

    /// Routes IME committed text through Command Palette, Inspector, or Atom Pen.
    pub fn handle_typed_ime(&mut self, typed: &str, suppressed: bool, play: &mut Play) -> bool {
        if suppressed {
            return false;
        }
        if self.is_active(suppressed) {
            if self.cmd.is_open() {
                self.cmd.insert_text(typed);
                play.wake();
                return true;
            }
            if self.inspector.insert_ime_text(typed) {
                play.wake();
                return true;
            }
        }
        play.pen_active()
    }

    /// Unified keyboard router shared by Native Rust Player and Web Player:
    /// handles `Shift+F12`, `F12`/`Ctrl+\`, `F10`, `F1`/`Ctrl+K`/`Ctrl+P`,
    /// `Ctrl+F`, Command Palette keys, Inspector keyboard focus, `F4` Atom Pen
    /// and pen hotkeys, `:` Command Palette open, and Multiverse Stage hotkeys
    /// (`F2`, `F3`, `PageUp`/`PageDown`/`Ctrl+[`/`Ctrl+]`, `Ctrl+1..9`).
    #[allow(clippy::too_many_arguments)]
    pub fn handle_key_ext(
        &mut self,
        name: &str,
        typed: Option<&str>,
        down: bool,
        repeat: bool,
        shift: bool,
        ctrl: bool,
        alt: bool,
        meta: bool,
        paste: Option<String>,
        suppressed: bool,
        session: &mut Session,
        play: &mut Play,
    ) -> StudioKeyResult {
        self.modifiers = (shift, ctrl, alt, meta);
        self.inspector.set_modifiers(shift, ctrl || meta);
        self.inspector.set_alt_held(alt);
        play.modifiers(shift, ctrl, alt, meta);
        let shortcut = ctrl || meta;

        if suppressed {
            return StudioKeyResult::PassThrough;
        }

        // `Shift+F12`: mount or unmount the entire Studio UI layer cleanly.
        if down && !repeat && shift && name == "F12" {
            let next = !self.mounted;
            self.set_mounted(next, session, play);
            if next {
                self.scene_buttons = 0;
                play.release_all();
            }
            play.wake();
            self.sync_cursor_hint();
            return StudioKeyResult::MountedChanged(next);
        }

        let active = self.is_active(suppressed);

        if active {
            // `Ctrl/Cmd+Shift+\`: toggle Overlay (full-viewport Player) vs Split (2-pane) docking.
            if down && !repeat && shortcut && shift && name == "\\" {
                let next = self.inspector.toggle_dock_blend();
                self.cmd.show_toast(
                    match next {
                        DockBlend::Overlay => "studio dock: overlay (full-viewport player)",
                        DockBlend::Split => "studio dock: split (2-pane)",
                    },
                    false,
                );
                self.scene_buttons = 0;
                play.release_all();
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: true,
                };
            }

            // Toggle Studio Inspector drawer (`F12` or `Ctrl/Cmd+\`).
            if down && !repeat && (name == "F12" || (shortcut && !shift && name == "\\")) {
                let opening = !self.inspector.is_open();
                if opening {
                    self.scene_buttons = 0;
                    play.release_all();
                } else {
                    self.studio_buttons = 0;
                }
                self.inspector.toggle();
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: opening,
                };
            }

            // `F10`: open/toggle `DEBUG` tab inside Studio.
            if down && !repeat && name == "F10" {
                let opening = !self.inspector.is_open();
                if opening {
                    self.scene_buttons = 0;
                    play.release_all();
                } else {
                    self.studio_buttons = 0;
                }
                self.inspector.toggle_tab(InspectorTab::Debug);
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: opening,
                };
            }

            // `F1` / `Ctrl/Cmd+K` / `Ctrl/Cmd+P`: open/toggle `SESSION` console tab.
            if down
                && !repeat
                && (name == "F1"
                    || (shortcut
                        && (name.eq_ignore_ascii_case("k") || name.eq_ignore_ascii_case("p"))))
            {
                if self.cmd.is_open() {
                    self.cmd.close();
                }
                let opening = !self.inspector.is_open();
                if opening {
                    self.scene_buttons = 0;
                    play.release_all();
                } else {
                    self.studio_buttons = 0;
                }
                self.inspector.toggle_tab(InspectorTab::Session);
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: opening,
                };
            }

            // `Ctrl/Cmd+F`: contextual Studio Search bar across CAPSULE/GRAPH/DEBUG/SESSION.
            if down && !repeat && shortcut && name.eq_ignore_ascii_case("f") {
                if self.cmd.is_open() {
                    self.cmd.close();
                }
                let opening = !self.inspector.is_open();
                if opening {
                    self.scene_buttons = 0;
                    play.release_all();
                }
                self.inspector.open_search();
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: opening,
                };
            }

            // Command Palette exclusive focus.
            if self.cmd.is_open() {
                if !down {
                    return StudioKeyResult::Consumed {
                        release_pointer: false,
                    };
                }
                match name {
                    "Escape" => self.cmd.close(),
                    "Enter" => {
                        let outcome = self.cmd.submit(session, play);
                        play.wake();
                        return StudioKeyResult::CommandOutcome {
                            outcome,
                            from_console: false,
                        };
                    }
                    "Tab" => self.cmd.complete(session),
                    "Backspace" => self.cmd.backspace(),
                    "Delete" => self.cmd.delete(),
                    "ArrowLeft" => self.cmd.move_left(),
                    "ArrowRight" => self.cmd.move_right(),
                    "Home" => self.cmd.move_home(),
                    "End" => self.cmd.move_end(),
                    "ArrowUp" => self.cmd.move_up(session),
                    "ArrowDown" => self.cmd.move_down(session),
                    _ if shortcut && name.eq_ignore_ascii_case("u") => self.cmd.clear_input(),
                    _ if !shortcut => {
                        if let Some(t) = typed {
                            self.cmd.insert_text(t);
                        }
                    }
                    _ => {}
                }
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: false,
                };
            }

            // Inspector keyboard focus (Search, Session console, inline param edit, Node Picker).
            if self.inspector.wants_keyboard() {
                if !down {
                    return StudioKeyResult::Consumed {
                        release_pointer: false,
                    };
                }
                let action = self
                    .inspector
                    .on_key_ext(name, typed, shortcut, shift, session, &self.cmd, paste);
                play.wake();
                return StudioKeyResult::InspectorAction(action);
            }

            // `Escape` cleanly cancels any active Studio drag (slider scrub,
            // opacity bar, panel resize/drag, splitter, scrollbar, graph drag)
            // and clears button capture so a drag can never feel stuck.
            if down
                && !repeat
                && name == "Escape"
                && (self.studio_buttons != 0
                    || self.backdrop_drag.is_some()
                    || self.inspector.is_ui_gesture_active()
                    || self.inspector.is_param_scrubbing())
            {
                self.backdrop_drag = None;
                self.inspector.cancel_drags();
                self.frozen_resize_dims = None;
                self.studio_buttons = 0;
                self.sync_cursor_hint();
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: false,
                };
            }

            // `Escape` when A/B Wipe Curtain is active closes it cleanly.
            if down && !repeat && name == "Escape" && self.compare.close() {
                self.cmd.show_toast("A/B compare: closed", false);
                self.sync_cursor_hint();
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: false,
                };
            }

            // `Alt+I`: toggle live HDR Pixel / Field Probe over Player canvas.
            if down && !repeat && alt && !shortcut && !shift && name.eq_ignore_ascii_case("i") {
                let on = self.probe.toggle();
                if on && play.pen_active() {
                    play.set_pen_active(false);
                    self.pen_drag = None;
                }
                self.cmd.show_toast(
                    if on {
                        "pixel probe: on (hover canvas · click to pin · Alt+I off)"
                    } else {
                        "pixel probe: off (zero GPU readbacks)"
                    },
                    false,
                );
                self.sync_cursor_hint();
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: on,
                };
            }

            // `Escape` when Pixel Probe is active unpins first, then disarms cleanly.
            if down && !repeat && name == "Escape" && self.probe.active {
                if self.probe.unlock() {
                    self.cmd.show_toast("probe unpinned (live hover)", false);
                } else {
                    self.probe.set_active(false);
                    self.cmd.show_toast("pixel probe: off", false);
                }
                self.sync_cursor_hint();
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: false,
                };
            }

            // Blender-style Backdrop hotkeys (`Alt+Home` / `Alt+0` fit reset,
            // `Alt+1` crisp 1:1 native pixels, `Alt+=` / `Alt+-` zoom in/out).
            if down
                && alt
                && !shortcut
                && !session.stage_is_active()
                && self.backdrop_visible(suppressed)
            {
                let handled = match name {
                    "Home" | "0" | "Digit0" => {
                        self.glide_backdrop_reset();
                        self.cmd.show_toast("backdrop: 100% fit", false);
                        true
                    }
                    "1" | "Digit1" => {
                        let sz = play.output_size();
                        let vp = if self.last_backdrop_vp.width > 0
                            && self.last_backdrop_vp.height > 0
                        {
                            self.last_backdrop_vp
                        } else {
                            let w = play.attention().window();
                            Placement {
                                x: 0,
                                y: 0,
                                width: w[0].round().max(1.0) as u32,
                                height: w[1].round().max(1.0) as u32,
                            }
                        };
                        let z = play::zoom_for_native_1_to_1(sz.0, sz.1, vp);
                        self.glide_backdrop_to(BackdropTransform {
                            pan_x: 0.0,
                            pan_y: 0.0,
                            zoom: z,
                        });
                        let pct = (z * 100.0).round() as u32;
                        self.cmd
                            .show_toast(format!("backdrop: 1:1 native ({pct}%)"), false);
                        true
                    }
                    "=" | "+" | "Equal" => {
                        self.zoom_backdrop_at_cursor(1.25, play);
                        true
                    }
                    "-" | "Minus" => {
                        self.zoom_backdrop_at_cursor(1.0 / 1.25, play);
                        true
                    }
                    _ => false,
                };
                if handled {
                    play.wake();
                    return StudioKeyResult::Consumed {
                        release_pointer: false,
                    };
                }
            }

            // `Space` hold in `GRAPH` tab enables Blender/Pixel-Composer hand-panning.
            if name == "Space"
                && self.inspector.is_open()
                && self.inspector.active_tab() == InspectorTab::Graph
                && !self.inspector.wants_keyboard()
                && !self.cmd.is_open()
            {
                self.inspector.set_space_held(down);
                self.sync_cursor_hint();
                play.wake();
                return StudioKeyResult::Consumed {
                    release_pointer: false,
                };
            }

            // Direct `GRAPH` canvas editing hotkeys (`Tab` / `Shift+A` add node,
            // `Delete` / `Backspace` remove selected node(s), `Ctrl+D` duplicate,
            // `Ctrl+C` / `Ctrl+V` copy/paste, `Ctrl+A` select all, `F` focus,
            // `Shift+R` reset layout, `Ctrl+Z` / `Ctrl+Shift+Z` undo/redo,
            // `Esc` cancel wire drag / box select / knife cut / context menu).
            if down
                && self.inspector.is_open()
                && self.inspector.active_tab() == InspectorTab::Graph
                && let Some(action) = self
                    .inspector
                    .on_graph_shortcut(name, shift, shortcut, session)
            {
                play.wake();
                return StudioKeyResult::InspectorAction(action);
            }
        }

        // Native Atom Pen (`F4` toggle, `Shift+F4` clear).
        if down && !repeat && name == "F4" {
            let mut release_pointer = false;
            if shift {
                let u = active_universe_name(session);
                let mut cleared = play.pen_clear(u.as_deref());
                if cleared == 0 {
                    cleared = play.pen_clear(None);
                }
                self.pen_drag = None;
                let msg = if cleared == 0 {
                    "pen: no strokes to clear".to_owned()
                } else {
                    format!("pen: cleared {cleared} stroke(s)")
                };
                if active {
                    self.cmd.show_toast(msg, false);
                }
            } else {
                let on = play.toggle_pen();
                self.pen_drag = None;
                if on {
                    self.probe.set_active(false);
                    release_pointer = true;
                    play.release_all();
                    if active {
                        self.cmd.show_toast(
                            format!(
                                "pen on · {} · drag circle · @ ask ai · c color · z undo · x clear · f4/esc exit",
                                play.pen_color().as_str()
                            ),
                            false,
                        );
                    }
                } else if active {
                    let count = play.attention().strokes().len();
                    let msg = if count > 0 {
                        format!("pen off · {count} stroke(s) kept · shift+f4 clear")
                    } else {
                        "pen off".to_owned()
                    };
                    self.cmd.show_toast(msg, false);
                }
            }
            self.sync_cursor_hint();
            play.wake();
            return StudioKeyResult::Consumed { release_pointer };
        }

        // Atom Pen active hotkeys.
        if play.pen_active() {
            let allow_through = matches!(
                name,
                "F2" | "F3" | "F5" | "F6" | "F7" | "F8" | "F9" | "F10" | "PageUp" | "PageDown"
            ) || (shortcut && !name.eq_ignore_ascii_case("z"));
            if !allow_through {
                if down && !repeat {
                    match name {
                        "Escape" => {
                            self.pen_drag = None;
                            play.set_pen_active(false);
                            if active {
                                let count = play.attention().strokes().len();
                                let msg = if count > 0 {
                                    format!("pen off · {count} stroke(s) kept · shift+f4 clear")
                                } else {
                                    "pen off".to_owned()
                                };
                                self.cmd.show_toast(msg, false);
                            }
                        }
                        "Backspace" | "Delete" | "x" | "X" => {
                            let u = active_universe_name(session);
                            let n = play.pen_clear(u.as_deref());
                            self.pen_drag = None;
                            if active {
                                self.cmd
                                    .show_toast(format!("pen: cleared {n} stroke(s)"), false);
                            }
                        }
                        "z" | "Z" => {
                            let u = active_universe_name(session);
                            if play.pen_undo(u.as_deref()) && active {
                                self.cmd.show_toast("pen: undone latest stroke", false);
                            }
                        }
                        "c" | "C" => {
                            let col = play.cycle_pen_color();
                            if active {
                                self.cmd
                                    .show_toast(format!("pen color: {}", col.as_str()), false);
                            }
                        }
                        "1" | "2" | "3" | "4" => {
                            let col = match name {
                                "1" => PenColor::Crimson,
                                "2" => PenColor::Gold,
                                "3" => PenColor::Cyan,
                                _ => PenColor::Emerald,
                            };
                            play.set_pen_color(col);
                            if active {
                                self.cmd
                                    .show_toast(format!("pen color: {}", col.as_str()), false);
                            }
                        }
                        _ if typed == Some("@") => {
                            if self.pen_drag.take().is_some() {
                                let _ = play.pen_end();
                            }
                            play.set_pen_active(false);
                            if active {
                                self.inspector.focus_session_mention("@agent ");
                            }
                        }
                        _ => {}
                    }
                    self.sync_cursor_hint();
                    play.wake();
                }
                return StudioKeyResult::Consumed {
                    release_pointer: false,
                };
            }
        }

        // Open tmux/Vim command bar on `:`.
        if active && down && !repeat && !shortcut && typed == Some(":") {
            play.release_all();
            self.cmd.open();
            play.wake();
            return StudioKeyResult::Consumed {
                release_pointer: true,
            };
        }

        // Multiverse Stage hotkeys (`F2`, `F3`, `PageUp`/`PageDown`/`Ctrl+[`/`Ctrl+]`, `Ctrl+1..9`).
        if down && !repeat && session.stage_tile_count() >= 2 {
            if name == "F2" {
                let st = session.stage_toggle_enabled();
                if st.active {
                    self.compare.close();
                }
                play.wake();
                return StudioKeyResult::StageChanged { stop_audio: true };
            }
            if name == "F3" {
                session.stage_toggle_background();
                self.stage.invalidate_badges();
                play.wake();
                return StudioKeyResult::StageChanged { stop_audio: false };
            }
            if session.stage_total_pages() > 1 && (name == "PageUp" || (shortcut && name == "[")) {
                if let Ok(st) = session.stage_page_prev() {
                    self.stage.invalidate_badges();
                    if active {
                        self.cmd.show_toast(
                            format!(
                                "page {}/{} · {} ({} dormant)",
                                st.page + 1,
                                st.total_pages,
                                st.focused_branch.as_deref().unwrap_or("main"),
                                st.dormant_count
                            ),
                            false,
                        );
                    }
                    play.wake();
                }
                return StudioKeyResult::StageChanged { stop_audio: true };
            }
            if session.stage_total_pages() > 1 && (name == "PageDown" || (shortcut && name == "]"))
            {
                if let Ok(st) = session.stage_page_next() {
                    self.stage.invalidate_badges();
                    if active {
                        self.cmd.show_toast(
                            format!(
                                "page {}/{} · {} ({} dormant)",
                                st.page + 1,
                                st.total_pages,
                                st.focused_branch.as_deref().unwrap_or("main"),
                                st.dormant_count
                            ),
                            false,
                        );
                    }
                    play.wake();
                }
                return StudioKeyResult::StageChanged { stop_audio: true };
            }
            if shortcut
                && name.len() == 1
                && let Some(digit) = name.chars().next().and_then(|c| c.to_digit(10))
                && (1..=9).contains(&digit)
            {
                let idx = (digit - 1) as usize;
                if idx < session.stage_visible_count() {
                    let _ = session.stage_focus_index(idx);
                    play.wake();
                    return StudioKeyResult::StageChanged { stop_audio: true };
                }
            }
        }

        StudioKeyResult::PassThrough
    }

    /// Executes [`CommandOutcome::Inspector`] uniformly across Native Player
    /// and Web Player (`cap:`, `fit`, `labels`, `kernel`, `toggle-params`,
    /// `max`, `theme`, layout mode, dock, tab, or toggle).
    pub fn apply_inspector_command(&mut self, arg: Option<String>) {
        if let Some(raw) = arg {
            if let Some(rel) = raw.strip_prefix("cap:") {
                self.inspector.open_capsule_item(rel);
            } else if raw.eq_ignore_ascii_case("fit") {
                self.inspector.open_tab(InspectorTab::Graph);
                self.inspector.fit_graph();
            } else if raw.eq_ignore_ascii_case("labels")
                || raw.eq_ignore_ascii_case("label")
                || raw.eq_ignore_ascii_case("lbl")
            {
                self.inspector.open_tab(InspectorTab::Graph);
                let on = self.inspector.toggle_graph_labels();
                self.cmd.show_toast(
                    if on {
                        "node labels: shown"
                    } else {
                        "node labels: hidden (hover still shows)"
                    },
                    false,
                );
            } else if raw.eq_ignore_ascii_case("kernel") || raw.eq_ignore_ascii_case("law") {
                self.inspector.open_tab(InspectorTab::Graph);
                self.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
            } else if raw.eq_ignore_ascii_case("tool") {
                self.inspector.open_tab(InspectorTab::Graph);
                self.inspector.set_graph_pane_mode(GraphPaneMode::Tool);
            } else if raw.eq_ignore_ascii_case("toggle-params") {
                self.inspector.open_tab(InspectorTab::Graph);
                self.inspector.toggle_graph_params();
            } else if raw.eq_ignore_ascii_case("max")
                || raw.eq_ignore_ascii_case("maximize")
                || raw.eq_ignore_ascii_case("full")
            {
                self.inspector.toggle_maximize();
            } else if let Some(rest) = raw.strip_prefix("compare:") {
                if rest == "off" {
                    if self.compare.close() {
                        self.cmd.show_toast("A/B compare: closed", false);
                    } else {
                        self.cmd.show_toast("A/B compare is not active", false);
                    }
                } else if rest == "swap" {
                    if self.compare.swap()
                        && let Some((a, b)) = self.compare.branches()
                    {
                        self.cmd
                            .show_toast(format!("A/B compare: {a} | {b}"), false);
                    } else {
                        self.cmd.show_toast("A/B compare is not active", true);
                    }
                } else if let Some(ratio_str) = rest.strip_prefix("split:") {
                    if let Ok(r) = ratio_str.parse::<f32>() {
                        self.compare.set_split(r);
                        let pct = (self.compare.split * 100.0).round() as u32;
                        self.cmd.show_toast(format!("A/B curtain: {pct}%"), false);
                    }
                } else if let Some(pair) = rest.strip_prefix("open:")
                    && let Some((a, b)) = pair.split_once('|')
                {
                    self.compare.open(a, b);
                    self.cmd.show_toast(
                        format!("A/B compare: {a} | {b} (drag divider · Esc exit)"),
                        false,
                    );
                }
                self.sync_cursor_hint();
            } else if let Some(rest) = raw.strip_prefix("probe:") {
                match rest {
                    "on" => {
                        self.probe.set_active(true);
                        self.cmd.show_toast("pixel probe: on (Alt+I)", false);
                    }
                    "off" => {
                        self.probe.set_active(false);
                        self.cmd.show_toast("pixel probe: off", false);
                    }
                    "unlock" => {
                        if self.probe.unlock() {
                            self.cmd.show_toast("probe unpinned (live hover)", false);
                        } else {
                            self.cmd.show_toast("probe is not pinned", false);
                        }
                    }
                    _ => {
                        let on = self.probe.toggle();
                        self.cmd.show_toast(
                            if on {
                                "pixel probe: on (hover canvas · click pins)"
                            } else {
                                "pixel probe: off"
                            },
                            false,
                        );
                    }
                }
                self.sync_cursor_hint();
            } else if let Some(rest) = raw.strip_prefix("backdrop:") {
                if rest == "fit" {
                    self.glide_backdrop_reset();
                    self.cmd.show_toast("backdrop: 100% fit", false);
                } else if rest == "1:1" {
                    let vp = self.last_backdrop_vp;
                    let out = self.last_output_size;
                    let z = if vp.width > 0 && vp.height > 0 && out.0 > 0 && out.1 > 0 {
                        play::zoom_for_native_1_to_1(out.0, out.1, vp)
                    } else {
                        1.0
                    };
                    self.glide_backdrop_to(BackdropTransform {
                        pan_x: 0.0,
                        pan_y: 0.0,
                        zoom: z,
                    });
                    let pct = (z * 100.0).round() as u32;
                    self.cmd
                        .show_toast(format!("backdrop: 1:1 native ({pct}%)"), false);
                } else if let Ok(z) = rest.parse::<f32>() {
                    self.glide_backdrop_to(BackdropTransform {
                        pan_x: self.backdrop.pan_x,
                        pan_y: self.backdrop.pan_y,
                        zoom: z,
                    });
                    let pct = (z * 100.0).round() as u32;
                    self.cmd.show_toast(format!("backdrop: {pct}%"), false);
                }
            } else if let Some(rest) = raw.strip_prefix("opacity:") {
                let next = if rest == "reset" {
                    crate::inspector::DEFAULT_GLASS_OPACITY
                } else {
                    rest.parse::<f32>()
                        .unwrap_or(crate::inspector::DEFAULT_GLASS_OPACITY)
                };
                self.inspector.set_glass_opacity(next);
                let pct = (self.inspector.glass_opacity() * 100.0).round() as u32;
                self.cmd
                    .show_toast(format!("studio opacity: {pct}%"), false);
            } else if raw.eq_ignore_ascii_case("theme") || raw.eq_ignore_ascii_case("skin") {
                let next = self.inspector.cycle_theme();
                self.cmd
                    .show_toast(format!("theme: {}", next.label()), false);
            } else if let Some(theme) = InspectorTheme::parse(&raw) {
                self.inspector.set_theme(theme);
                self.cmd
                    .show_toast(format!("theme: {}", theme.label()), false);
            } else if let Some(mode) = GraphLayoutMode::parse(&raw) {
                self.inspector.set_graph_mode(mode);
            } else if let Some(blend) = DockBlend::parse(&raw) {
                self.inspector.set_dock_blend(blend);
                self.cmd.show_toast(
                    match blend {
                        DockBlend::Overlay => "studio dock: overlay (full-viewport player)",
                        DockBlend::Split => "studio dock: split (2-pane)",
                    },
                    false,
                );
            } else if let Some(dock) = InspectorDock::parse(&raw) {
                self.inspector.set_dock(dock);
            } else if let Some(tab) = InspectorTab::parse(&raw) {
                self.inspector.open_tab(tab);
            } else {
                self.inspector.toggle();
            }
        } else {
            self.inspector.toggle();
        }
    }

    /// Executes a `SESSION` console line through [`CommandPalette::execute_for_console`],
    /// appending formatted output lines scoped to the active universe and returning
    /// the resulting [`CommandOutcome`].
    pub fn submit_console_command(
        &mut self,
        line: &str,
        session: &mut Session,
        play: &mut Play,
    ) -> CommandOutcome {
        let global_cmd = is_global_console_command(line);
        let cmd_universe = if global_cmd {
            None
        } else {
            active_universe_name(session)
        };
        let exec = self.cmd.execute_for_console(line, session, play);
        for (text, is_err) in exec.lines {
            self.inspector.push_console_line_in(
                if is_err {
                    ConsoleLineKind::Err
                } else {
                    ConsoleLineKind::Info
                },
                text,
                cmd_universe.clone(),
            );
        }
        exec.outcome
    }
}

/// Fast 64-bit sample digest of a HUD pixel buffer for overlay cache keys.
pub fn panel_sig(pixels: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (pixels.len() as u64);
    let step = (pixels.len() / 64).max(1);
    for &p in pixels.iter().step_by(step) {
        h ^= u64::from(p);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn fnv_opt_str(s: Option<&str>) -> u64 {
    match s {
        Some(text) => fnv_bytes(0xcbf2_9ce4_8422_2325u64 ^ 1, text.as_bytes()),
        None => 0,
    }
}

fn fnv_value(mut h: u64, v: &entelechy_kernel::Value) -> u64 {
    use entelechy_kernel::Value;
    match v {
        Value::Bool(b) => fnv_bytes(h, &[1, u8::from(*b)]),
        Value::Int(i) => fnv_bytes(fnv_bytes(h, &[2]), &i.to_le_bytes()),
        Value::Float(f) => fnv_bytes(fnv_bytes(h, &[3]), &f.to_bits().to_le_bytes()),
        Value::Double(d) => fnv_bytes(fnv_bytes(h, &[4]), &d.to_bits().to_le_bytes()),
        Value::Vec2(arr) => {
            h = fnv_bytes(h, &[5]);
            for f in arr {
                h = fnv_bytes(h, &f.to_bits().to_le_bytes());
            }
            h
        }
        Value::Vec3(arr) => {
            h = fnv_bytes(h, &[6]);
            for f in arr {
                h = fnv_bytes(h, &f.to_bits().to_le_bytes());
            }
            h
        }
        Value::Vec4(arr) => {
            h = fnv_bytes(h, &[7]);
            for f in arr {
                h = fnv_bytes(h, &f.to_bits().to_le_bytes());
            }
            h
        }
        Value::IVec2(arr) => {
            h = fnv_bytes(h, &[8]);
            for i in arr {
                h = fnv_bytes(h, &i.to_le_bytes());
            }
            h
        }
        Value::IVec3(arr) => {
            h = fnv_bytes(h, &[9]);
            for i in arr {
                h = fnv_bytes(h, &i.to_le_bytes());
            }
            h
        }
        Value::IVec4(arr) => {
            h = fnv_bytes(h, &[10]);
            for i in arr {
                h = fnv_bytes(h, &i.to_le_bytes());
            }
            h
        }
        other => fnv_bytes(fnv_bytes(h, &[255]), format!("{other}").as_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_inspector_dirty_rows_merge_instead_of_clobbering_un_uploaded_updates() {
        let mut host = StudioHost::new(true);
        // 1. Pending full repaint (`dirty_rows = None`, `overlay_rev != uploaded_rev`)
        //    must stay `None` even if a partial animation tick arrives before upload.
        host.inspector_overlay_rev = 1;
        host.inspector_dirty_rows = None;
        host.record_inspector_partial_dirty((40, 200));
        assert_eq!(host.inspector_dirty_rows, None);

        // 2. Once uploaded, a canvas+footer hover band sets `Some((40, 540))`.
        host.mark_inspector_uploaded();
        host.record_inspector_partial_dirty((40, 540));
        assert_eq!(host.inspector_dirty_rows, Some((40, 540)));

        // 3. If a narrower animation tick arrives before upload, the union keeps
        //    the footer rows `(40, 540)` intact instead of clobbering to `(40, 200)`.
        host.record_inspector_partial_dirty((40, 200));
        assert_eq!(host.inspector_dirty_rows, Some((40, 540)));

        // 4. After upload completes, the next pure animation tick resets tightly to `(40, 200)`.
        host.mark_inspector_uploaded();
        host.record_inspector_partial_dirty((40, 200));
        assert_eq!(host.inspector_dirty_rows, Some((40, 200)));
    }

    #[test]
    fn maximized_studio_throttles_occluded_3d_view_except_on_debug_and_replays() {
        let mut host = StudioHost::new(true);
        let raw = View {
            window: [1920.0, 1080.0],
            scale: 1.0,
            rate: 48_000.0,
            queued: 4000,
        };
        host.inspector.open_tab(InspectorTab::Graph);
        host.inspector.set_maximized(true);

        // Maximized GRAPH: 100% occluded -> compact 160x90 keeps audio alive with minimal GPU work.
        let v_graph = host.effective_scene_view(raw, false, false);
        assert_eq!(v_graph.window, [160.0, 90.0]);

        // Maximized CAPSULE: also 100% occluded -> compact 160x90.
        host.inspector.open_tab(InspectorTab::Capsule);
        let v_cap = host.effective_scene_view(raw, false, false);
        assert_eq!(v_cap.window, [160.0, 90.0]);

        // Maximized DEBUG: keeps full resolution so GPU timings remain truthful.
        host.inspector.open_tab(InspectorTab::Debug);
        let v_dbg = host.effective_scene_view(raw, false, false);
        assert_eq!(v_dbg.window, [1920.0, 1080.0]);

        // Replays always keep full requested resolution.
        host.inspector.open_tab(InspectorTab::Graph);
        let v_rep = host.effective_scene_view(raw, false, true);
        assert_eq!(v_rep.window, [1920.0, 1080.0]);
    }

    #[test]
    fn studio_host_layout_round_trips_across_session_recreation() {
        let mut src = StudioHost::new(true);
        src.inspector.set_graph_mode(GraphLayoutMode::Ring);
        src.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
        src.inspector.open_tab(InspectorTab::Capsule);
        src.inspector.set_dock(InspectorDock::Right);
        src.inspector.set_dock_blend(DockBlend::Split);
        src.inspector.set_theme(InspectorTheme::Blender);
        src.inspector.set_maximized(true);
        src.inspector.toggle_capsule_tree();
        let state = src.export_layout_state();

        let mut dst = StudioHost::new(false);
        dst.inspector.import_layout_state(&state);
        assert!(dst.inspector.is_open());
        assert!(dst.inspector.is_maximized());
        assert_eq!(dst.inspector.dock(), InspectorDock::Right);
        assert_eq!(dst.inspector.dock_blend(), DockBlend::Split);
        assert_eq!(dst.inspector.theme(), InspectorTheme::Blender);
        assert_eq!(dst.inspector.active_tab(), InspectorTab::Capsule);
        assert_eq!(dst.inspector.graph_mode(), GraphLayoutMode::Ring);
        assert_eq!(dst.inspector.graph_pane_mode(), GraphPaneMode::Kernel);
        assert!(state.contains("mounted=1"));
        assert!(state.contains("dock_blend=split"));
        assert!(state.contains("capsule_tree_collapsed=1"));
        assert!(state.contains("graph_mode=ring"));
    }

    #[test]
    fn overlay_dock_blend_hotkey_and_fullscreen_commands_route_uniformly() {
        use crate::dispatch::StudioEffect;
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), EMPTY_STAGE.as_bytes())
            .expect("write root scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let mut play = Play::new(|| 0.0);
        let mut host = StudioHost::new(true);
        let proto = ProtocolStatus::default();

        // Default docked Studio uses Overlay blend so Player stays 100% full-viewport.
        host.inspector.open_tab(InspectorTab::Graph);
        assert_eq!(host.inspector.dock_blend(), DockBlend::Overlay);
        assert_eq!(
            host.scene_viewport(false, 1920, 1080, 1),
            Placement {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            }
        );

        // Ctrl+Shift+\ toggles Overlay -> Split -> Overlay.
        let res_split = host.handle_key_ext(
            "\\",
            None,
            true,
            false,
            true,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            res_split,
            StudioKeyResult::Consumed {
                release_pointer: true
            }
        ));
        assert_eq!(host.inspector.dock_blend(), DockBlend::Split);
        assert!(host.scene_viewport(false, 1920, 1080, 1).height < 1080);

        // `:dock overlay` switches cleanly back to integrated full-viewport overlay.
        let outcome = host.submit_console_command(":dock overlay", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(outcome, true, &mut session, &mut play, &proto);
        assert_eq!(host.inspector.dock_blend(), DockBlend::Overlay);
        assert_eq!(
            host.scene_viewport(false, 1920, 1080, 1),
            Placement {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            }
        );

        // `:fullscreen`, `:fullscreen on`, `:fullscreen off` emit SetFullscreen effects.
        let out_toggle = host.submit_console_command(":fullscreen", &mut session, &mut play);
        assert_eq!(
            host.dispatch_command_outcome(out_toggle, true, &mut session, &mut play, &proto),
            StudioEffect::SetFullscreen {
                fullscreen: None,
                from_console: true,
            }
        );
        let out_on = host.submit_console_command(":fullscreen on", &mut session, &mut play);
        assert_eq!(
            host.dispatch_command_outcome(out_on, true, &mut session, &mut play, &proto),
            StudioEffect::SetFullscreen {
                fullscreen: Some(true),
                from_console: true,
            }
        );
        let out_off = host.submit_console_command(":fs off", &mut session, &mut play);
        assert_eq!(
            host.dispatch_command_outcome(out_off, true, &mut session, &mut play, &proto),
            StudioEffect::SetFullscreen {
                fullscreen: Some(false),
                from_console: true,
            }
        );

        // `:opacity 55` and `:opacity` (reset to 20% default) adjust Studio translucency live.
        let out_op = host.submit_console_command(":opacity 55", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(out_op, true, &mut session, &mut play, &proto);
        assert!((host.inspector.glass_opacity() - 0.55).abs() < 0.01);
        let out_reset = host.submit_console_command(":opacity", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(out_reset, true, &mut session, &mut play, &proto);
        assert!((host.inspector.glass_opacity() - 0.20).abs() < 0.005);
    }

    #[test]
    fn pointer_capture_isolates_studio_drags_and_never_swallows_scene_releases() {
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), EMPTY_STAGE.as_bytes())
            .expect("write root scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let mut play = Play::new(|| 0.0);
        let mut host = StudioHost::new(true);
        let proto = ProtocolStatus::default();
        host.inspector.open_tab(InspectorTab::Graph);
        host.inspector.set_dock(InspectorDock::Bottom);
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.0,
        );

        // 1. Drag started on Studio bottom dock (y = 600 inside drawer) moved far
        //    outside into the live scene (y = 40) must NEVER leak pointer/wheel/button
        //    or orphan mouse-up into the scene.
        let _ = host.handle_pointer(400.0, 600.0, false, &mut session, &mut play);
        let down_studio = host.handle_button(
            0,
            true,
            false,
            1280,
            720,
            1,
            (1280, 720),
            0.1,
            &proto,
            &mut session,
            &mut play,
        );
        assert!(matches!(down_studio, StudioButtonResult::Inspector(_)));
        assert!(host.has_studio_pointer_capture());
        assert!(!host.has_scene_pointer_capture());

        let move_outside = host.handle_pointer(400.0, 40.0, false, &mut session, &mut play);
        assert_ne!(
            move_outside,
            Some(InspectorAction::PassThrough),
            "dragging a Studio control outside bounds must never leak pointer moves into scene"
        );
        let wheel_outside = host.handle_wheel(1.0, false, &mut session, &play);
        assert_eq!(wheel_outside, Some(InspectorAction::Consumed));
        let secondary_outside = host.handle_button(
            1,
            true,
            false,
            1280,
            720,
            1,
            (1280, 720),
            0.15,
            &proto,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            secondary_outside,
            StudioButtonResult::Inspector(_)
        ));
        let _ = host.handle_button(
            1,
            false,
            false,
            1280,
            720,
            1,
            (1280, 720),
            0.16,
            &proto,
            &mut session,
            &mut play,
        );
        let up_outside = host.handle_button(
            0,
            false,
            false,
            1280,
            720,
            1,
            (1280, 720),
            0.2,
            &proto,
            &mut session,
            &mut play,
        );
        assert!(
            matches!(up_outside, StudioButtonResult::Inspector(_)),
            "releasing a Studio drag outside bounds must never leak an orphan release to scene"
        );
        assert!(!host.has_any_pointer_capture());

        // 2. Drag started in the live scene (y = 80 outside drawer) crossed into
        //    Studio (y = 600) and released inside Studio must keep pointer motion
        //    and deliver the matching release cleanly to the scene (zero stuck drags).
        let _ = host.handle_pointer(400.0, 80.0, false, &mut session, &mut play);
        let down_scene = host.handle_button(
            0,
            true,
            false,
            1280,
            720,
            1,
            (1280, 720),
            0.3,
            &proto,
            &mut session,
            &mut play,
        );
        assert_eq!(down_scene, StudioButtonResult::PassThrough);
        assert!(host.has_scene_pointer_capture());

        let move_into_studio = host.handle_pointer(400.0, 600.0, false, &mut session, &mut play);
        assert_eq!(
            move_into_studio,
            Some(InspectorAction::PassThrough),
            "scene drag crossing over Studio must stay smooth with the scene"
        );
        let up_in_studio = host.handle_button(
            0,
            false,
            false,
            1280,
            720,
            1,
            (1280, 720),
            0.4,
            &proto,
            &mut session,
            &mut play,
        );
        assert_eq!(
            up_in_studio,
            StudioButtonResult::PassThrough,
            "scene button released inside Studio must pass through so scene button never sticks"
        );
        assert!(!host.has_any_pointer_capture());
    }

    #[test]
    fn unified_host_routes_multiverse_hotkeys_stage_compose_and_protocol_effects() {
        use crate::dispatch::StudioEffect;
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), EMPTY_STAGE.as_bytes())
            .expect("write root scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let _ = session
            .universe_fork("alt", None, None, None, false)
            .expect("fork universe");
        let _ = session
            .universe_stage(entelechy_session::StageConfig {
                enabled: Some(true),
                branches: Some(vec!["main".into(), "alt".into()]),
                ..Default::default()
            })
            .expect("enable stage");

        let mut play = Play::new(|| 0.0);
        play.set_stage_card(Some(empty_stage_card("studio", None, false)));
        let mut host = StudioHost::new(true);
        host.inspector.open_tab(InspectorTab::Graph);

        let view = View {
            window: [640.0, 360.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        };
        let stage_frame = host.evaluate_stage_frame(
            &mut session,
            &mut play,
            view,
            640,
            360,
            1,
            1.0,
            false,
            ProtocolStatus::default(),
            "cpu",
        );
        assert_eq!(stage_frame.tiles.len(), 2);
        assert!(host.stage.overlay_panel().is_some());
        assert_eq!(host.stage.cells().len(), 2);

        // Ctrl+2 switches stage focus through unified handle_key_ext.
        let key_res = host.handle_key_ext(
            "2",
            Some("2"),
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            key_res,
            StudioKeyResult::StageChanged { stop_audio: true }
        ));
        assert_eq!(session.stage_focused_index(), 1);

        // F3 toggles background live/frozen mode uniformly.
        let bg_before = session.stage_background();
        let f3_res = host.handle_key_ext(
            "F3",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            f3_res,
            StudioKeyResult::StageChanged { stop_audio: false }
        ));
        assert_ne!(session.stage_background(), bg_before);

        // Protocol mirror clears empty-stage card and records timeline event.
        host.record_protocol_exchange(
            r#"{"id":1,"op":"compose","text":"..."}"#,
            r#"{"id":1,"ok":{"written":true}}"#,
            "mcp",
            1.2,
            false,
            &session,
            &mut play,
        );
        assert!(play.panel().is_none());

        // CopyText effect returns clean platform boundary instead of OS call.
        let proto = ProtocolStatus::default();
        let eff = host.dispatch_inspector_action(
            InspectorAction::CopyText("hello".into()),
            &mut session,
            &mut play,
            &proto,
        );
        assert_eq!(
            eff,
            Some(StudioEffect::CopyText {
                text: "hello".into(),
                toast: "copied to clipboard".into(),
            })
        );
    }

    #[test]
    fn studio_host_overlay_stays_stable_when_graph_canvas_folded_and_across_scene_switch() {
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), EMPTY_STAGE.as_bytes())
            .expect("write scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let mut play = Play::new(|| 0.0);
        let proto = ProtocolStatus::default();
        let mut host = StudioHost::new(true);
        host.inspector.open_tab(InspectorTab::Graph);

        // 1. Render expanded GRAPH tab so the L1 graph cache is populated.
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            1.0,
        );
        host.mark_inspector_uploaded();
        assert!(host.inspector.wants_graph_animation());
        assert!(host.wants_graph_keys(false));

        // 2. Collapse Graph Canvas and render the soloed Params pane.
        host.inspector.toggle_graph_canvas_solo();
        assert!(!host.inspector.wants_graph_animation());
        assert!(!host.wants_graph_keys(false));
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            1.1,
        );
        host.mark_inspector_uploaded();
        let clean_panel = host
            .inspector_ref(false)
            .expect("folded inspector panel")
            .panel
            .clone();

        // 3. Advancing host timestamps across many ticks must NEVER overwrite the
        //    Params pane interior (only the thin docked/collapsed seams breathe softly).
        let stride = clean_panel.width as usize;
        for step in 1..=12 {
            let t = 1.1 + f64::from(step) * 0.05;
            host.refresh_inspector_overlay(
                &mut session,
                &mut play,
                proto.clone(),
                "cpu",
                false,
                1280,
                720,
                1,
                t,
            );
            let cur = &host.inspector_ref(false).unwrap().panel;
            for y in 24..(clean_panel.height as usize).saturating_sub(24) {
                let row = y * stride;
                assert_eq!(
                    cur.pixels[row + 24..row + stride - 24],
                    clean_panel.pixels[row + 24..row + stride - 24],
                    "collapsed graph canvas must never bleed into Params interior at row {y}"
                );
            }
        }

        // 4. Switching scenes/capsules preserves folded state and never re-enables ghost animation.
        host.on_scene_switch();
        assert!(host.inspector.is_graph_canvas_solo());
        assert!(!host.inspector.wants_graph_animation());
    }

    #[test]
    fn blender_style_backdrop_pan_zoom_commands_reset_glide_and_standalone_guard() {
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), EMPTY_STAGE.as_bytes())
            .expect("write scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let mut play = Play::new(|| 0.0);
        let proto = ProtocolStatus::default();
        let mut host = StudioHost::new(true);
        host.inspector.open_tab(InspectorTab::Graph);
        play.landed_rect(
            Some(PlacedRect {
                x: 0.0,
                y: 0.0,
                width: 1280.0,
                height: 720.0,
            }),
            (640, 360),
        );
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.0,
        );
        assert!(host.backdrop_transform(false).is_identity());
        assert_eq!(host.backdrop_zoom_pct(false), None);

        // 1. `Alt+Middle-Drag` works straight through the open Studio panel without leaking.
        host.set_modifiers(false, false, true, false);
        let _ = host.handle_pointer(400.0, 520.0, false, &mut session, &mut play);
        let down = host.handle_button(
            2,
            true,
            false,
            1280,
            720,
            1,
            (640, 360),
            0.1,
            &proto,
            &mut session,
            &mut play,
        );
        assert_eq!(
            down,
            StudioButtonResult::Inspector(InspectorAction::BackdropChanged)
        );
        assert_eq!(host.cursor(), InspectorCursor::Grabbing);
        let mv = host.handle_pointer(520.0, 460.0, false, &mut session, &mut play);
        assert_eq!(mv, Some(InspectorAction::BackdropChanged));
        let up = host.handle_button(
            2,
            false,
            false,
            1280,
            720,
            1,
            (640, 360),
            0.2,
            &proto,
            &mut session,
            &mut play,
        );
        assert_eq!(
            up,
            StudioButtonResult::Inspector(InspectorAction::BackdropChanged)
        );
        let panned = host.backdrop_transform(false);
        assert!((panned.pan_x - 120.0).abs() < 0.5 && (panned.pan_y + 60.0).abs() < 0.5);
        assert_eq!(host.backdrop_zoom_pct(false), Some(100));

        // 2. `Alt+Wheel` performs cursor-anchored zoom even while hovering Graph canvas.
        let wh = host.handle_wheel(1.0, false, &mut session, &play);
        assert_eq!(wh, Some(InspectorAction::BackdropChanged));
        assert!(host.backdrop_transform(false).zoom > 1.10);

        // 3. Standalone (`suppressed = true`) always returns IDENTITY & hides badge.
        assert!(host.backdrop_transform(true).is_identity());
        assert_eq!(host.backdrop_zoom_pct(true), None);

        // 4. `Alt+Home` glides smoothly back to 100% Fit and settles to 0% idle CPU.
        let reset_key = host.handle_key_ext(
            "Home",
            None,
            true,
            false,
            false,
            false,
            true,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(reset_key, StudioKeyResult::Consumed { .. }));
        for _ in 0..160 {
            if !host.tick_backdrop(false) {
                break;
            }
        }
        assert!(!host.is_backdrop_gliding());
        assert!(host.backdrop_transform(false).is_identity());

        // 5. `:backdrop 250%` command glides cleanly to 2.5x zoom; scene switch resets cleanly.
        let out = host.submit_console_command("backdrop 250%", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(out, true, &mut session, &mut play, &proto);
        for _ in 0..160 {
            if !host.tick_backdrop(false) {
                break;
            }
        }
        assert!((host.backdrop_transform(false).zoom - 2.5).abs() < 0.01);

        // 6. Maximized Studio blocks hidden Backdrop mutation; extreme pan stays softly clamped.
        host.inspector.toggle_maximize();
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.3,
        );
        let z_before_max = host.backdrop_transform(false).zoom;
        let _ = host.handle_wheel(1.0, false, &mut session, &play);
        assert!(
            (host.backdrop_transform(false).zoom - z_before_max).abs() < 1e-4,
            "maximized Studio must not secretly zoom occluded Backdrop"
        );
        host.inspector.toggle_maximize();
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.4,
        );
        host.set_backdrop_transform(BackdropTransform {
            pan_x: 9999.0,
            pan_y: -9999.0,
            zoom: 1.0,
        });
        assert!(
            host.backdrop_transform(false).pan_x < 1280.0,
            "extreme Backdrop pan must clamp softly inside viewport"
        );

        host.on_scene_switch();
        assert!(host.backdrop_transform(false).is_identity());
    }

    #[test]
    fn pixel_probe_and_debug_frame_wave_end_to_end() {
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let src = "\
node paint: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(64, 64);
    compute { return vec4(0.25, 0.5, 0.75, 1.0); }
}
output result <- paint.result;
";
        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), src.as_bytes())
            .expect("write scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let mut play = Play::new(|| 1.0);
        let report = session
            .evaluate(&play.context(View {
                window: [320.0, 180.0],
                scale: 1.0,
                rate: 0.0,
                queued: 0,
            }))
            .expect("evaluate demo");
        play.landed_rect(
            Some(PlacedRect {
                x: 0.0,
                y: 0.0,
                width: 320.0,
                height: 180.0,
            }),
            (64, 64),
        );
        let proto = ProtocolStatus::default();
        let mut host = StudioHost::new(true);

        // 1. Probe off => strictly zero sampling work.
        assert!(!host.sample_probe_if_due(false, &mut session, &play, report.output, 1.0));
        assert!(host.probe.sample.is_none());

        // 2. `Alt+I` arms Probe, samples live pixel, and renders canvas micro-loupe overlay.
        let key = host.handle_key_ext(
            "i",
            None,
            true,
            false,
            false,
            false,
            true,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(key, StudioKeyResult::Consumed { .. }));
        assert!(host.probe.active);
        host.cursor_pos = (160.0, 90.0);
        assert!(host.sample_probe_if_due(false, &mut session, &play, report.output, 1.1));
        let s1 = host.probe.sample.as_ref().expect("sampled pixel");
        assert_eq!((s1.px, s1.py), (32, 32));
        assert!((s1.rgba[0] - 0.25).abs() < 1e-4);
        assert!((s1.rgba[1] - 0.50).abs() < 1e-4);
        assert!((s1.rgba[2] - 0.75).abs() < 1e-4);
        // Repeated call on identical handle + pixel is deduplicated cleanly.
        assert!(!host.sample_probe_if_due(false, &mut session, &play, report.output, 1.2));

        // 3. Plain Left-click on bare canvas pins pixel; Escape unpins first, then disarms.
        host.set_modifiers(false, false, false, false);
        let pin = host.handle_button(
            0,
            true,
            false,
            320,
            180,
            1,
            (64, 64),
            1.2,
            &proto,
            &mut session,
            &mut play,
        );
        assert_eq!(
            pin,
            StudioButtonResult::Inspector(InspectorAction::Consumed)
        );
        assert_eq!(host.probe.locked, Some((32, 32)));
        let _ = host.handle_button(
            0,
            false,
            false,
            320,
            180,
            1,
            (64, 64),
            1.2,
            &proto,
            &mut session,
            &mut play,
        );
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(host.probe.active && host.probe.locked.is_none());

        // 4. DEBUG tab renders FrameWave oscilloscope + Pixel Probe card cleanly.
        for i in 1..=20 {
            host.record_frame_ms(4.0 + i as f32 * 0.5, 1.0 + i as f64 * 0.016);
        }
        host.inspector.open_tab(InspectorTab::Debug);
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto,
            "cpu",
            false,
            1280,
            720,
            1,
            1.5,
        );
        assert!(host.inspector_ref(false).is_some());
        host.refresh_pen_overlay(
            &session,
            &play,
            false,
            1280,
            720,
            1,
            play.placed_rect(),
            (64, 64),
        );
        assert!(host.pen_panel().is_some());

        host.on_scene_switch();
        assert!(!host.probe.active && host.probe.sample.is_none());
    }

    #[test]
    fn multiverse_ab_compare_curtain_commands_drag_swap_and_eval() {
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let src = "\
param tint: Float = 0.2;
node paint: kernel {
    requires { field.write; }
    param tint: Float = tint;
    output result: Image;
    domain = vec2(32, 32);
    compute { return vec4(tint, 0.3, 0.8, 1.0); }
}
output result <- paint.result;
";
        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), src.as_bytes())
            .expect("write scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let mut play = Play::new(|| 0.5);
        let proto = ProtocolStatus::default();
        let mut host = StudioHost::new(true);

        // Fork a second universe with different param override.
        let fork_out = host.submit_console_command("fork warm tint=0.9", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(fork_out, true, &mut session, &mut play, &proto);
        // Disable grid stage so A/B wipe runs on single viewport.
        let _ = session.universe_stage(entelechy_session::StageConfig {
            enabled: Some(false),
            ..Default::default()
        });

        let cmp_out = host.submit_console_command("compare warm", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(cmp_out, true, &mut session, &mut play, &proto);
        assert_eq!(host.compare.branches(), Some(("main", "warm")));

        // Evaluate both branches synchronously via `evaluate_compare_pair`.
        let ctx = play.context(View {
            window: [640.0, 360.0],
            scale: 1.0,
            rate: 0.0,
            queued: 0,
        });
        let pair = session
            .evaluate_compare_pair("main", "warm", &ctx, &ctx, 640, 360, 1.0, false)
            .expect("compare pair eval");
        let px_a = session
            .read_pixel(pair.left.picture.expect("left pic"), 16, 16)
            .expect("read left");
        let px_b = session
            .read_pixel(pair.right.picture.expect("right pic"), 16, 16)
            .expect("read right");
        assert!((px_a[0] - 0.2).abs() < 1e-3);
        assert!((px_b[0] - 0.9).abs() < 1e-3);

        // Render curtain overlay and drag divider from 50% to 70%.
        host.refresh_pen_overlay(
            &session,
            &play,
            false,
            1000,
            500,
            1,
            PlacedRect {
                x: 0.0,
                y: 0.0,
                width: 1000.0,
                height: 500.0,
            },
            (32, 32),
        );
        assert!(host.pen_panel().is_some());
        host.cursor_pos = (500.0, 250.0);
        let _ = host.handle_button(
            0,
            true,
            false,
            1000,
            500,
            1,
            (32, 32),
            1.0,
            &proto,
            &mut session,
            &mut play,
        );
        assert!(host.compare.dragging);
        let _ = host.handle_pointer(700.0, 250.0, false, &mut session, &mut play);
        assert!((host.compare.split - 0.70).abs() < 0.02);
        let _ = host.handle_button(
            0,
            false,
            false,
            1000,
            500,
            1,
            (32, 32),
            1.1,
            &proto,
            &mut session,
            &mut play,
        );
        assert!(!host.compare.dragging);

        // `:compare swap` swaps branches; Escape closes curtain cleanly.
        let swap_out = host.submit_console_command("compare swap", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(swap_out, true, &mut session, &mut play, &proto);
        assert_eq!(host.compare.branches(), Some(("warm", "main")));

        let esc = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(esc, StudioKeyResult::Consumed { .. }));
        assert!(!host.compare.is_active());
    }

    #[test]
    fn graph_prove_egraph_opt_and_grad_badges_end_to_end() {
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let src = "\
node safe_k: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute {
        let x = 0.25 + 0.0;
        let y = x * 1.0 + 0.5;
        return vec4(clamp(y, 0.0, 1.0), 0.2, 0.4, 1.0);
    }
}
output result <- safe_k.result;
";
        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), src.as_bytes())
            .expect("write scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let mut play = Play::new(|| 0.0);
        let proto = ProtocolStatus::default();
        let mut host = StudioHost::new(true);

        // `:prove` proves all compute nodes in the graph and lights up emerald proof badges.
        let out = host.submit_console_command("prove", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(out, true, &mut session, &mut play, &proto);
        assert_eq!(
            host.inspector.proof_badge("safe_k"),
            crate::graph_canvas::ProofBadge::Proved
        );

        // Render Flow mode + Kernel pane with Proof-Carrying Certificate card.
        host.inspector.set_graph_mode(GraphLayoutMode::Flow);
        host.inspector.select_graph_node(Some("safe_k"));
        host.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.2,
        );
        assert!(host.inspector_ref(false).is_some());

        // `:opt safe_k` runs E-Graph equivalence optimization and preserves proof status.
        let opt_out = host.submit_console_command("opt safe_k", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(opt_out, true, &mut session, &mut play, &proto);
        assert_eq!(
            host.inspector.proof_badge("safe_k"),
            crate::graph_canvas::ProofBadge::Proved
        );

        // Scene switch clears proof cache and badges cleanly.
        host.on_scene_switch();
        assert_eq!(
            host.inspector.proof_badge("safe_k"),
            crate::graph_canvas::ProofBadge::Unchecked
        );
    }

    #[test]
    fn capsule_live_code_editor_diff_diagnostic_and_atomic_hotswap() {
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let initial_src = "\
node paint: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(0.2, 0.4, 0.6, 1.0); }
}
output result <- paint.result;
";
        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), initial_src.as_bytes())
            .expect("write scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let mut play = Play::new(|| 0.0);
        let proto = ProtocolStatus::default();
        let mut host = StudioHost::new(true);

        host.inspector.open_tab(InspectorTab::Capsule);
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.0,
        );
        assert!(host.inspector.open_capsule_editor(&session));
        assert!(host.inspector.wants_keyboard());

        // 1. Insert broken syntax -> `Ctrl+S` refuses safely while keeping live world intact.
        let _ = host.handle_key_ext(
            "a",
            Some("BROKEN_SYNTAX "),
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        let bad_save = host.handle_key_ext(
            "s",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            bad_save,
            StudioKeyResult::InspectorAction(InspectorAction::GraphEditRejected(_))
        ));
        // Live world must still evaluate cleanly!
        let rep1 = session
            .evaluate(&play.context(View {
                window: [64.0, 64.0],
                scale: 1.0,
                rate: 0.0,
                queued: 0,
            }))
            .expect("live world stays alive after refused edit");
        let px1 = session.read_pixel(rep1.output, 2, 2).expect("px1");
        assert!((px1[0] - 0.2).abs() < 1e-3);

        // 2. Undo broken edit, replace scene text cleanly with 0.85 red, and `Ctrl+S` hot-swaps!
        let _ = host.handle_key_ext(
            "z",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        host.inspector.replace_capsule_editor_text(
            "\
node paint: kernel {
    requires { field.write; }
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(0.85, 0.4, 0.6, 1.0); }
}
output result <- paint.result;
",
        );
        let ok_save = host.handle_key_ext(
            "s",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            ok_save,
            StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
                committed: true,
                ..
            })
        ));
        let rep2 = session
            .evaluate(&play.context(View {
                window: [64.0, 64.0],
                scale: 1.0,
                rate: 0.0,
                queued: 0,
            }))
            .expect("evaluate hot-swapped scene");
        let px2 = session.read_pixel(rep2.output, 2, 2).expect("px2");
        assert!((px2[0] - 0.85).abs() < 1e-3);

        // Render editor panel cleanly and exit via Escape.
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto,
            "cpu",
            false,
            1280,
            720,
            1,
            0.2,
        );
        assert!(host.inspector_ref(false).is_some());
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(!host.inspector.wants_keyboard());
    }

    #[test]
    fn session_multiverse_director_ribbon_renders_and_toggles_ab_compare() {
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let src = "\
param gain: Float = 0.25;
node paint: kernel {
    requires { field.write; }
    param gain: Float = gain;
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(gain, 0.3, 0.7, 1.0); }
}
output result <- paint.result;
";
        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), src.as_bytes())
            .expect("write scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let mut play = Play::new(|| 0.0);
        let proto = ProtocolStatus::default();
        let mut host = StudioHost::new(true);

        let fork_out = host.submit_console_command("fork cool gain=0.8", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(fork_out, true, &mut session, &mut play, &proto);
        let _ = session.universe_stage(entelechy_session::StageConfig {
            enabled: Some(false),
            ..Default::default()
        });

        host.inspector.open_tab(InspectorTab::Session);
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.1,
        );
        assert!(host.inspector_ref(false).is_some());

        // Trigger A/B compare and re-render SESSION ribbon with `[A|B on]` + `[swap]`.
        let cmp = host.submit_console_command("compare cool", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(cmp, true, &mut session, &mut play, &proto);
        assert_eq!(host.compare.branches(), Some(("main", "cool")));
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto,
            "cpu",
            false,
            1280,
            720,
            1,
            0.2,
        );
        assert!(host.inspector_ref(false).is_some());
    }

    #[test]
    fn boundary_audit_proof_stale_eviction_double_esc_grid_compare_and_probe_pen_mutex() {
        use entelechy_session::{Memory, Store};
        use std::path::Path;
        use std::sync::Arc;

        let src = "\
param gain: Float = 0.25;
node paint: kernel {
    requires { field.write; }
    param gain: Float = gain;
    output result: Image;
    domain = vec2(8, 8);
    compute { return vec4(clamp(gain, 0.0, 1.0), 0.3, 0.7, 1.0); }
}
output result <- paint.result;
";
        let store = Arc::new(Memory::default());
        store
            .write(Path::new("scene.esn"), src.as_bytes())
            .expect("write scene");
        let runtime = Session::runtime_for("cpu", Default::default()).expect("cpu runtime");
        let mut session = Session::open_in(store, Path::new("scene.esn"), None, runtime);
        let _ = session.sync_settled();
        let mut play = Play::new(|| 0.0);
        let proto = ProtocolStatus::default();
        let mut host = StudioHost::new(true);

        // 1. Mutual exclusion between Pixel Probe (`Alt+I`) and Atom Pen (`F4`).
        let _ = host.handle_key_ext(
            "i",
            None,
            true,
            false,
            false,
            false,
            true,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(host.probe.active && !play.pen_active());
        let _ = host.handle_key_ext(
            "F4",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(play.pen_active() && !host.probe.active);
        let _ = host.handle_key_ext(
            "i",
            None,
            true,
            false,
            false,
            false,
            true,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(host.probe.active && !play.pen_active());
        host.probe.set_active(false);

        // 2. `:compare` auto-exits active Multiverse Grid (`stage_is_active()`).
        let fork_out = host.submit_console_command("fork b gain=0.8", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(fork_out, true, &mut session, &mut play, &proto);
        assert!(session.stage_is_active());
        let cmp_out = host.submit_console_command("compare b", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(cmp_out, true, &mut session, &mut play, &proto);
        assert!(!session.stage_is_active());
        assert_eq!(host.compare.branches(), Some(("main", "b")));

        // Pressing `F2` back to Multiverse Grid closes compare cleanly.
        let _ = host.handle_key_ext(
            "F2",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(session.stage_is_active());
        assert!(!host.compare.is_active());
        let _ = session.universe_stage(entelechy_session::StageConfig {
            enabled: Some(false),
            ..Default::default()
        });

        // 3. Stale `ProofBadge` auto-evicts when a Kernel hot-swaps to a new generation.
        let prove_out = host.submit_console_command("prove", &mut session, &mut play);
        let _ = host.dispatch_command_outcome(prove_out, true, &mut session, &mut play, &proto);
        assert_eq!(
            host.inspector.proof_badge("paint"),
            crate::graph_canvas::ProofBadge::Proved
        );
        let updated = src.replace("0.7", "0.9");
        session
            .apply_scene_text(&updated)
            .expect("hot-swap scene with modified kernel");
        host.inspector.open_tab(InspectorTab::Graph);
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.3,
        );
        assert_eq!(
            host.inspector.proof_badge("paint"),
            crate::graph_canvas::ProofBadge::Unchecked
        );

        // 4. Dirty CAPSULE live editor requires double-Escape before discarding unsaved edits.
        host.inspector.open_tab(InspectorTab::Capsule);
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto,
            "cpu",
            false,
            1280,
            720,
            1,
            0.4,
        );
        assert!(host.inspector.open_capsule_editor(&session));
        let _ = host.handle_key_ext(
            "a",
            Some("// draft\n"),
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        // First Escape warns and preserves draft.
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(host.inspector.wants_keyboard());
        // Second Escape discards cleanly.
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(!host.inspector.wants_keyboard());
    }

    #[cfg(feature = "documents")]
    #[test]
    fn code_editor_soul_loop_ime_search_scroll_multi_file_batch_and_external_sync() {
        use entelechy_session::{Memory, Store};
        let root = std::path::PathBuf::from("/virtual/code_editor_test/scene.esn");
        let shade_path = std::path::PathBuf::from("/virtual/code_editor_test/kernels/shade.ent");
        let shade_src = "\
kernel shade.paint@1 {
    requires { field.write; }
    param gain: Float = 0.5;
    output out: Image;
    compute {
        return vec4(gain, 0.25, 0.5, 1.0);
    }
}
";
        let scene_src = "\
use \"kernels/shade.ent\";
node paint: shade.paint@1 {
    domain = vec2(8, 8);
    gain = 0.5;
}
output result <- paint.out;
";
        let store = std::sync::Arc::new(Memory::default());
        store.write(&shade_path, shade_src.as_bytes()).unwrap();
        store.write(&root, scene_src.as_bytes()).unwrap();
        let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
        let mut session = Session::open_in(store, &root, None, runtime);
        let _ = session.sync_settled();

        let mut play = Play::new(|| 0.0);
        let mut host = StudioHost::new(true);
        let proto = ProtocolStatus::default();

        // 1. Open `GRAPH [kernel]` on node `paint`, and jump directly into `CAPSULE` Live Edit via `edit_capsule_item`.
        host.inspector.open_tab(InspectorTab::Graph);
        host.inspector.select_graph_node(Some("paint"));
        host.inspector.set_graph_pane_mode(GraphPaneMode::Kernel);
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.0,
        );
        host.inspector.open_capsule_item("kernels/shade.ent");
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.1,
        );
        assert!(host.inspector.open_capsule_editor(&session));
        assert_eq!(
            host.inspector.capsule_editor_relative(),
            Some("kernels/shade.ent")
        );

        // 2. IME commit inserts CJK comment cleanly into the live editor buffer.
        assert!(host.handle_typed_ime("// 灵魂之光\n", false, &mut play));
        assert!(
            host.inspector
                .capsule_editor_text()
                .unwrap()
                .starts_with("// 灵魂之光\n")
        );

        // 3. Ctrl+/ toggles comment, Ctrl+F searches inside live buffer, wheel scroll stays put.
        let _ = host.handle_key_ext(
            "/",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(
            host.inspector
                .capsule_editor_text()
                .unwrap()
                .contains("// kernel shade")
        );
        // Undo comment toggle + IME back to clean baseline before multi-file batch edit.
        let _ = host.handle_key_ext(
            "z",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        let _ = host.handle_key_ext(
            "z",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );

        // 4. Multi-file atomic batch hot-swap: rename param `gain` -> `glow` across BOTH
        //    `kernels/shade.ent` and `scene.esn` (saving either alone would fail validation!).
        let updated_shade = shade_src.replace("gain", "glow");
        host.inspector.replace_capsule_editor_text(&updated_shade);

        // Switch to `scene.esn` via CAPSULE file tree click (stashes dirty `kernels/shade.ent`!).
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.2,
        );
        host.inspector.open_capsule_item("scene.esn");
        // Manually simulate clicking `scene.esn`? Re-stash via edit_capsule_item path:
        // Verify stash + batch commit directly by restoring `shade.ent`, then using `SelectCapsuleItem` hit.
        host.inspector.open_capsule_item("kernels/shade.ent");
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.3,
        );
        assert!(host.inspector.open_capsule_editor(&session));
        host.inspector.replace_capsule_editor_text(&updated_shade);

        // First trigger a Ctrl+F search inside the edited buffer and verify it finds `glow`.
        let _ = host.handle_key_ext(
            "f",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        for ch in ["g", "l", "o", "w"] {
            let _ = host.handle_key_ext(
                ch,
                Some(ch),
                true,
                false,
                false,
                false,
                false,
                false,
                None,
                false,
                &mut session,
                &mut play,
            );
        }
        let _ = host.handle_key_ext(
            "Enter",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        // Escape closes search and returns focus straight to editor with match selected.
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(host.inspector.wants_keyboard());

        // Now render so tree hitboxes exist, then click `scene.esn` in the tree to stash `shade.ent`!
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.4,
        );
        // Click `scene.esn` via `SelectCapsuleItem` -> opens `scene.esn`, stashes dirty `kernels/shade.ent`.
        let scene_tree_pos = host.inspector.test_hit_center_scene_capsule("scene.esn");
        assert!(scene_tree_pos.is_some());
        let (sx, sy) = scene_tree_pos.unwrap();
        let _ = host.inspector.on_mouse_button(
            sx as f64,
            sy as f64,
            true,
            InspectorMouseButton::Left,
            &mut session,
            &proto,
        );
        let _ = host.inspector.on_mouse_button(
            sx as f64,
            sy as f64,
            false,
            InspectorMouseButton::Left,
            &mut session,
            &proto,
        );
        assert!(host.inspector.open_capsule_editor(&session));
        assert_eq!(host.inspector.capsule_editor_relative(), Some("scene.esn"));
        host.inspector
            .replace_capsule_editor_text(&scene_src.replace("gain", "glow"));

        // Press `Ctrl+S` -> atomically validates & commits BOTH `scene.esn` and `kernels/shade.ent`!
        let res = host.handle_key_ext(
            "s",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        match res {
            StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
                summary,
                committed: true,
            }) => {
                assert!(
                    summary.contains("2 files"),
                    "expected atomic 2-file batch summary, got `{summary}`"
                );
            }
            other => panic!("expected atomic 2-file GraphEdited, got {other:?}"),
        }

        // 5. External AI edit while editor is clean syncs smoothly into open editor buffer.
        let ai_scene = format!("{}\n// ai update\n", scene_src.replace("gain", "glow"));
        session.apply_scene_text(&ai_scene).unwrap();
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto,
            "cpu",
            false,
            1280,
            720,
            1,
            0.5,
        );
        assert!(
            host.inspector
                .capsule_editor_text()
                .unwrap()
                .contains("// ai update")
        );
        assert_eq!(host.inspector.capsule_editor_scroll_y(), Some(0));

        // 6. `Ctrl+S` commits immediately even while `Ctrl+F` search input has focus,
        //    and `Escape` cascades cleanly: search -> selection -> dirty warn -> discard.
        assert!(host.handle_typed_ime("// save while searching\n", false, &mut play));
        let _ = host.handle_key_ext(
            "f",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(host.inspector.is_search_open());
        let save_from_search = host.handle_key_ext(
            "s",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            save_from_search,
            StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
                committed: true,
                ..
            })
        ));
        // Close search via Escape, select all, then verify Escape clears selection before closing editor.
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(!host.inspector.is_search_open());
        assert!(host.inspector.wants_keyboard());
        let _ = host.handle_key_ext(
            "a",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        // Escape #1 clears selection while keeping clean editor open.
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(host.inspector.wants_keyboard());
        // Escape #2 exits clean editor.
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(!host.inspector.wants_keyboard());
    }

    #[cfg(feature = "documents")]
    #[test]
    fn capsule_edits_csv_json_and_txt_data_inputs_with_live_hotreload_and_atomic_rollback() {
        use entelechy_session::{Memory, Store};
        let root = std::path::PathBuf::from("/virtual/data_edit_test/scene.esn");
        let csv_path = std::path::PathBuf::from("/virtual/data_edit_test/data/palette.csv");
        let json_path = std::path::PathBuf::from("/virtual/data_edit_test/data/config.json");
        let txt_path = std::path::PathBuf::from("/virtual/data_edit_test/data/notes.txt");
        let scene_src = "\
struct Swatch { r: Float; g: Float; b: Float; }
input palette: Rows<Swatch> = \"data/palette.csv\";
input cfg: Rows<Swatch> = \"data/config.json\";
input notes: Rows<Int> = bytes \"data/notes.txt\";
node paint: kernel {
    requires { field.read; field.write; }
    input p: Rows<Swatch> <- palette;
    input c: Rows<Swatch> <- cfg;
    input n: Rows<Int> <- notes;
    output out: Image;
    domain = vec2(4, 4);
    compute {
        let pr = at(p, 0).r;
        let cg = at(c, 0).g;
        let nb = clamp(float(at(n, 0)) / 255.0, 0.0, 1.0);
        return vec4(pr, cg, nb, 1.0);
    }
}
output result <- paint.out;
";
        let store = std::sync::Arc::new(Memory::default());
        store
            .write(&csv_path, b"r,g,b\n0.2,0.4,0.8\n")
            .expect("write csv");
        store
            .write(&json_path, b"[{\"r\": 0.1, \"g\": 0.3, \"b\": 0.5}]\n")
            .expect("write json");
        store.write(&txt_path, b"hello\n").expect("write txt");
        store
            .write(&root, scene_src.as_bytes())
            .expect("write scene");

        let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
        let mut session = Session::open_in(store.clone(), &root, None, runtime);
        let _ = session.sync_settled();
        let first = session.evaluate(&Default::default()).expect("initial eval");
        let px0 = session.read_pixel(first.output, 1, 1).expect("read pixel");
        assert!((px0[0] - 0.2).abs() < 0.01 && (px0[1] - 0.3).abs() < 0.01);

        let mut play = Play::new(|| 0.0);
        let mut host = StudioHost::new(true);
        let proto = ProtocolStatus::default();

        // 1. Live-edit `data/palette.csv`: valid edit hot-reloads pixel R channel immediately.
        host.inspector.open_capsule_item("data/palette.csv");
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.0,
        );
        assert!(host.inspector.open_capsule_editor(&session));
        host.inspector
            .replace_capsule_editor_text("r,g,b\n0.85,0.4,0.8\n");
        let csv_ok = host.handle_key_ext(
            "s",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            csv_ok,
            StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
                committed: true,
                ..
            })
        ));
        let after_csv = session.evaluate(&Default::default()).expect("eval csv");
        let px1 = session
            .read_pixel(after_csv.output, 1, 1)
            .expect("read pixel after csv");
        assert!((px1[0] - 0.85).abs() < 0.01);

        // 2. Malformed CSV is refused and rolled back atomically so workspace & live scene stay intact.
        host.inspector
            .replace_capsule_editor_text("r,g,b\nnot_a_float,0.4,0.8\n");
        let csv_bad = host.handle_key_ext(
            "s",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            csv_bad,
            StudioKeyResult::InspectorAction(InspectorAction::GraphEditRejected(_))
        ));
        let disk_csv = String::from_utf8(store.read(&csv_path).expect("rolled back csv")).unwrap();
        assert!(disk_csv.contains("0.85"));

        // 3. Live-edit `data/config.json`: valid JSON hot-reloads G channel, invalid JSON rolls back.
        host.inspector.open_capsule_item("data/config.json");
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.1,
        );
        assert!(host.inspector.open_capsule_editor(&session));
        // Discard stashed dirty csv draft before testing json cleanly.
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        host.inspector.open_capsule_item("data/palette.csv");
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        host.inspector.open_capsule_item("data/config.json");
        assert!(host.inspector.open_capsule_editor(&session));
        host.inspector
            .replace_capsule_editor_text("[{\"r\": 0.1, \"g\": 0.75, \"b\": 0.5}]\n");
        let json_ok = host.handle_key_ext(
            "s",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            json_ok,
            StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
                committed: true,
                ..
            })
        ));
        let after_json = session.evaluate(&Default::default()).expect("eval json");
        let px2 = session
            .read_pixel(after_json.output, 1, 1)
            .expect("read pixel after json");
        assert!((px2[1] - 0.75).abs() < 0.01);

        host.inspector
            .replace_capsule_editor_text("[{\"r\": 0.1, BROKEN\n");
        let json_bad = host.handle_key_ext(
            "s",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            json_bad,
            StudioKeyResult::InspectorAction(InspectorAction::GraphEditRejected(_))
        ));
        let disk_json = String::from_utf8(store.read(&json_path).unwrap()).unwrap();
        assert!(disk_json.contains("0.75"));

        // 4. Live-edit `data/notes.txt` with UTF-8/IME text and hot-reload cleanly.
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        host.inspector.open_capsule_item("data/notes.txt");
        assert!(host.inspector.open_capsule_editor(&session));
        assert!(host.handle_typed_ime("灵魂数据\n", false, &mut play));
        let txt_ok = host.handle_key_ext(
            "s",
            None,
            true,
            false,
            false,
            true,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        assert!(matches!(
            txt_ok,
            StudioKeyResult::InspectorAction(InspectorAction::GraphEdited {
                committed: true,
                ..
            })
        ));
        let disk_txt = String::from_utf8(store.read(&txt_path).unwrap()).unwrap();
        assert!(disk_txt.contains("灵魂数据"));
    }

    #[cfg(feature = "documents")]
    #[test]
    fn cursor_transitions_never_stick_across_editor_exit_leave_window_palette_fold_and_drag() {
        use entelechy_session::{Memory, Store};
        let root = std::path::PathBuf::from("/virtual/cursor_test/scene.esn");
        let scene_src = "\
node paint: kernel {
    requires { field.write; }
    output out: Image;
    domain = vec2(8, 8);
    compute { return vec4(0.3, 0.5, 0.7, 1.0); }
}
output result <- paint.out;
";
        let store = std::sync::Arc::new(Memory::default());
        store.write(&root, scene_src.as_bytes()).unwrap();
        let runtime = Session::runtime_for("cpu", Default::default()).unwrap();
        let mut session = Session::open_in(store, &root, None, runtime);
        let _ = session.sync_settled();

        let mut play = Play::new(|| 0.0);
        let mut host = StudioHost::new(true);
        let proto = ProtocolStatus::default();

        host.inspector.open_tab(InspectorTab::Capsule);
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.0,
        );
        assert!(host.inspector.open_capsule_editor(&session));
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.1,
        );

        let (ex, ey) = host
            .inspector
            .test_hit_center_capsule_editor()
            .expect("editor area hitbox");

        // 1. Moving into `CapsuleEditorArea` sets `Text` (I-beam) cursor.
        let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
        assert_eq!(host.cursor(), InspectorCursor::Text);

        // 2. Moving out of Studio drawer onto bare Player canvas resets to `Default` immediately.
        let _ = host.handle_pointer(10.0, 10.0, false, &mut session, &mut play);
        assert_eq!(host.cursor(), InspectorCursor::Default);

        // 3. Hovering editor (`Text`), then pressing `Esc` to exit editor WITHOUT moving mouse
        //    must immediately yield `Default` even before the next panel render.
        let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
        assert_eq!(host.cursor(), InspectorCursor::Text);
        let _ = host.handle_key_ext(
            "Escape",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        let _ = host.sync_cursor_hint();
        assert_eq!(host.cursor(), InspectorCursor::Default);

        // 4. Re-open editor, hover (`Text`), then simulate `CursorLeft` (pointer leaving OS window).
        assert!(host.inspector.open_capsule_editor(&session));
        host.refresh_inspector_overlay(
            &mut session,
            &mut play,
            proto.clone(),
            "cpu",
            false,
            1280,
            720,
            1,
            0.2,
        );
        let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
        assert_eq!(host.cursor(), InspectorCursor::Text);
        host.on_cursor_left(&mut play);
        assert_eq!(host.cursor(), InspectorCursor::Default);

        // 5. Drag-selecting from inside editor to outside Studio keeps `Text` while held,
        //    then immediately restores `Default` on mouse release outside Studio.
        let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
        let _ = host.handle_button(
            0,
            true,
            false,
            1280,
            720,
            1,
            (1280, 720),
            0.25,
            &proto,
            &mut session,
            &mut play,
        );
        let _ = host.handle_pointer(10.0, 10.0, false, &mut session, &mut play);
        assert_eq!(host.cursor(), InspectorCursor::Text);
        let _ = host.handle_button(
            0,
            false,
            false,
            1280,
            720,
            1,
            (1280, 720),
            0.30,
            &proto,
            &mut session,
            &mut play,
        );
        assert_eq!(host.cursor(), InspectorCursor::Default);

        // 6. Opening `:` Command Palette over editor clears `Text` cursor cleanly.
        let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
        assert_eq!(host.cursor(), InspectorCursor::Text);
        host.cmd.open();
        let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
        assert_eq!(host.cursor(), InspectorCursor::Default);
        host.cmd.close();
        let _ = host.sync_cursor_hint();
        assert_eq!(host.cursor(), InspectorCursor::Default);

        // 7. Closing Studio (`F12`) or unmounting Studio (`Shift+F12`) while hovering editor
        //    restores `Default` immediately.
        let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
        assert_eq!(host.cursor(), InspectorCursor::Text);
        let _ = host.handle_key_ext(
            "F12",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        let _ = host.sync_cursor_hint();
        assert_eq!(host.cursor(), InspectorCursor::Default);

        // Re-open, hover (`Text`), unmount via `set_mounted(false)` -> `Default`.
        let _ = host.handle_key_ext(
            "F12",
            None,
            true,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            &mut session,
            &mut play,
        );
        let _ = host.handle_pointer(ex as f32, ey as f32, false, &mut session, &mut play);
        assert_eq!(host.cursor(), InspectorCursor::Text);
        let _ = host.set_mounted(false, &mut session, &mut play);
        let _ = host.sync_cursor_hint();
        assert_eq!(host.cursor(), InspectorCursor::Default);
    }
}
