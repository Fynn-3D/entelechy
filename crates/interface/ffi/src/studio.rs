//! Embedded hardware-independent [`entelechy_studio`] host inside
//! `entelechy-ffi` (`feature = "full"`), bringing the exact native Rust
//! Player + Studio experience (`CAPSULE | GRAPH | DEBUG | SESSION`,
//! `Nebula`/`Ring`/`Flow`/`Seed` star graph, command palette, Atom Pen, and
//! live dynamic bottom Hint bar) to WebAssembly and C ABI hosts with zero
//! duplicate HTML/CSS UI code.

use std::ffi::{CString, c_char, c_int};

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use entelechy_gpu::present::{Overlay, Reticle};
use entelechy_session::play::attention::PenColor;
use entelechy_session::play::{self, Placement, View, hud};
use entelechy_studio::cmd::{CommandOutcome, CommandPalette};
use entelechy_studio::graph_canvas::GraphLayoutMode;
use entelechy_studio::inspector::{
    ConsoleLineKind, GraphPaneMode, Inspector, InspectorAction, InspectorCursor, InspectorDock,
    InspectorFrameInfo, InspectorMouseButton, InspectorTab, ProtocolStatus,
    is_global_console_command,
};
use entelechy_studio::theme::InspectorTheme;

use crate::{EMPTY, EntelechySession, Held, c_string, clock, enter, guarded, text};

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
    ms_tenths: Option<u32>,
    debug_tick: u64,
    working_tick: u64,
    preview_sig: u64,
    pen_active: bool,
    pen_color_idx: u8,
    mentions_rev: u64,
    active_strokes_sig: u64,
    selected_node_sig: u64,
    stage_branch_sig: u64,
    stage_worlds: usize,
    scene_sig: u64,
    param_count: usize,
    overrides_sig: u64,
    capsule_sig: u64,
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
    place: Placement,
    pen_rev: u64,
    universe: Option<String>,
    cmd_rev: u64,
    has_cmd: bool,
    insp_rev: u64,
    has_insp: bool,
    hud_sig: Option<(u32, u32, u64)>,
    mark_label: Option<(i32, i32, u8, String)>,
}

/// Optional Studio UI state embedded inside an FFI [`Held`] session.
pub(crate) struct StudioHost {
    pub(crate) mounted: bool,
    pub(crate) inspector: Inspector,
    pub(crate) cmd: CommandPalette,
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
    ms_tick: Option<f64>,
    last_eval_clock: Option<f64>,
    cursor_pos: (f64, f64),
    cursor_css: CString,
    modifiers: (bool, bool, bool, bool),
    pen_drag: Option<(Placement, (u32, u32))>,
    frozen_resize_dims: Option<[f32; 2]>,
    pending_copy: CString,
}

impl Default for StudioHost {
    fn default() -> Self {
        Self {
            mounted: false,
            inspector: Inspector::default(),
            cmd: CommandPalette::default(),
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
            ms_tick: None,
            last_eval_clock: None,
            cursor_pos: (0.0, 0.0),
            cursor_css: c_string("default"),
            modifiers: (false, false, false, false),
            pen_drag: None,
            frozen_resize_dims: None,
            pending_copy: CString::default(),
        }
    }
}

impl StudioHost {
    pub(crate) fn mark_inspector_uploaded(&mut self) {
        self.inspector_uploaded_rev = self.inspector_overlay_rev;
    }

    fn record_inspector_partial_dirty(&mut self, dirty: (u32, u32)) {
        if self.inspector_uploaded_rev == self.inspector_overlay_rev {
            self.inspector_dirty_rows = Some(dirty);
        } else if let Some((a0, a1)) = self.inspector_dirty_rows {
            self.inspector_dirty_rows = Some((a0.min(dirty.0), a1.max(dirty.1)));
        }
        self.inspector_overlay_rev = self.inspector_overlay_rev.wrapping_add(1).max(1);
    }

    pub(crate) fn record_frame_ms(&mut self, elapsed_ms: f32) {
        let now = clock();
        self.last_eval_clock = Some(now);
        if !self.inspector.is_ui_gesture_active() && self.ms_tick.is_none_or(|t| now - t >= 1.0) {
            self.ms_tick = Some(now);
            self.frame_ms = Some(match self.frame_ms {
                Some(prev) => prev * 0.65 + elapsed_ms * 0.35,
                None => elapsed_ms,
            });
        }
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

    pub(crate) fn set_mounted(&mut self, mounted: bool) {
        if self.mounted == mounted {
            return;
        }
        self.mounted = mounted;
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
            self.frozen_resize_dims = None;
            self.cursor_css = c_string("default");
        } else {
            self.pen_overlay = None;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(crate) fn build_overlay<'a>(
    studio: &'a StudioHost,
    play: &'a entelechy_session::play::Play,
) -> Option<Overlay<'a>> {
    let reticle = play.active_reticle().map(|m| Reticle {
        x: m.x,
        y: m.y,
        radius: m.radius,
        alpha: m.alpha,
    });
    if let Some((_, panel)) = &studio.pen_overlay {
        return Some(Overlay {
            pixels: &panel.pixels,
            width: panel.width,
            height: panel.height,
            centered: false,
            origin: Some((0, 0)),
            keyed: true,
            reticle,
            revision: Some(studio.pen_overlay_rev),
            dirty_rows: None,
        });
    }
    if let Some((_, panel)) = &studio.inspector_overlay
        && studio.cmd_overlay.is_none()
        && play.panel().is_none()
    {
        return Some(Overlay {
            pixels: &panel.pixels,
            width: panel.width,
            height: panel.height,
            centered: false,
            origin: panel.origin,
            keyed: true,
            reticle,
            revision: Some(studio.inspector_overlay_rev),
            dirty_rows: studio.inspector_dirty_rows,
        });
    }
    let panel = studio
        .cmd_overlay
        .as_ref()
        .map(|(_, p)| p)
        .or_else(|| play.panel());
    match (panel, reticle) {
        (Some(panel), reticle) => Some(Overlay {
            pixels: &panel.pixels,
            width: panel.width,
            height: panel.height,
            centered: panel.centered,
            origin: panel.origin,
            keyed: false,
            reticle,
            revision: None,
            dirty_rows: None,
        }),
        (None, Some(reticle)) => Some(Overlay {
            pixels: &[],
            width: 0,
            height: 0,
            centered: false,
            origin: None,
            keyed: false,
            reticle: Some(reticle),
            revision: None,
            dirty_rows: None,
        }),
        (None, None) => None,
    }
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

fn panel_sig(pixels: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (pixels.len() as u64);
    let step = (pixels.len() / 64).max(1);
    for &p in pixels.iter().step_by(step) {
        h ^= u64::from(p);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn cursor_to_css(cursor: InspectorCursor, pen_active: bool) -> &'static str {
    match cursor {
        InspectorCursor::Grab => "grab",
        InspectorCursor::Grabbing => "grabbing",
        InspectorCursor::ResizeEW => "ew-resize",
        InspectorCursor::ResizeNS => "ns-resize",
        InspectorCursor::ResizeNWSE => "nwse-resize",
        InspectorCursor::Default => {
            if pen_active {
                "crosshair"
            } else {
                "default"
            }
        }
    }
}

impl Held {
    #[inline]
    pub(crate) fn studio_active(&self) -> bool {
        self.studio.mounted && !self.play.replaying()
    }

    pub(crate) fn studio_active_universe(&self) -> Option<String> {
        self.session
            .multiverse_head()
            .and_then(|(b, ..)| b.map(str::to_owned))
            .or_else(|| self.session.stage_status().focused_branch)
            .or_else(|| Some("main".to_owned()))
    }

    pub(crate) fn studio_scene_viewport(&self, win_w: u32, win_h: u32, scale_px: u32) -> Placement {
        if self.studio_active() {
            self.studio.inspector.scene_viewport(win_w, win_h, scale_px)
        } else {
            Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h,
            }
        }
    }

    pub(crate) fn studio_scene_view(&self, raw_view: View) -> View {
        if !self.studio_active() {
            return raw_view;
        }
        let win_w = raw_view.window[0].round().max(1.0) as u32;
        let win_h = raw_view.window[1].round().max(1.0) as u32;
        let scale_px = raw_view.scale.round().max(1.0) as u32;
        let window = if let Some(frozen) = self.studio.frozen_resize_dims {
            frozen
        } else {
            let vp = self.studio_scene_viewport(win_w, win_h, scale_px);
            if vp.width > 0 && vp.height > 0 {
                [vp.width as f32, vp.height as f32]
            } else {
                raw_view.window
            }
        };
        View { window, ..raw_view }
    }

    pub(crate) fn studio_wants_ui_redraw(&self) -> bool {
        self.studio_active()
            && (self.studio.cmd.is_open()
                || self.studio.cmd.active_toast().is_some()
                || (self.studio.inspector.wants_graph_animation() && !self.play.paused())
                || self.studio.inspector.has_active_flash()
                || self.studio.inspector.is_ui_gesture_active())
    }

    pub(crate) fn studio_sync_cursor(&mut self) {
        let css = if self.studio_active() {
            cursor_to_css(self.studio.inspector.cursor_hint(), self.play.pen_active())
        } else {
            "default"
        };
        if self.studio.cursor_css.to_str().ok() != Some(css) {
            self.studio.cursor_css = c_string(css);
        }
    }

    pub(crate) fn studio_prepare_frame(&mut self, raw_view: View) -> (bool, bool) {
        if !self.studio_active() {
            self.studio.cmd_overlay = None;
            self.studio.inspector_overlay = None;
            self.studio.inspector_dirty_rows = None;
            self.studio.pen_overlay = None;
            return (false, false);
        }
        let win_w = raw_view.window[0].round().max(1.0) as u32;
        let win_h = raw_view.window[1].round().max(1.0) as u32;
        let scale_px = raw_view.scale.round().max(1.0) as u32;

        let cmd_changed = self.studio_refresh_cmd_overlay(win_w, win_h, scale_px);
        let insp_rev_before = self.studio.inspector_overlay_rev;
        self.studio_refresh_inspector_overlay(win_w, win_h, scale_px);
        let insp_changed = self.studio.inspector_overlay_rev != insp_rev_before;
        let vp = self.studio_scene_viewport(win_w, win_h, scale_px);
        let place = self.play.placement();
        let pen_place = if place.width > 0 && place.height > 0 {
            place
        } else {
            vp
        };
        self.studio_refresh_pen_overlay(win_w, win_h, scale_px, pen_place);
        self.studio_sync_cursor();

        // Decoupled UI-priority presentation ONLY when the 3D scene is genuinely
        // struggling to hold 60 Hz (`frame_ms > 16.5 ms`). Never drop 3D frames on
        // simple mouse hover or on fast GPUs just because `node_count >= 24` —
        // otherwise hovering UI or dragging splitters oscillates FPS between 60 & 30.
        //
        // On single-threaded WASM (no separate OS SoundWorker), `s.play.frame()` also
        // produces the scene's WebAudio blocks (`audio.paced@1` targets ~83–125 ms ahead):
        // - `max_occluded` only throttles when audio is inactive (matching native Player).
        // - `gesture_ui_priority` only activates on genuinely slow GPUs when WebAudio
        //   holds >= 55 ms of real samples and keeps gaps under 32 ms.
        let now = clock();
        let since_eval = self
            .studio
            .last_eval_clock
            .map_or(f64::INFINITY, |t| now - t);
        let audio_active = raw_view.rate > 0.0;
        let audio_cushioned = !audio_active || raw_view.queued >= (raw_view.rate * 0.055) as u32;
        let max_occluded = !audio_active
            && self.studio.inspector.is_maximized()
            && matches!(
                self.studio.inspector.active_tab(),
                InspectorTab::Graph | InspectorTab::Capsule
            )
            && since_eval < 0.25;
        let slow_gpu = self.studio.frame_ms.is_some_and(|ms| ms > 16.5);
        let gesture_window = if audio_active { 0.032 } else { 0.075 };
        let gesture_ui_priority = slow_gpu
            && audio_cushioned
            && (insp_changed || cmd_changed)
            && self.studio.inspector.is_ui_gesture_active()
            && since_eval < gesture_window;
        let ui_only = self.shown.is_some() && (max_occluded || gesture_ui_priority);
        (insp_changed || cmd_changed, ui_only)
    }

    fn studio_refresh_cmd_overlay(&mut self, win_w: u32, win_h: u32, scale_px: u32) -> bool {
        self.studio.cmd.tick_toast();
        if !self.studio.cmd.is_open() && self.studio.cmd.active_toast().is_none() {
            return self.studio.cmd_overlay.take().is_some();
        }
        let st = self.session.stage_status();
        let key = CmdOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            cmd_rev: self.studio.cmd.revision(),
            focused_branch: st.focused_branch,
            stage_page: st.page,
            total_branches: st.total_branches,
        };
        if self
            .studio
            .cmd_overlay
            .as_ref()
            .is_some_and(|(k, _)| *k == key)
        {
            return false;
        }
        self.studio.cmd_overlay = self
            .studio
            .cmd
            .render_panel(&self.session, win_w, win_h, scale_px)
            .map(|p| (key, p));
        true
    }

    fn studio_refresh_inspector_overlay(&mut self, win_w: u32, win_h: u32, scale_px: u32) {
        self.studio.inspector.tick();
        let selected_node = self
            .studio
            .inspector
            .selected_graph_node()
            .map(str::to_owned);
        self.play.set_selected_node(selected_node.clone());
        self.studio
            .inspector
            .sync_mentions(self.play.attention().mentions());
        self.play.set_telemetry_active(
            &mut self.session,
            self.studio.inspector.wants_debug_telemetry(),
        );
        let host_now = self.play.now();
        let active_u = self.studio_active_universe();
        self.studio.inspector.set_session_universe(active_u.clone());
        let active_strokes: Vec<u64> = self
            .play
            .attention()
            .strokes()
            .iter()
            .filter(|s| s.matches_universe(active_u.as_deref()))
            .map(|s| s.id)
            .collect();
        let mut active_strokes_sig = 0xcbf2_9ce4_8422_2325u64 ^ (active_strokes.len() as u64);
        for &sid in &active_strokes {
            active_strokes_sig = fnv_bytes(active_strokes_sig, &sid.to_le_bytes());
        }
        let working_tick = if self.play.attention().has_active_mentions() {
            (host_now * 4.0) as u64
        } else {
            0
        };
        let scene_sig = self
            .session
            .capsule_trust()
            .map(|t| fnv_opt_str(Some(t.title.as_str())))
            .or_else(|| {
                self.session
                    .graph()
                    .map(|g| fnv_opt_str(Some(g.name.as_str())))
            })
            .unwrap_or(0);
        let param_count = self.session.graph().map_or(0, |g| g.params.len());
        let mut overrides_sig = 0xcbf2_9ce4_8422_2325u64 ^ (self.session.params().len() as u64);
        for (k, v) in self.session.params() {
            overrides_sig = fnv_bytes(overrides_sig, k.as_bytes());
            overrides_sig = fnv_value(overrides_sig, v);
        }
        let capsule_sig = self
            .session
            .capsule_trust()
            .map(|t| u64::from_le_bytes(t.world_hash[..8].try_into().unwrap_or([0; 8])))
            .or_else(|| {
                self.session
                    .forked_from()
                    .map(|h| u64::from_le_bytes(h[..8].try_into().unwrap_or([0; 8])) ^ 1)
            })
            .unwrap_or(0);
        let ms_tenths = self.studio.frame_ms.map(|m| (m * 10.0).round() as u32);
        let debug_tick = if self.studio.inspector.wants_debug_telemetry() {
            (clock() * 4.0) as u64
        } else {
            0
        };
        let graph_tick = if self.studio.inspector.wants_graph_animation() && !self.play.paused() {
            (clock() * 24.0) as u64
        } else {
            0
        };
        let preview_sig = fnv_opt_str(self.play.preview_node().map(|n| n.0.as_ref()));
        let pen_active = self.play.pen_active();
        let pen_color_idx = match self.play.pen_color() {
            PenColor::Crimson => 0,
            PenColor::Gold => 1,
            PenColor::Cyan => 2,
            PenColor::Emerald => 3,
        };
        let st = self.session.stage_status();
        let stage_branch_sig = fnv_opt_str(st.focused_branch.as_deref());
        let stage_worlds = st.total_branches.max(1);
        let key = InspectorOverlayKey {
            base: InspectorStaticKey {
                width: win_w,
                height: win_h,
                scale: scale_px,
                chrome_rev: self.studio.inspector.chrome_revision(),
                theme: self.studio.inspector.theme(),
                open: self.studio.inspector.is_open(),
                paused: self.play.paused(),
                ms_tenths,
                debug_tick,
                working_tick,
                preview_sig,
                pen_active,
                pen_color_idx,
                mentions_rev: self.play.mentions_revision(),
                active_strokes_sig,
                selected_node_sig: fnv_opt_str(selected_node.as_deref()),
                stage_branch_sig,
                stage_worlds,
                scene_sig,
                param_count,
                overrides_sig,
                capsule_sig,
            },
            canvas_rev: self.studio.inspector.canvas_revision(),
            graph_tick,
        };
        if self
            .studio
            .inspector_overlay
            .as_ref()
            .is_some_and(|(k, _)| *k == key)
        {
            return;
        }
        let anim_time = if self.play.paused() {
            self.play.time() as f32
        } else {
            clock() as f32
        };

        // Fast-path 1: 24 Hz living dataflow animation tick (partial dirty row band).
        if let Some((prev_key, mut panel)) = self.studio.inspector_overlay.take() {
            if prev_key.base == key.base
                && prev_key.canvas_rev == key.canvas_rev
                && prev_key.graph_tick != key.graph_tick
                && let Some(dirty) = self
                    .studio
                    .inspector
                    .render_graph_animation_only(&mut panel, anim_time)
            {
                self.studio
                    .sync_prev_inspector_rows(&panel, dirty.0, dirty.1);
                self.studio.record_inspector_partial_dirty(dirty);
                self.studio.inspector_overlay = Some((key, panel));
                return;
            }
            // Fast-path 2: pure graph canvas interaction (pan/zoom/drag/hover).
            if prev_key.base == key.base && prev_key.canvas_rev != key.canvas_rev {
                let info = InspectorFrameInfo {
                    preview_node: self.play.preview_node().map(ToString::to_string),
                    stats: self.play.stats_snapshot(),
                    anim_time,
                    ..Default::default()
                };
                if let Some(dirty) =
                    self.studio
                        .inspector
                        .render_graph_canvas_only(&mut panel, &self.session, &info)
                {
                    self.studio
                        .sync_prev_inspector_rows(&panel, dirty.0, dirty.1);
                    self.studio.record_inspector_partial_dirty(dirty);
                    self.studio.inspector_overlay = Some((key, panel));
                    return;
                }
            }
            self.studio.inspector_overlay = Some((prev_key, panel));
        }

        let scene_name = self
            .session
            .capsule_trust()
            .map(|t| t.title.clone())
            .or_else(|| self.session.graph().map(|g| g.name.clone()))
            .unwrap_or_else(|| "entelechy".to_owned());
        let backend_name = self.session.runtime().backend_name();
        let backend_label = if backend_name == "gpu" && !self.session.runtime().has_compute_device()
        {
            "webgl2"
        } else if cfg!(all(target_arch = "wasm32", target_os = "unknown")) && backend_name == "gpu"
        {
            "webgpu"
        } else {
            backend_name
        };
        let info = InspectorFrameInfo {
            title: scene_name,
            backend: backend_label.to_owned(),
            frame_ms: self.studio.frame_ms,
            paused: self.play.paused(),
            protocol: ProtocolStatus::default(),
            stats: self.play.stats_snapshot(),
            preview_node: self.play.preview_node().map(ToString::to_string),
            pen_active,
            pen_color_idx,
            active_strokes,
            selected_node,
            mentions: self.play.attention().mentions().iter().cloned().collect(),
            stage_branch: st.focused_branch.unwrap_or_else(|| "main".to_owned()),
            stage_worlds,
            anim_time,
            host_now,
        };
        let mut panel = self
            .studio
            .inspector_overlay
            .take()
            .map(|(_, p)| p)
            .unwrap_or_default();
        self.studio.inspector.render_into_panel(
            &mut panel,
            &self.session,
            &info,
            win_w,
            win_h,
            scale_px,
        );
        if panel.width == 0 || panel.height == 0 {
            self.studio.inspector_overlay = None;
            self.studio.inspector_prev_pixels.clear();
            self.studio.inspector_prev_dims = (0, 0);
            self.studio.inspector_dirty_rows = None;
        } else {
            // Compute exact changed row band when panel dimensions stayed
            // identical (hovers, slider scrubs, scrollbar/splitter drags),
            // cutting WebGPU overlay buffer uploads by 10x–70x!
            let same_dims = self.studio.inspector_prev_dims == (panel.width, panel.height)
                && self.studio.inspector_prev_pixels.len() == panel.pixels.len()
                && self.studio.inspector_uploaded_rev == self.studio.inspector_overlay_rev;
            if same_dims {
                let stride = panel.width as usize;
                let h = panel.height as usize;
                let mut y0 = 0usize;
                while y0 < h {
                    let off = y0 * stride;
                    if panel.pixels[off..off + stride]
                        != self.studio.inspector_prev_pixels[off..off + stride]
                    {
                        break;
                    }
                    y0 += 1;
                }
                if y0 == h {
                    // Rendered pixels are bit-identical — skip GPU upload entirely.
                    self.studio.inspector_overlay = Some((key, panel));
                    return;
                }
                let mut y1 = h;
                while y1 > y0 {
                    let off = (y1 - 1) * stride;
                    if panel.pixels[off..off + stride]
                        != self.studio.inspector_prev_pixels[off..off + stride]
                    {
                        break;
                    }
                    y1 -= 1;
                }
                let start = y0 * stride;
                let end = y1 * stride;
                self.studio.inspector_prev_pixels[start..end]
                    .copy_from_slice(&panel.pixels[start..end]);
                self.studio
                    .record_inspector_partial_dirty((y0 as u32, y1 as u32));
                self.studio.inspector_overlay = Some((key, panel));
            } else {
                self.studio.inspector_prev_pixels.clear();
                self.studio
                    .inspector_prev_pixels
                    .extend_from_slice(&panel.pixels);
                self.studio.inspector_prev_dims = (panel.width, panel.height);
                self.studio.inspector_overlay_rev =
                    self.studio.inspector_overlay_rev.wrapping_add(1).max(1);
                self.studio.inspector_dirty_rows = None;
                self.studio.inspector_overlay = Some((key, panel));
            }
        }
    }

    fn studio_refresh_pen_overlay(
        &mut self,
        win_w: u32,
        win_h: u32,
        scale_px: u32,
        place: Placement,
    ) {
        if win_w == 0 || win_h == 0 {
            self.studio.pen_overlay = None;
            return;
        }
        let active_u = self.studio_active_universe();
        let now_s = self.play.now();
        let out_sz = self.play.output_size();
        let mark_label_info = self
            .play
            .attention()
            .active_mark(&place, out_sz, now_s)
            .and_then(|active| {
                let label = self.play.attention().mark(now_s)?.label.as_ref()?.clone();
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
        let need_pen = self.play.pen_active()
            || self.play.attention().has_strokes_for(active_u.as_deref())
            || mark_label_sig.is_some();
        let has_insp = self.studio.inspector_overlay.is_some();
        let has_hud = self.play.panel().is_some();
        let has_cmd = self.studio.cmd_overlay.is_some();
        let need_composite = need_pen || (has_insp && (has_hud || has_cmd));
        if !need_composite {
            self.studio.pen_overlay = None;
            return;
        }
        let hud_sig = self
            .play
            .panel()
            .map(|p| (p.width, p.height, panel_sig(&p.pixels)));
        let key = PenOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            place,
            pen_rev: self.play.pen_revision(),
            universe: active_u.clone(),
            cmd_rev: self.studio.cmd.revision(),
            has_cmd,
            insp_rev: self.studio.inspector_overlay_rev,
            has_insp,
            hud_sig,
            mark_label: mark_label_sig,
        };
        if self
            .studio
            .pen_overlay
            .as_ref()
            .is_some_and(|(k, _)| *k == key)
        {
            return;
        }
        let mut panel = self
            .studio
            .pen_overlay
            .take()
            .map(|(_, p)| p)
            .unwrap_or_default();
        hud::reset_panel(&mut panel, win_w, win_h, 0, false, Some((0, 0)));
        let att = self.play.attention();
        let mut count = 0usize;
        for stroke in att.strokes() {
            if !stroke.matches_universe(active_u.as_deref()) {
                continue;
            }
            count += 1;
            let pts: Vec<(f32, f32)> = stroke
                .points
                .iter()
                .map(|pt| pt.to_window(&place))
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
                    .map(|pt| pt.to_window(&place))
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
        if self.play.pen_active() {
            let pill = hud::pen_status_pill(
                self.play.pen_color().as_str(),
                self.play.pen_color().rgb24(),
                count,
                win_w,
                win_h,
                scale_px,
            );
            hud::stamp_panel_keyed(&mut panel, &pill);
        }
        if let Some(hud_panel) = self.play.panel() {
            hud::stamp_panel_keyed(&mut panel, hud_panel);
        }
        if let Some((_, insp_panel)) = &self.studio.inspector_overlay {
            hud::stamp_panel_alpha(&mut panel, insp_panel);
        }
        if let Some((_, cmd_panel)) = &self.studio.cmd_overlay {
            hud::stamp_panel_keyed(&mut panel, cmd_panel);
        }
        self.studio.pen_overlay_rev = self.studio.pen_overlay_rev.wrapping_add(1).max(1);
        self.studio.pen_overlay = Some((key, panel));
    }

    pub(crate) fn studio_stamp_cpu_pixels(&self, pixels: &mut [u32], width: u32, height: u32) {
        if let Some(mark) = self.play.active_reticle() {
            hud::stamp_reticle(mark, pixels, width, height);
        }
        if let Some((_, panel)) = &self.studio.pen_overlay {
            hud::stamp_keyed(panel, pixels, width, height);
            return;
        }
        if let Some(panel) = self.play.panel() {
            hud::stamp(panel, pixels, width, height);
        }
        if let Some((_, panel)) = &self.studio.inspector_overlay {
            hud::stamp_keyed(panel, pixels, width, height);
        }
        if let Some((_, panel)) = &self.studio.cmd_overlay {
            hud::stamp(panel, pixels, width, height);
        }
    }

    pub(crate) fn studio_handle_pointer(&mut self, x: f32, y: f32) -> bool {
        self.studio.cursor_pos = (f64::from(x), f64::from(y));
        if !self.studio_active() {
            return false;
        }
        if let Some((place, out_size)) = self.studio.pen_drag {
            let [ox, oy] = play::to_output(&place, x, y, out_size.0, out_size.1);
            let inside = place.width > 0
                && place.height > 0
                && x >= place.x as f32
                && y >= place.y as f32
                && x < (place.x + place.width) as f32
                && y < (place.y + place.height) as f32;
            let pt = play::attention::AttentionPoint::from_output(ox, oy, out_size, inside);
            self.play.pen_move_at(pt);
            return true;
        }
        if self.studio.cmd.is_open() {
            return true;
        }
        let rev_before = self.studio.inspector.revision();
        let action = self.studio.inspector.on_cursor_moved(
            f64::from(x),
            f64::from(y),
            self.studio.modifiers.0,
            &mut self.session,
        );
        self.studio_sync_cursor();
        if action == InspectorAction::Consumed && self.studio.inspector.revision() == rev_before {
            return true;
        }
        if self.studio_handle_action(action) {
            return true;
        }
        self.play.pen_active()
    }

    pub(crate) fn studio_handle_button(&mut self, which: u8, down: bool) -> bool {
        if !self.studio_active() {
            return false;
        }
        if down && self.studio.cmd.is_open() {
            self.studio.cmd.close();
            self.play.wake();
            return true;
        }
        if !down && which == 0 && self.studio.pen_drag.take().is_some() {
            let _ = self.play.pen_end();
            return true;
        }
        if self.studio.pen_drag.is_none() {
            let proto = ProtocolStatus::default();
            let was_resizing = self.studio.inspector.is_resizing_dock();
            let pre_resize_dims = if !was_resizing && down {
                let win_w = self.last_view.0.round().max(1.0) as u32;
                let win_h = self.last_view.1.round().max(1.0) as u32;
                let spx = self.last_view.2.round().max(1.0) as u32;
                let vp = self.studio_scene_viewport(win_w, win_h, spx);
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
            let action = self.studio.inspector.on_mouse_button(
                self.studio.cursor_pos.0,
                self.studio.cursor_pos.1,
                down,
                btn,
                &mut self.session,
                &proto,
            );
            if self.studio.inspector.is_resizing_dock() {
                if !was_resizing {
                    self.studio.frozen_resize_dims = pre_resize_dims;
                }
            } else {
                self.studio.frozen_resize_dims = None;
            }
            self.studio_sync_cursor();
            if self.studio_handle_action(action) {
                return true;
            }
        }
        if self.play.pen_active() {
            match (which, down) {
                (0, true) => {
                    let sz = self.play.output_size();
                    let place = self.play.placement();
                    if place.width > 0 && place.height > 0 {
                        let [ox, oy] = play::to_output(
                            &place,
                            self.studio.cursor_pos.0 as f32,
                            self.studio.cursor_pos.1 as f32,
                            sz.0,
                            sz.1,
                        );
                        let pt = play::attention::AttentionPoint::from_output(ox, oy, sz, true);
                        self.studio.pen_drag = Some((place, sz));
                        let u = self.studio_active_universe();
                        self.play.pen_begin_at(pt, u);
                    }
                }
                (1, true) => {
                    let u = self.studio_active_universe();
                    if self.play.pen_undo(u.as_deref()) {
                        self.studio
                            .cmd
                            .show_toast("pen: undone latest stroke", false);
                    }
                }
                _ => {}
            }
            return true;
        }
        false
    }

    pub(crate) fn studio_handle_wheel(&mut self, y: f32) -> bool {
        if !self.studio_active() {
            return false;
        }
        if self.studio.cmd.is_open() {
            return true;
        }
        let action = self.studio.inspector.on_wheel(
            self.studio.cursor_pos.0,
            self.studio.cursor_pos.1,
            y,
            self.studio.modifiers.0,
            &mut self.session,
        );
        if self.studio_handle_action(action) {
            return true;
        }
        self.play.pen_active()
    }

    pub(crate) fn studio_on_release(&mut self) {
        if self.studio.pen_drag.take().is_some() {
            let _ = self.play.pen_end();
        }
        self.studio.inspector.cancel_drags();
        self.studio.frozen_resize_dims = None;
        self.studio.modifiers = (false, false, false, false);
        self.studio_sync_cursor();
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn studio_handle_key_ext(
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
    ) -> bool {
        self.studio.modifiers = (shift, ctrl, alt, meta);
        self.play.modifiers(shift, ctrl, alt, meta);
        let shortcut = ctrl || meta;

        // `Shift+F12`: mount or unmount the entire Studio UI layer cleanly.
        if !self.play.replaying() && down && !repeat && shift && name == "F12" {
            let next = !self.studio.mounted;
            self.studio.set_mounted(next);
            if next {
                self.play.release_all();
            } else {
                self.play.set_selected_node(None);
                self.play.set_telemetry_active(&mut self.session, false);
            }
            self.play.wake();
            self.studio_sync_cursor();
            return true;
        }

        if !self.studio_active() {
            return false;
        }

        // Toggle Studio Inspector drawer (`F12` or `Ctrl/Cmd+\`).
        if down && !repeat && (name == "F12" || (shortcut && name == "\\")) {
            if !self.studio.inspector.is_open() {
                self.play.release_all();
            }
            self.studio.inspector.toggle();
            self.play.wake();
            return true;
        }

        // `F10`: open/toggle `DEBUG` tab inside Studio.
        if down && !repeat && name == "F10" {
            if !self.studio.inspector.is_open() {
                self.play.release_all();
            }
            self.studio.inspector.toggle_tab(InspectorTab::Debug);
            self.play.wake();
            return true;
        }

        // `F1` / `Ctrl/Cmd+K` / `Ctrl/Cmd+P`: open/toggle `SESSION` console tab.
        if down
            && !repeat
            && (name == "F1"
                || (shortcut && (name.eq_ignore_ascii_case("k") || name.eq_ignore_ascii_case("p"))))
        {
            if self.studio.cmd.is_open() {
                self.studio.cmd.close();
            }
            if !self.studio.inspector.is_open() {
                self.play.release_all();
            }
            self.studio.inspector.toggle_tab(InspectorTab::Session);
            self.play.wake();
            return true;
        }

        // `Ctrl/Cmd+F`: contextual Studio Search bar across CAPSULE/GRAPH/DEBUG/SESSION.
        if down && !repeat && shortcut && name.eq_ignore_ascii_case("f") {
            if self.studio.cmd.is_open() {
                self.studio.cmd.close();
            }
            if !self.studio.inspector.is_open() {
                self.play.release_all();
            }
            self.studio.inspector.open_search();
            self.play.wake();
            return true;
        }

        // Command Palette exclusive focus.
        if self.studio.cmd.is_open() {
            if !down {
                return true;
            }
            match name {
                "Escape" => self.studio.cmd.close(),
                "Enter" => {
                    let outcome = self.studio.cmd.submit(&mut self.session, &mut self.play);
                    self.studio_execute_command_outcome(outcome, false);
                }
                "Tab" => self.studio.cmd.complete(&self.session),
                "Backspace" => self.studio.cmd.backspace(),
                "Delete" => self.studio.cmd.delete(),
                "ArrowLeft" => self.studio.cmd.move_left(),
                "ArrowRight" => self.studio.cmd.move_right(),
                "Home" => self.studio.cmd.move_home(),
                "End" => self.studio.cmd.move_end(),
                "ArrowUp" => self.studio.cmd.move_up(&self.session),
                "ArrowDown" => self.studio.cmd.move_down(&self.session),
                _ if shortcut && name.eq_ignore_ascii_case("u") => self.studio.cmd.clear_input(),
                _ if !shortcut => {
                    if let Some(t) = typed {
                        self.studio.cmd.insert_text(t);
                    }
                }
                _ => {}
            }
            self.play.wake();
            return true;
        }

        // Inspector keyboard focus (Search, Session console, inline param edit).
        if self.studio.inspector.wants_keyboard() {
            if !down {
                return true;
            }
            let action = self.studio.inspector.on_key_ext(
                name,
                typed,
                shortcut,
                shift,
                &mut self.session,
                &self.studio.cmd,
                paste,
            );
            let _ = self.studio_handle_action(action);
            self.play.wake();
            return true;
        }

        // Native Atom Pen (`F4` toggle, `Shift+F4` clear).
        if down && !repeat && name == "F4" {
            if shift {
                let u = self.studio_active_universe();
                let mut cleared = self.play.pen_clear(u.as_deref());
                if cleared == 0 {
                    cleared = self.play.pen_clear(None);
                }
                self.studio.pen_drag = None;
                let msg = if cleared == 0 {
                    "pen: no strokes to clear".to_owned()
                } else {
                    format!("pen: cleared {cleared} stroke(s)")
                };
                self.studio.cmd.show_toast(msg, false);
            } else {
                let on = self.play.toggle_pen();
                self.studio.pen_drag = None;
                if on {
                    self.play.release_all();
                    self.studio.cmd.show_toast(
                        format!(
                            "pen on · {} · drag circle · c color · z undo · x clear · f4/esc exit",
                            self.play.pen_color().as_str()
                        ),
                        false,
                    );
                } else {
                    self.studio.cmd.show_toast("pen off", false);
                }
            }
            self.studio_sync_cursor();
            self.play.wake();
            return true;
        }

        // Atom Pen active hotkeys.
        if self.play.pen_active() {
            let allow_through = matches!(name, "F2" | "F3" | "F5" | "F6" | "F7" | "F8" | "F9")
                || (shortcut && !name.eq_ignore_ascii_case("z"));
            if !allow_through {
                if down && !repeat {
                    match name {
                        "Escape" => {
                            self.studio.pen_drag = None;
                            self.play.set_pen_active(false);
                            self.studio.cmd.show_toast("pen off", false);
                        }
                        "Backspace" | "Delete" | "x" | "X" => {
                            let u = self.studio_active_universe();
                            let n = self.play.pen_clear(u.as_deref());
                            self.studio.pen_drag = None;
                            self.studio
                                .cmd
                                .show_toast(format!("pen: cleared {n} stroke(s)"), false);
                        }
                        "z" | "Z" => {
                            let u = self.studio_active_universe();
                            if self.play.pen_undo(u.as_deref()) {
                                self.studio
                                    .cmd
                                    .show_toast("pen: undone latest stroke", false);
                            }
                        }
                        "c" | "C" => {
                            let col = self.play.cycle_pen_color();
                            self.studio
                                .cmd
                                .show_toast(format!("pen color: {}", col.as_str()), false);
                        }
                        "1" | "2" | "3" | "4" => {
                            let col = match name {
                                "1" => PenColor::Crimson,
                                "2" => PenColor::Gold,
                                "3" => PenColor::Cyan,
                                _ => PenColor::Emerald,
                            };
                            self.play.set_pen_color(col);
                            self.studio
                                .cmd
                                .show_toast(format!("pen color: {}", col.as_str()), false);
                        }
                        _ if typed == Some("@") => {
                            if self.studio.pen_drag.take().is_some() {
                                let _ = self.play.pen_end();
                            }
                            self.play.set_pen_active(false);
                            self.studio.inspector.focus_session_mention("@agent ");
                        }
                        _ => {}
                    }
                    self.studio_sync_cursor();
                    self.play.wake();
                }
                return true;
            }
        }

        // Open tmux/Vim command bar on `:`.
        if down && !repeat && !shortcut && typed == Some(":") {
            self.play.release_all();
            self.studio.cmd.open();
            self.play.wake();
            return true;
        }

        false
    }

    pub(crate) fn studio_handle_typed_ime(&mut self, typed: &str) -> bool {
        if !self.studio_active() {
            return false;
        }
        if self.studio.cmd.is_open() {
            self.studio.cmd.insert_text(typed);
            self.play.wake();
            return true;
        }
        if self.studio.inspector.insert_ime_text(typed) {
            self.play.wake();
            return true;
        }
        self.play.pen_active()
    }

    fn studio_handle_action(&mut self, action: InspectorAction) -> bool {
        match action {
            InspectorAction::PassThrough => false,
            InspectorAction::Consumed => {
                self.play.wake();
                true
            }
            InspectorAction::SelectPreviewNode(node_opt) => {
                let target = node_opt.and_then(|id| {
                    self.session
                        .graph()
                        .and_then(|g| g.nodes.iter().find(|n| n.id.to_string() == id))
                        .map(|n| n.id.clone())
                });
                self.play.set_preview_node(&mut self.session, target);
                self.play.wake();
                true
            }
            InspectorAction::CopyAttachCommand(cmd) => {
                self.studio.pending_copy = c_string(&cmd);
                self.studio.cmd.show_toast(format!("copied: {cmd}"), false);
                self.play.wake();
                true
            }
            InspectorAction::CopyText(text) => {
                self.studio.pending_copy = c_string(&text);
                self.studio.cmd.show_toast("copied to clipboard", false);
                self.play.wake();
                true
            }
            InspectorAction::ParamChanged { .. } => {
                self.play.wake();
                true
            }
            InspectorAction::ParamsReset(count) => {
                self.studio
                    .cmd
                    .show_toast(format!("reset {count} param(s)"), false);
                self.play.wake();
                true
            }
            InspectorAction::CancelAgent => {
                let active_u = self.studio_active_universe();
                let cancelled = self
                    .play
                    .cancel_active_mentions_in_universe(None, active_u.as_deref());
                self.studio
                    .inspector
                    .sync_mentions(self.play.attention().mentions());
                let msg = if cancelled.is_empty() {
                    "no active @agent task to stop".to_owned()
                } else {
                    format!("stopped {} task(s)", cancelled.len())
                };
                self.studio.cmd.show_toast(msg, false);
                self.play.wake();
                true
            }
            InspectorAction::ForkCapsule => {
                self.studio_execute_command_outcome(CommandOutcome::ForkCapsule(None), false);
                true
            }
            InspectorAction::StartServe(addr) => {
                self.studio_execute_command_outcome(CommandOutcome::StartServe(addr), false);
                true
            }
            InspectorAction::SubmitCommand(line) => {
                let global_cmd = is_global_console_command(&line);
                let cmd_universe = if global_cmd {
                    None
                } else {
                    self.studio_active_universe()
                };
                let exec =
                    self.studio
                        .cmd
                        .execute_for_console(&line, &mut self.session, &mut self.play);
                for (text, is_err) in exec.lines {
                    self.studio.inspector.push_console_line_in(
                        if is_err {
                            ConsoleLineKind::Err
                        } else {
                            ConsoleLineKind::Info
                        },
                        text,
                        cmd_universe.clone(),
                    );
                }
                self.studio_execute_command_outcome(exec.outcome, true);
                true
            }
        }
    }

    fn studio_execute_command_outcome(&mut self, outcome: CommandOutcome, from_console: bool) {
        match outcome {
            CommandOutcome::Handled => {
                self.stage_badge_tick = None;
                self.play.wake();
            }
            CommandOutcome::Inspector(arg) => {
                if let Some(raw) = arg {
                    if let Some(rel) = raw.strip_prefix("cap:") {
                        self.studio.inspector.open_capsule_item(rel);
                    } else if raw.eq_ignore_ascii_case("fit") {
                        self.studio.inspector.open_tab(InspectorTab::Graph);
                        self.studio.inspector.fit_graph();
                    } else if raw.eq_ignore_ascii_case("labels")
                        || raw.eq_ignore_ascii_case("label")
                        || raw.eq_ignore_ascii_case("lbl")
                    {
                        self.studio.inspector.open_tab(InspectorTab::Graph);
                        let on = self.studio.inspector.toggle_graph_labels();
                        self.studio.cmd.show_toast(
                            if on {
                                "node labels: shown"
                            } else {
                                "node labels: hidden (hover still shows)"
                            },
                            false,
                        );
                    } else if raw.eq_ignore_ascii_case("kernel") || raw.eq_ignore_ascii_case("law")
                    {
                        self.studio.inspector.open_tab(InspectorTab::Graph);
                        self.studio
                            .inspector
                            .set_graph_pane_mode(GraphPaneMode::Kernel);
                    } else if raw.eq_ignore_ascii_case("toggle-params") {
                        self.studio.inspector.open_tab(InspectorTab::Graph);
                        self.studio.inspector.toggle_graph_params();
                    } else if raw.eq_ignore_ascii_case("max")
                        || raw.eq_ignore_ascii_case("maximize")
                        || raw.eq_ignore_ascii_case("full")
                    {
                        self.studio.inspector.toggle_maximize();
                    } else if raw.eq_ignore_ascii_case("theme") || raw.eq_ignore_ascii_case("skin")
                    {
                        let next = self.studio.inspector.cycle_theme();
                        self.studio
                            .cmd
                            .show_toast(format!("theme: {}", next.label()), false);
                    } else if let Some(theme) = InspectorTheme::parse(&raw) {
                        self.studio.inspector.set_theme(theme);
                        self.studio
                            .cmd
                            .show_toast(format!("theme: {}", theme.label()), false);
                    } else if let Some(mode) = GraphLayoutMode::parse(&raw) {
                        self.studio.inspector.set_graph_mode(mode);
                    } else if let Some(dock) = InspectorDock::parse(&raw) {
                        self.studio.inspector.set_dock(dock);
                    } else if let Some(tab) = InspectorTab::parse(&raw) {
                        self.studio.inspector.open_tab(tab);
                    } else {
                        self.studio.inspector.toggle();
                    }
                } else {
                    self.studio.inspector.toggle();
                }
                self.play.wake();
            }
            CommandOutcome::ProtocolJson(line) => {
                let started = clock();
                let before = self
                    .session
                    .act_for(entelechy_session::Origin::Protocol("studio_cmd".into()));
                let (lw, lh, lscale) = self.last_view;
                let view = View {
                    window: [lw, lh],
                    scale: lscale,
                    rate: 0.0,
                    queued: self.queued,
                };
                let displayed = self.shown.map(|(pic, _)| pic);
                let (response, _quit) = entelechy_protocol::respond_line_with_play(
                    &mut self.session,
                    &mut self.play,
                    view,
                    displayed,
                    &line,
                );
                self.session.act_for(before);
                let ms = ((clock() - started) * 1000.0) as f32;
                let ok = !response.contains("\"error\"");
                let summary: String = if response.chars().count() > 140 {
                    let prefix: String = response.chars().take(137).collect();
                    format!("{prefix}...")
                } else {
                    response
                };
                self.studio
                    .inspector
                    .push_protocol_event("json", "cmd", "", ok, &summary, ms);
                if from_console {
                    self.studio.inspector.push_console_line(
                        if ok {
                            ConsoleLineKind::Ok
                        } else {
                            ConsoleLineKind::Err
                        },
                        &summary,
                    );
                } else {
                    self.studio.cmd.show_toast(summary, !ok);
                }
                self.play.wake();
            }
            CommandOutcome::AgentMention(mention) => {
                let active_u = self.studio_active_universe();
                let stroke_ids = if !mention.explicit_strokes.is_empty() {
                    mention.explicit_strokes
                } else {
                    self.play
                        .attention()
                        .strokes()
                        .iter()
                        .filter(|s| s.matches_universe(active_u.as_deref()))
                        .map(|s| s.id)
                        .collect()
                };
                let rec = self.play.push_human_mention(
                    &mention.target,
                    &mention.text,
                    stroke_ids,
                    active_u,
                );
                self.studio
                    .inspector
                    .sync_mentions(self.play.attention().mentions());
                if !from_console {
                    self.studio.inspector.open_tab(InspectorTab::Session);
                }
                self.studio
                    .cmd
                    .show_toast(format!("queued @{} #{}", mention.target, rec.id), false);
                self.play.wake();
            }
            CommandOutcome::CancelAgent(scope) => {
                let active_u = self.studio_active_universe();
                let cancelled = match scope.as_deref() {
                    Some(s) if s.eq_ignore_ascii_case("all") => {
                        self.play.cancel_active_mentions(None)
                    }
                    Some(u) => self.play.cancel_active_mentions_in_universe(None, Some(u)),
                    None => self
                        .play
                        .cancel_active_mentions_in_universe(None, active_u.as_deref()),
                };
                self.studio
                    .inspector
                    .sync_mentions(self.play.attention().mentions());
                let msg = if cancelled.is_empty() {
                    "no active @agent task to stop".to_owned()
                } else {
                    format!("stopped {} task(s)", cancelled.len())
                };
                self.studio.cmd.show_toast(msg, false);
                self.play.wake();
            }
            CommandOutcome::OpenPath(_)
            | CommandOutcome::ForkCapsule(_)
            | CommandOutcome::PackCapsule { .. }
            | CommandOutcome::StartServe(_)
            | CommandOutcome::AgentControl(_)
            | CommandOutcome::Quit => {
                let msg =
                    "desktop-only command in browser sandbox (drop a .entc or folder to open)";
                if from_console {
                    self.studio
                        .inspector
                        .push_console_line(ConsoleLineKind::Info, msg);
                }
                self.studio.cmd.show_toast(msg, false);
                self.play.wake();
            }
        }
    }
}

/// Mounts (`mounted != 0`) or unmounts (`mounted == 0`) the built-in Rust
/// Studio UI (`CAPSULE | GRAPH | DEBUG | SESSION` + command palette + Atom Pen)
/// on `session`. Returns `0` on success, `-1` for a NULL/busy session.
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_set_studio(
    session: *mut EntelechySession,
    mounted: c_int,
) -> c_int {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return -1;
    };
    guarded(&mut s, |s| {
        s.studio.set_mounted(mounted != 0);
        if mounted == 0 {
            s.play.set_selected_node(None);
            s.play.set_telemetry_active(&mut s.session, false);
        }
        s.studio_sync_cursor();
        s.play.wake();
        0
    })
}

/// Returns `1` when the built-in Studio UI is mounted and active on `session`,
/// else `0`.
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_active(session: *const EntelechySession) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| s.studio_active()) as c_int
}

/// Returns `1` when the Studio drawer, command palette, or Atom Pen is open
/// and requires an unlocked cursor (so hosts skip pointer-lock capture).
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_wants_pointer_free(
    session: *const EntelechySession,
) -> c_int {
    unsafe { enter(session) }.is_some_and(|s| {
        s.studio_active()
            && (s.studio.inspector.is_open() || s.studio.cmd.is_open() || s.play.pen_active())
    }) as c_int
}

/// Returns the CSS cursor name requested by Studio (`"default"`, `"grab"`,
/// `"grabbing"`, `"ew-resize"`, `"ns-resize"`, `"nwse-resize"`, `"crosshair"`).
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_cursor(
    session: *const EntelechySession,
) -> *const c_char {
    match unsafe { enter(session) } {
        Some(s) => s.studio.cursor_css.as_ptr(),
        None => EMPTY.as_ptr(),
    }
}

/// Returns and clears any clipboard text queued by Studio's `[copy]` actions
/// (or `""` when none is pending).
///
/// # Safety
/// `session` is NULL or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_studio_take_copy(
    session: *mut EntelechySession,
) -> *const c_char {
    let Some(mut s) = (unsafe { enter(session) }) else {
        return EMPTY.as_ptr();
    };
    if s.studio.pending_copy.as_bytes().is_empty() {
        return EMPTY.as_ptr();
    }
    let taken = std::mem::take(&mut s.studio.pending_copy);
    s.said = taken;
    s.said.as_ptr()
}

/// Updates held modifier key flags (`shift`, `ctrl`, `alt`, `meta`).
///
/// # Safety
/// `session` is a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_modifiers(
    session: *mut EntelechySession,
    shift: c_int,
    ctrl: c_int,
    alt: c_int,
    meta: c_int,
) {
    if let Some(mut s) = unsafe { enter(session) } {
        s.studio.modifiers = (shift != 0, ctrl != 0, alt != 0, meta != 0);
        s.play.modifiers(shift != 0, ctrl != 0, alt != 0, meta != 0);
    }
}

/// Full keyboard event entry point for hosts mounting the built-in Studio UI:
/// routes Studio shortcuts (`Shift+F12`, `F12`, `F10`, `F1`, `F4`, `Ctrl+F`,
/// `Ctrl+P`, `Ctrl+K`, `:`, command palette, and focused Studio inputs) before
/// forwarding unconsumed keys/text to the running scene.
///
/// Returns `1` when consumed by Studio, `0` when forwarded to the scene, or
/// `-1` when `session` or `name` is invalid.
///
/// # Safety
/// `session` is a live session; `name` is a NUL-terminated UTF-8 string;
/// `typed` and `paste` are NULL or NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn entelechy_play_key_ext(
    session: *mut EntelechySession,
    name: *const c_char,
    typed: *const c_char,
    down: c_int,
    repeat: c_int,
    shift: c_int,
    ctrl: c_int,
    alt: c_int,
    meta: c_int,
    paste: *const c_char,
) -> c_int {
    let (Some(mut s), Some(name)) = (unsafe { enter(session) }, unsafe { text(name) }) else {
        return -1;
    };
    let name = name.to_owned();
    let typed = unsafe { text(typed) }
        .filter(|t| !t.is_empty())
        .map(str::to_owned);
    let paste = unsafe { text(paste) }
        .filter(|p| !p.is_empty())
        .map(str::to_owned);
    guarded(&mut s, |s| {
        if s.studio_handle_key_ext(
            &name,
            typed.as_deref(),
            down != 0,
            repeat != 0,
            shift != 0,
            ctrl != 0,
            alt != 0,
            meta != 0,
            paste,
        ) {
            return 1;
        }
        let shortcut = ctrl != 0 || meta != 0;
        if down != 0
            && !shortcut
            && let Some(t) = &typed
        {
            s.play.typed(t);
        }
        if repeat == 0 {
            s.play.key(&mut s.session, &name, down != 0);
        }
        0
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, CString};

    use crate::{
        entelechy_close, entelechy_files, entelechy_files_free, entelechy_files_put,
        entelechy_open_files, entelechy_play_frame, entelechy_play_pixels,
    };

    use super::*;

    #[test]
    fn studio_mounts_renders_and_toggles_through_c_abi() {
        let files = entelechy_files();
        let path = CString::new("scene.esn").unwrap();
        let src = br#"kernel webstudio.demo@1 {
    requires { field.write; }
    output out: Image;
    param gain: Float = 0.5;
    compute { return vec4(gain, 0.2, 0.4, 1.0); }
}
param gain: Float = 0.5;
node fill: webstudio.demo@1 { domain = vec2(64, 64); gain = gain; }
output main <- fill.out;
"#;
        assert_eq!(
            unsafe { entelechy_files_put(files, path.as_ptr(), src.as_ptr(), src.len()) },
            0
        );
        let cpu = CString::new("cpu").unwrap();
        let sess = unsafe { entelechy_open_files(files, path.as_ptr(), cpu.as_ptr()) };
        assert!(!sess.is_null());
        unsafe { entelechy_files_free(files) };

        // Default unmounted -> baseline pixels.
        assert_eq!(unsafe { entelechy_play_studio_active(sess) }, 0);
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 640.0, 360.0, 1.0, 0.0) },
            0
        );
        let base_ptr = unsafe { entelechy_play_pixels(sess, 640, 360) };
        assert!(!base_ptr.is_null());
        let base_pixels = unsafe { std::slice::from_raw_parts(base_ptr, 640 * 360) }.to_vec();

        // Mount Studio and toggle drawer open via F12 -> pixels visibly show Studio chrome.
        assert_eq!(unsafe { entelechy_play_set_studio(sess, 1) }, 0);
        assert_eq!(unsafe { entelechy_play_studio_active(sess) }, 1);
        assert_eq!(unsafe { entelechy_play_studio_wants_pointer_free(sess) }, 0);

        let f12 = CString::new("F12").unwrap();
        assert_eq!(
            unsafe {
                entelechy_play_key_ext(
                    sess,
                    f12.as_ptr(),
                    std::ptr::null(),
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    std::ptr::null(),
                )
            },
            1
        );
        assert_eq!(unsafe { entelechy_play_studio_wants_pointer_free(sess) }, 1);
        assert_eq!(
            unsafe { entelechy_play_frame(sess, 640.0, 360.0, 1.0, 0.0) },
            0
        );
        let studio_ptr = unsafe { entelechy_play_pixels(sess, 640, 360) };
        assert!(!studio_ptr.is_null());
        let studio_pixels = unsafe { std::slice::from_raw_parts(studio_ptr, 640 * 360) }.to_vec();
        assert_ne!(
            base_pixels, studio_pixels,
            "Studio drawer must visibly render into the pixel framebuffer"
        );

        let cur = unsafe { CStr::from_ptr(entelechy_play_studio_cursor(sess)) }
            .to_str()
            .unwrap();
        assert_eq!(cur, "default");

        // Shift+F12 unmounts Studio cleanly.
        assert_eq!(
            unsafe {
                entelechy_play_key_ext(
                    sess,
                    f12.as_ptr(),
                    std::ptr::null(),
                    1,
                    0,
                    1,
                    0,
                    0,
                    0,
                    std::ptr::null(),
                )
            },
            1
        );
        assert_eq!(unsafe { entelechy_play_studio_active(sess) }, 0);
        unsafe { entelechy_close(sess) };
    }
}
