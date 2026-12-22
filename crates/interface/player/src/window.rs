//! Shared native window loop (`winit` + `wgpu` presenter + `softbuffer`
//! fallback + `cpal` audio + `gilrs` gamepads) for both `entelechy-player`
//! and standalone exported applications (`entelechy-runner`).

use std::collections::BTreeMap;
#[cfg(feature = "software-blit")]
use std::num::NonZeroU32;
use std::process::ExitCode;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use entelechy_gpu::present::{Display, Overlay, Presenter, Reticle, Tile};
use entelechy_graph::{Graph, NodeId};
use entelechy_session::Session;
use entelechy_session::audio_slice::AudioSlice;
pub use entelechy_session::bundle::PointerMode;
use entelechy_session::play::hud;
use entelechy_session::play::{self, Frame, Placement, Play, View};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, Ime, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState};
use winit::platform::modifier_supplement::KeyEventExtModifierSupplement;
use winit::window::{CursorGrabMode, CursorIcon, CustomCursor, Window, WindowId};

use crate::audio::Audio;
use crate::gamepad::Gamepad;
use crate::sound_worker::{PreparedWorker, SoundWorker};

/// The window `window()` reads before one opens, when none was asked for.
pub const DEFAULT_WINDOW: (u32, u32) = (960, 540);

/// The system's clipboard, opened for each read and write.
pub struct SystemClipboard;

impl entelechy_session::Clipboard for SystemClipboard {
    fn text(&mut self) -> Option<String> {
        #[cfg(feature = "clipboard")]
        {
            arboard::Clipboard::new().ok()?.get_text().ok()
        }
        #[cfg(not(feature = "clipboard"))]
        {
            None
        }
    }

    fn put(&mut self, text: &str) -> Result<(), String> {
        #[cfg(feature = "clipboard")]
        {
            arboard::Clipboard::new()
                .and_then(|mut clipboard| clipboard.set_text(text.to_owned()))
                .map_err(|e| format!("the clipboard: {e}"))
        }
        #[cfg(not(feature = "clipboard"))]
        {
            let _ = text;
            Err("the clipboard is not included in this runtime".to_owned())
        }
    }
}

/// Seconds since the process first asked for the window clock.
pub fn clock() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Window presentation options shared by the Player and the standalone Runner.
pub struct WindowConfig {
    /// Pixel scale multiplier when no explicit logical `requested` size is set.
    pub scale: u32,
    /// Requested logical window size, when given.
    pub requested: Option<(u32, u32)>,
    /// Pointer capture mode when the window is clicked.
    pub pointer_mode: PointerMode,
    /// Whether opening the system audio output is permitted.
    pub audio_allowed: bool,
}

/// Host callbacks differentiating the developer `entelechy-player` from a
/// standalone `entelechy-runner` application.
pub trait WindowHooks: Sized {
    /// Initial window title before the session names one.
    fn initial_title(&self) -> &str;

    /// Current window title for the active session.
    fn title(&self, session: &Session) -> String;

    /// Polls background protocol requests between frames, when serving.
    fn poll_pending(_runner: &mut WindowRunner<Self>, _event_loop: &ActiveEventLoop) {}

    /// Whether background protocol requests may arrive on a channel.
    fn is_serving(&self) -> bool {
        false
    }

    /// Whether a scene is currently compiling/building in the background.
    fn is_loading(&self) -> bool {
        false
    }

    /// Whether Cmd+O / Ctrl+O opens a folder chooser.
    fn wants_folder(&self) -> bool {
        false
    }

    /// Opens the folder chooser and applies it to `session`; returns true if updated.
    fn choose_folder(&mut self, _session: &mut Session) -> bool {
        false
    }

    /// Whether Cmd+O / Ctrl+O opens a scene or replay chooser.
    fn wants_open_shortcut(&self) -> bool {
        false
    }

    /// Opens a scene or replay chooser and replaces `session`/`play` in place;
    /// returns true if switched.
    fn open_shortcut(&mut self, _session: &mut Session, _play: &mut Play, _view: View) -> bool {
        false
    }

    /// Opens a dropped `.esn`, `.replay`, or project folder in place; returns
    /// true if switched.
    fn drop_path(
        &mut self,
        _path: std::path::PathBuf,
        _session: &mut Session,
        _play: &mut Play,
        _view: View,
    ) -> bool {
        false
    }

    /// Opens a `.esn`, `.replay`, `.entc`, URI, or project folder requested via the
    /// interactive command bar (`:open <path>`); returns true if switched.
    fn open_path(
        &mut self,
        path: std::path::PathBuf,
        session: &mut Session,
        play: &mut Play,
        view: View,
    ) -> bool {
        self.drop_path(path, session, play, view)
    }

    /// Forks the currently loaded PQ capsule's signed source documents into a
    /// live editable session overlay (`:fork [name]`); returns true if switched.
    fn fork_capsule(
        &mut self,
        _name: Option<String>,
        _session: &mut Session,
        _play: &mut Play,
        _view: View,
    ) -> bool {
        false
    }

    /// Compiles and Post-Quantum signs the active live scene into a `.entc`
    /// World Capsule (`:capsule <out.entc> <key.pqkey> [title]`), inheriting
    /// any `forked_from` parent world hash and embedding IR proof certificates.
    fn pack_capsule(
        &mut self,
        _out: std::path::PathBuf,
        _key: std::path::PathBuf,
        _title: Option<String>,
        _session: &mut Session,
        _play: &mut Play,
    ) -> Result<String, String> {
        Err("signing PQ capsules is unavailable in standalone runner mode".into())
    }

    /// Current live Creation Protocol / MCP server status for the Inspector.
    fn protocol_status(&self) -> crate::inspector::ProtocolStatus {
        crate::inspector::ProtocolStatus::default()
    }

    /// Hot-starts the local Creation Protocol / MCP listener on `addr`
    /// (defaulting to `127.0.0.1:7788` when `None`).
    fn start_serve(
        &mut self,
        _addr: Option<String>,
        _session: &mut Session,
        _play: &mut Play,
    ) -> Result<String, String> {
        Err("protocol serving is unavailable in standalone runner mode".into())
    }

    /// Executes a single raw JSON Creation Protocol request line from the
    /// Inspector `CMD` console, returning `(op_name, ok, summary_text)`.
    fn run_protocol_json(
        &mut self,
        _line: &str,
        _session: &mut Session,
        _play: &mut Play,
        _view: View,
        _displayed: Option<entelechy_kernel::Handle>,
    ) -> Result<(String, bool, String), String> {
        Err("creation protocol is unavailable in standalone runner mode".into())
    }

    /// Inspects, restarts, or stops the optional resident `--agent` worker
    /// process configured by the user (`status`, `restart`, or `stop`).
    fn agent_control(
        &mut self,
        _action: &str,
        _session: &mut Session,
        _play: &mut Play,
    ) -> Result<String, String> {
        Err("resident --agent supervisor is unavailable in standalone runner mode".into())
    }

    /// Short active backend name (`gpu`, `jit`, `cpu`) for the Inspector header.
    fn backend_name(&self) -> &str {
        "native"
    }
}

/// Live window state driving `Session` + `Play` over `winit`.
pub struct WindowRunner<H> {
    /// Running Entelechy session.
    pub session: Session,
    /// Shared device-free play state.
    pub play: Play,
    /// Front-specific hooks (`entelechy-player` protocol/folder or standalone title).
    pub hooks: H,
    scale: u32,
    requested: Option<(u32, u32)>,
    window: Option<Arc<Window>>,
    #[cfg(feature = "software-blit")]
    surface: Option<softbuffer::Surface<Arc<Window>, Arc<Window>>>,
    display: Option<Display>,
    presenter: Option<Presenter>,
    last_output: Option<entelechy_kernel::Handle>,
    last_frame: Option<entelechy_kernel::Image>,
    /// Whether the current loading card has been provably presented at least once.
    pub loading_presented: bool,
    /// Last output picture dimensions in pixels.
    pub last_size: (u32, u32),
    audio: Option<Audio>,
    sound_worker: Option<SoundWorker>,
    pending_audio_slice: Option<(Arc<Graph>, AudioSlice)>,
    offload_checked: Option<(Arc<Graph>, Option<NodeId>)>,
    gamepad: Option<Gamepad>,
    audio_allowed: bool,
    audio_failed: bool,
    pointer_look: Option<play::PointerLook>,
    pointer_mode: PointerMode,
    cursor: (f64, f64),
    held: Option<(f64, f64)>,
    swallowed_button: Option<MouseButton>,
    modifiers: ModifiersState,
    composing: bool,
    /// Active Multiverse Stage tile geometry `(cell, letterboxed_image, branch, output_size)`.
    stage_cells: Vec<(Placement, Placement, String, (u32, u32))>,
    /// Last tile click `(tile_index, when)` for double-click fullscreen toggle.
    last_stage_click: Option<(usize, Instant)>,
    /// Cached alpha-keyed Multiverse Stage HUD overlay (rebuilt on layout/focus
    /// changes, Atom Pen strokes, and at 4 Hz for smooth ms readouts).
    stage_overlay: Option<(StageOverlayKey, hud::Panel)>,
    /// Monotonic revision bumped whenever `stage_overlay` pixels are rebuilt.
    stage_overlay_rev: u64,
    /// Last time stage badge milliseconds were refreshed (4 Hz cadence).
    stage_badge_tick: Option<Instant>,
    /// Cached per-tile badge labels matching `stage_badge_tick`.
    stage_badge_labels: Vec<String>,
    /// Interactive tmux/Vim-style command palette (`F1`, `Cmd/Ctrl+K`, `Cmd/Ctrl+P`).
    cmd: crate::cmd::CommandPalette,
    /// Collapsible right-docked Studio Inspector drawer (`F12`, `Cmd/Ctrl+\`).
    pub inspector: crate::inspector::Inspector,
    /// Cached single-universe command bar / toast overlay panel.
    cmd_overlay: Option<(CmdOverlayKey, hud::Panel)>,
    /// Cached Inspector collapsed pill or expanded right drawer panel.
    inspector_overlay: Option<(InspectorOverlayKey, hud::Panel)>,
    /// Monotonic revision bumped whenever `inspector_overlay` pixels change.
    inspector_overlay_rev: u64,
    /// Optional dirty row range `(y0, y1)` for the most recent `inspector_overlay`
    /// update (populated by the 24 Hz living graph animation fast path).
    inspector_dirty_rows: Option<(u32, u32)>,
    /// Cached fullscreen alpha-keyed Atom Pen + HUD + Inspector composite overlay for
    /// single-universe mode (allocated only when multiple overlays or pen strokes exist).
    pen_overlay: Option<(PenOverlayKey, hud::Panel)>,
    /// Monotonic revision bumped whenever `pen_overlay` pixels change.
    pen_overlay_rev: u64,
    /// Smoothed frame time in milliseconds (updated at ~4 Hz for Inspector header).
    inspector_frame_ms: Option<f32>,
    /// Last time `inspector_frame_ms` was sampled.
    inspector_ms_tick: Option<Instant>,
    /// Locked `(image_placement, output_size)` while actively dragging an Atom
    /// Pen stroke so strokes never jump across Multiverse tile boundaries.
    pen_drag: Option<(Placement, (u32, u32))>,
    /// Whether the OS crosshair cursor is currently applied for Atom Pen mode.
    pen_cursor_applied: bool,
    /// Currently applied OS pointer cursor override for Inspector drag/resize handles.
    inspector_cursor: crate::inspector::InspectorCursor,
    /// Frozen scene dimensions held while actively dragging a docked panel's
    /// resize edge so `domain = window()` GPU Fields do not reallocate mid-drag.
    frozen_resize_dims: Option<[f32; 2]>,
    /// Timestamp of the last completed game frame evaluation (used to pace
    /// heavy live games during active UI pan/zoom/resize gestures).
    last_game_eval: Option<Instant>,
    /// Smoothed wall-clock total frame cost including GPU `show()` present wait
    /// (captures Metal swapchain backpressure missed by CPU submit time alone).
    last_full_frame_ms: Option<f32>,
    /// Last seen `inspector.revision()` to distinguish user UI interactions from
    /// passive 24 Hz graph pulse ticks.
    last_insp_user_rev: u64,
    /// Next scheduled periodic redraw deadline while the scene is resting so
    /// `about_to_wait` never spin-loops `window.request_redraw()` at 1,000+ FPS.
    next_resting_redraw: Option<Instant>,
    /// Most recent GPU presentation error already printed to stderr, used to
    /// deduplicate repeated swapchain/device-lost notices while keeping Player alive.
    last_present_error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StageOverlayKey {
    width: u32,
    height: u32,
    scale: u32,
    tiles: Vec<(Placement, Placement, String, bool, bool)>,
    footer: Option<String>,
    cmd_rev: u64,
    pen_rev: u64,
    insp_rev: u64,
    insp_open: bool,
    mark_label: Option<(i32, i32, u8, String)>,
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
    theme: crate::theme::InspectorTheme,
    open: bool,
    paused: bool,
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InspectorOverlayKey {
    base: InspectorStaticKey,
    canvas_rev: u64,
    graph_tick: u64,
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

fn panel_sig(pixels: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (pixels.len() as u64);
    let step = (pixels.len() / 64).max(1);
    for &p in pixels.iter().step_by(step) {
        h ^= u64::from(p);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct InspectorOverlayRef<'a> {
    panel: &'a hud::Panel,
    rev: u64,
    dirty_rows: Option<(u32, u32)>,
}

impl<H: WindowHooks> WindowRunner<H> {
    /// Creates a new window runner around `session`, `play`, and `hooks`.
    pub fn new(
        session: Session,
        mut play: Play,
        display: Option<Display>,
        gamepad: Option<Gamepad>,
        config: WindowConfig,
        hooks: H,
    ) -> Self {
        play.set_pointer_mode(match config.pointer_mode {
            PointerMode::Free => "free",
            PointerMode::Hold => "hold",
            PointerMode::Lock => "lock",
        });
        Self {
            session,
            play,
            hooks,
            scale: config.scale,
            requested: config.requested,
            window: None,
            #[cfg(feature = "software-blit")]
            surface: None,
            display,
            presenter: None,
            last_output: None,
            last_frame: None,
            loading_presented: false,
            last_size: (0, 0),
            audio: None,
            sound_worker: None,
            pending_audio_slice: None,
            offload_checked: None,
            gamepad,
            audio_allowed: config.audio_allowed,
            audio_failed: false,
            pointer_look: None,
            pointer_mode: config.pointer_mode,
            cursor: (0.0, 0.0),
            held: None,
            swallowed_button: None,
            modifiers: ModifiersState::empty(),
            composing: false,
            stage_cells: Vec::new(),
            last_stage_click: None,
            stage_overlay: None,
            stage_overlay_rev: 0,
            stage_badge_tick: None,
            stage_badge_labels: Vec::new(),
            cmd: crate::cmd::CommandPalette::default(),
            inspector: crate::inspector::Inspector::default(),
            cmd_overlay: None,
            inspector_overlay: None,
            inspector_overlay_rev: 0,
            inspector_dirty_rows: None,
            pen_overlay: None,
            pen_overlay_rev: 0,
            inspector_frame_ms: None,
            inspector_ms_tick: None,
            pen_drag: None,
            pen_cursor_applied: false,
            inspector_cursor: crate::inspector::InspectorCursor::Default,
            frozen_resize_dims: None,
            last_game_eval: None,
            last_full_frame_ms: None,
            last_insp_user_rev: 0,
            next_resting_redraw: None,
            last_present_error: None,
        }
    }

    fn note_present_error(&mut self, tag: &str, error: &str) {
        if self.last_present_error.as_deref() != Some(error) {
            eprintln!("{tag} failed: {error}");
            self.last_present_error = Some(error.to_owned());
        }
    }

    /// Last presented output Field Handle, if any.
    pub fn last_output(&self) -> Option<entelechy_kernel::Handle> {
        self.last_output
    }

    /// Physical 2-pane split viewport reserved for the live 3D scene (full
    /// window when Inspector is collapsed or floating, side/top pane when
    /// docked, empty `0x0` when Inspector is maximized).
    fn scene_viewport(&self, win_w: u32, win_h: u32, scale_px: u32) -> Placement {
        if self.play.is_standalone() {
            return Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h,
            };
        }
        self.inspector.scene_viewport(win_w, win_h, scale_px)
    }

    fn stage_viewport(&self, win_w: u32, win_h: u32, scale_px: u32) -> Placement {
        if self.play.is_standalone() {
            return Placement {
                x: 0,
                y: 0,
                width: win_w,
                height: win_h,
            };
        }
        self.inspector.stage_viewport(win_w, win_h, scale_px)
    }

    /// Current physical scene viewport dimensions, scale factor, and audio queue state.
    pub fn view(&self) -> View {
        let (window, scale) = match &self.window {
            Some(window) => {
                let size = window.inner_size();
                let scale = window.scale_factor() as f32;
                let scale_px = scale.round().max(1.0) as u32;
                let dims = if let Some(frozen) = self.frozen_resize_dims {
                    frozen
                } else {
                    let vp = self.scene_viewport(size.width, size.height, scale_px);
                    if vp.width > 0 && vp.height > 0 {
                        [vp.width as f32, vp.height as f32]
                    } else {
                        [size.width as f32, size.height as f32]
                    }
                };
                (dims, scale)
            }
            None => {
                let (w, h) = self.requested.unwrap_or(DEFAULT_WINDOW);
                ([w as f32, h as f32], 1.0)
            }
        };
        View {
            window,
            scale,
            rate: self.audio.as_ref().map_or(0.0, |audio| audio.rate() as f32),
            queued: self.audio.as_ref().map_or(0, Audio::queued),
        }
    }

    fn device_is_ahead(&self) -> bool {
        self.sound_worker.is_none() && self.audio.as_ref().is_some_and(|audio| !audio.has_room())
    }

    /// Synchronizes hardware audio stream pause and any offloaded sound
    /// worker's clock with `self.play.paused()`.
    pub fn sync_audio_pause(&mut self) {
        let paused = self.play.paused();
        if let Some(audio) = &mut self.audio {
            audio.set_paused(paused);
        }
        if let Some(worker) = &self.sound_worker {
            worker.sync_clock(
                self.play.time(),
                paused,
                self.play.held_input(),
                self.session.state_epoch(),
            );
        }
    }

    /// Stops any offloaded background audio worker and detaches session offload.
    pub fn stop_sound_worker(&mut self) {
        if let Some(mut worker) = self.sound_worker.take() {
            worker.stop();
        }
        self.pending_audio_slice = None;
        self.session.set_audio_offload(None);
    }

    fn extra_pinned(&self) -> Vec<NodeId> {
        self.play.preview_node().cloned().into_iter().collect()
    }

    fn reconcile_audio_before_frame(&mut self) {
        if !self.audio_allowed || self.audio_failed || self.play.replaying() {
            if self.sound_worker.is_some() || self.pending_audio_slice.is_some() {
                self.stop_sound_worker();
            }
            return;
        }
        let Some(current) = self.session.shared_graph() else {
            return;
        };
        let preview = self.play.preview_node().cloned();

        if let Some(worker) = &self.sound_worker {
            if let Some(error) = worker.take_error() {
                eprintln!("audio worker fallback: {error}");
                self.stop_sound_worker();
                self.offload_checked = Some((current, preview));
                return;
            }
            if preview
                .as_ref()
                .is_some_and(|node| worker.slice().private_nodes.contains(node))
            {
                self.stop_sound_worker();
                return;
            }
            if !Arc::ptr_eq(worker.source_graph(), &current) {
                let extra = self.extra_pinned();
                if let Some(slice) = self.session.audio_slice(&extra)
                    && let Some(modules) = self.session.audio_modules(&slice)
                {
                    self.session.set_audio_offload(Some(&slice));
                    if let Some(worker) = &mut self.sound_worker {
                        worker.hot_reload(Some(current), Some(slice), modules);
                    }
                } else {
                    self.stop_sound_worker();
                    self.offload_checked = Some((current, preview));
                }
            }
            self.sync_audio_pause();
            return;
        }

        if let Some((for_graph, _)) = &self.pending_audio_slice
            && !Arc::ptr_eq(for_graph, &current)
        {
            self.pending_audio_slice = None;
            self.session.set_audio_offload(None);
        }

        if self.pending_audio_slice.is_none() {
            let already_checked = self
                .offload_checked
                .as_ref()
                .is_some_and(|(g, p)| Arc::ptr_eq(g, &current) && *p == preview);
            if !already_checked {
                let extra = self.extra_pinned();
                if let Some(slice) = self.session.audio_slice(&extra) {
                    self.session.set_audio_offload(Some(&slice));
                    self.pending_audio_slice = Some((current, slice));
                } else {
                    self.offload_checked = Some((current, preview));
                }
            }
        }
    }

    fn sync_audio_after_frame(&mut self, view: View, sound: Option<entelechy_kernel::Handle>) {
        if !self.audio_allowed || self.audio_failed {
            return;
        }
        if self.play.replaying() {
            self.sound(sound);
            return;
        }

        if let Some((for_graph, slice)) = self.pending_audio_slice.take() {
            let current = self.session.shared_graph();
            let same_graph = current.as_ref().is_some_and(|g| Arc::ptr_eq(g, &for_graph));
            if same_graph && self.start_sound_worker(for_graph.clone(), slice, view) {
                return;
            }
            self.session.set_audio_offload(None);
            self.offload_checked = Some((for_graph, self.play.preview_node().cloned()));
            if sound.is_some() {
                self.sound(sound);
            }
            return;
        }

        if self.sound_worker.is_some() {
            self.update_sound_worker(view);
            return;
        }

        if let Some(audio) = &mut self.audio {
            audio.set_paused(self.play.paused());
        }
        self.sound(sound);
    }

    fn start_sound_worker(
        &mut self,
        source_graph: Arc<Graph>,
        slice: AudioSlice,
        view: View,
    ) -> bool {
        let Some(modules) = self.session.audio_modules(&slice) else {
            return false;
        };
        let empty = BTreeMap::new();
        let Some(snapshot) = self
            .session
            .capture_audio_snapshot_live(&slice, &empty, true)
        else {
            return false;
        };
        let mut known_externals = BTreeMap::new();
        for (name, handle, _) in &snapshot.changed_externals {
            known_externals.insert(name.clone(), *handle);
        }
        let initial_rate = self
            .audio
            .as_ref()
            .map_or(48_000.0, |audio| audio.rate() as f32);
        let Ok((prepared, primed)) = PreparedWorker::prepare(
            slice,
            modules,
            snapshot,
            self.play.held_input(),
            view.window,
            view.scale,
            self.play.time(),
            self.play.paused(),
            self.session.state_epoch(),
            initial_rate,
        ) else {
            return false;
        };

        // Reopen primed on fresh first-block geometry so the ring opens with
        // real PCM queued before playback begins.
        self.audio = None;
        let audio = match Audio::open_primed(primed.frames, &primed.words, primed.channels) {
            Ok(mut audio) => {
                audio.set_paused(self.play.paused());
                let desc = audio.describe();
                eprintln!("audio: {desc} (dedicated audio clock)");
                self.play.sound_opened(desc);
                audio
            }
            Err(error) => {
                eprintln!("audio unavailable: {error}");
                self.audio_failed = true;
                return false;
            }
        };
        let feeder = audio.feeder();
        match prepared.spawn(source_graph, known_externals, feeder) {
            Ok(worker) => {
                self.audio = Some(audio);
                self.sound_worker = Some(worker);
                true
            }
            Err(error) => {
                eprintln!("audio worker unavailable: {error}");
                false
            }
        }
    }

    fn update_sound_worker(&mut self, view: View) {
        let Some(current) = self.session.shared_graph() else {
            self.stop_sound_worker();
            return;
        };
        let (graph_changed, kernels_changed) = {
            let Some(worker) = &self.sound_worker else {
                return;
            };
            let graph_changed = !Arc::ptr_eq(worker.source_graph(), &current);
            let kernels_changed = worker.slice().kernels.iter().any(|id| {
                self.session.runtime().kernel(id).map(|v| v.generation())
                    != worker.generations().get(id).copied()
            });
            (graph_changed, kernels_changed)
        };

        if graph_changed {
            let extra = self.extra_pinned();
            if let Some(slice) = self.session.audio_slice(&extra)
                && let Some(modules) = self.session.audio_modules(&slice)
            {
                self.session.set_audio_offload(Some(&slice));
                if let Some(worker) = &mut self.sound_worker {
                    worker.hot_reload(Some(current), Some(slice), modules);
                }
            } else {
                self.stop_sound_worker();
                self.offload_checked = Some((current, self.play.preview_node().cloned()));
                return;
            }
        } else if kernels_changed {
            let modules = self
                .sound_worker
                .as_ref()
                .and_then(|worker| self.session.audio_modules(worker.slice()));
            if let Some(modules) = modules {
                if let Some(worker) = &mut self.sound_worker {
                    worker.hot_reload(None, None, modules);
                }
            } else {
                self.stop_sound_worker();
                self.offload_checked = Some((current, self.play.preview_node().cloned()));
                return;
            }
        }

        let snapshot = self.sound_worker.as_ref().and_then(|worker| {
            self.session.capture_audio_snapshot_live(
                worker.slice(),
                worker.known_externals(),
                false,
            )
        });
        let Some(snapshot) = snapshot else {
            self.stop_sound_worker();
            if let Some(g) = self.session.shared_graph() {
                self.offload_checked = Some((g, self.play.preview_node().cloned()));
            }
            return;
        };
        let paused = self.play.paused();
        if let Some(audio) = &mut self.audio {
            audio.set_paused(paused);
        }
        if let Some(worker) = &mut self.sound_worker {
            worker.publish_frame(
                Some(snapshot),
                self.play.held_input(),
                view.window,
                view.scale,
                self.play.time(),
                paused,
                self.session.state_epoch(),
            );
        }
    }

    /// Prints queued `Play` status lines to standard error.
    pub fn say(&mut self) {
        for line in self.play.said() {
            eprintln!("{line}");
        }
    }

    /// Confirms the frame in flight; returns whether it committed cleanly.
    pub fn confirm(&mut self) -> bool {
        let confirmed = self.play.confirm(&mut self.session);
        self.say();
        confirmed
    }

    /// Evaluates and presents one window frame.
    pub fn frame(&mut self) -> Option<entelechy_graph::Report> {
        if let Some(gamepad) = &mut self.gamepad {
            gamepad.poll(&mut self.play);
        }
        if self.session.stage_is_active() {
            let view = self.view();
            return self.frame_stage(view);
        }
        self.reconcile_audio_before_frame();
        let view = self.view();
        let cmd_changed = self.refresh_cmd_overlay(view);
        let insp_rev_before = self.inspector_overlay_rev;
        let insp_user_changed = self.inspector.revision() != self.last_insp_user_rev;
        self.last_insp_user_rev = self.inspector.revision();
        self.refresh_inspector_overlay(view);
        let insp_changed = self.inspector_overlay_rev != insp_rev_before;

        // Decoupled UI-priority presentation for heavy live games:
        // 1. When maximized on GRAPH and the 3D viewport is 100% occluded (not
        //    replaying, not serving, no active audio), pace invisible scene
        //    ticks to ~4 Hz so mega-graphs pan/zoom at locked display Hz.
        // 2. For heavy scenes (large node graphs >=24 nodes, or >4 ms CPU/GPU
        //    or >8 ms full present frame time including Metal swapchain wait),
        //    prioritize pure UI geometry gestures (pan/zoom/drag/resize) and
        //    user UI clicks/hovers immediately on the cached GPU picture
        //    instead of blocking behind a heavy 3D GPU frame — while keeping
        //    live parameter scrubbing and idle playback 100% unthrottled.
        if let Some(output) = self.last_output {
            let max_graph_occluded = self.inspector.is_maximized()
                && self.inspector.active_tab() == crate::inspector::InspectorTab::Graph
                && !self.play.replaying()
                && !self.hooks.is_serving()
                && self.audio.is_none()
                && self
                    .last_game_eval
                    .is_some_and(|t| t.elapsed() < Duration::from_millis(250));
            let node_count = self.session.graph().map_or(0, |g| g.nodes.len());
            let gpu_ms = self.play.stats_snapshot().gpu_ms.unwrap_or(0.0) as f32;
            let heavy_scene = node_count >= 24
                || self.inspector_frame_ms.is_some_and(|ms| ms > 4.0)
                || self.last_full_frame_ms.is_some_and(|ms| ms > 8.0)
                || gpu_ms > 4.0;
            let gesture_ui_priority = heavy_scene
                && (insp_changed || cmd_changed)
                && self.inspector.is_ui_gesture_active()
                && self
                    .last_game_eval
                    .is_some_and(|t| t.elapsed() < Duration::from_millis(75));
            let interact_ui_priority = heavy_scene
                && insp_user_changed
                && self.inspector.is_open()
                && !self.inspector.is_param_scrubbing()
                && self
                    .last_game_eval
                    .is_some_and(|t| t.elapsed() < Duration::from_millis(50));
            if max_graph_occluded || gesture_ui_priority || interact_ui_priority {
                let (placement, _, _) = self.show(output);
                if placement.is_some() {
                    self.play.landed(placement, self.last_size);
                }
                return None;
            }
        }

        let eval_start = Instant::now();
        let frame = self.play.frame(&mut self.session, view);
        self.say();
        match frame {
            Frame::Wait => {
                if self.last_output.is_some() && (insp_changed || cmd_changed || self.cmd.is_open())
                {
                    if let Some(output) = self.last_output {
                        let (placement, _, _) = self.show(output);
                        if placement.is_some() {
                            self.play.landed(placement, self.last_size);
                        }
                    }
                } else if self.play.panel().is_some() && self.show_blank_overlay() {
                    self.loading_presented = true;
                }
                None
            }
            Frame::Failed => {
                let placement = self.show_failed();
                self.play.landed(placement, self.last_size);
                None
            }
            Frame::Shown(shown) => {
                let elapsed_ms = eval_start.elapsed().as_secs_f32() * 1000.0;
                let now = Instant::now();
                self.last_game_eval = Some(now);
                // Pace header ms badge updates to 1 Hz and freeze during active
                // UI gestures so minor decimal jitter never busts the 24 Hz
                // partial-row overlay upload cache.
                if !self.inspector.is_ui_gesture_active()
                    && self
                        .inspector_ms_tick
                        .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(1))
                {
                    self.inspector_ms_tick = Some(now);
                    self.inspector_frame_ms = Some(match self.inspector_frame_ms {
                        Some(prev) => prev * 0.65 + elapsed_ms * 0.35,
                        None => elapsed_ms,
                    });
                }
                self.last_output = Some(shown.picture);
                // Feed or synchronize audio before swapchain presentation so
                // VSync or display waits never delay the sound ring.
                self.sync_audio_after_frame(view, shown.sound);
                let presenting = clock();
                let (placement, path, downloaded) = self.show(shown.picture);
                let full_ms = eval_start.elapsed().as_secs_f32() * 1000.0;
                self.last_full_frame_ms = Some(match self.last_full_frame_ms {
                    Some(prev) => prev * 0.70 + full_ms * 0.30,
                    None => full_ms,
                });
                self.play.placed(
                    placement,
                    self.last_size,
                    path,
                    downloaded,
                    clock() - presenting,
                );
                if let Some(look) = self.play.pointer_look(&mut self.session, &shown.report) {
                    self.pointer_look = Some(look);
                }
                Some(shown.report)
            }
        }
    }

    /// Evaluates every staged parallel universe and presents all tiles in a
    /// single zero-readback GPU pass (or software blit fallback), routing
    /// keyboard, pointer, gamepad, and audio exclusively to the focused tile.
    fn frame_stage(&mut self, view: View) -> Option<entelechy_graph::Report> {
        if self.sound_worker.is_some() || self.pending_audio_slice.is_some() {
            self.stop_sound_worker();
        }
        let window_minimized = self.window.as_ref().is_some_and(|window| {
            let s = window.inner_size();
            s.width == 0 || s.height == 0
        });
        let (win_w, win_h) = match &self.window {
            Some(window) => {
                let s = window.inner_size();
                (s.width.max(1), s.height.max(1))
            }
            None => (
                view.window[0].round().max(1.0) as u32,
                view.window[1].round().max(1.0) as u32,
            ),
        };
        let scale_px_stage = view.scale.round().max(1.0) as u32;
        let stage_vp = self.stage_viewport(win_w, win_h, scale_px_stage);
        let (focused_ctx, base_ctx, sync_due) = self.play.take_stage_contexts(view);
        let mut stage_frame = self.session.evaluate_stage_frame_with_sync(
            &focused_ctx,
            &base_ctx,
            stage_vp.width.max(1),
            stage_vp.height.max(1),
            view.scale,
            sync_due,
        );
        for t in &mut stage_frame.tiles {
            t.cell.x = t.cell.x.saturating_add(stage_vp.x);
            t.cell.y = t.cell.y.saturating_add(stage_vp.y);
        }

        // Route audio exclusively from the focused universe.
        if let Some(audio) = &mut self.audio {
            audio.set_paused(self.play.paused());
        }
        self.sound(stage_frame.focused_sound);

        // Refresh per-tile badge labels immediately on structural/focus/error
        // changes, and otherwise at 4 Hz so GPU overlay uploads stay at 0 B/frame.
        let now = Instant::now();
        let bg_tag =
            if self.session.stage_background() == entelechy_session::StageBackground::Frozen {
                " · hold"
            } else {
                ""
            };
        let active_agents_by_branch: std::collections::BTreeMap<String, String> = self
            .play
            .attention()
            .mentions()
            .iter()
            .filter(|m| {
                m.role == play::attention::MentionRole::Human
                    && m.status == play::attention::MentionStatus::Working
            })
            .map(|m| {
                let branch = m.universe.as_deref().unwrap_or("main").to_owned();
                let who = m
                    .claimed_by
                    .as_deref()
                    .unwrap_or(m.target.as_str())
                    .to_owned();
                (branch, who)
            })
            .collect();
        let tick_due = self
            .stage_badge_tick
            .is_none_or(|t| now.duration_since(t) >= Duration::from_millis(250))
            || self.stage_badge_labels.len() != stage_frame.tiles.len();
        if tick_due {
            self.stage_badge_tick = Some(now);
            self.stage_badge_labels = stage_frame
                .tiles
                .iter()
                .map(|t| {
                    let ai_tag = active_agents_by_branch
                        .get(&t.branch)
                        .map(|who| format!(" · @{who}..."))
                        .unwrap_or_default();
                    if t.error.is_some() {
                        format!("[{}] {} · fault{ai_tag}", t.index + 1, t.branch)
                    } else if t.focused {
                        format!(
                            "[{}] {} · {:.1}ms{ai_tag}",
                            t.index + 1,
                            t.branch,
                            t.frame_ms
                        )
                    } else {
                        format!(
                            "[{}] {} · {:.1}ms{bg_tag}{ai_tag}",
                            t.index + 1,
                            t.branch,
                            t.frame_ms
                        )
                    }
                })
                .collect();
        } else {
            // Keep focus/error/AI-working state exact even between 4 Hz millisecond ticks.
            for (idx, t) in stage_frame.tiles.iter().enumerate() {
                if let Some(label) = self.stage_badge_labels.get_mut(idx) {
                    let ai_tag = active_agents_by_branch
                        .get(&t.branch)
                        .map(|who| format!(" · @{who}..."))
                        .unwrap_or_default();
                    let wants_fault = t.error.is_some();
                    let has_ai = label.contains(" · @");
                    if wants_fault != label.contains(" · fault")
                        || has_ai != !ai_tag.is_empty()
                        || !label.starts_with(&format!("[{}] {}", t.index + 1, t.branch))
                    {
                        *label = if wants_fault {
                            format!("[{}] {} · fault{ai_tag}", t.index + 1, t.branch)
                        } else if t.focused {
                            format!(
                                "[{}] {} · {:.1}ms{ai_tag}",
                                t.index + 1,
                                t.branch,
                                t.frame_ms
                            )
                        } else {
                            format!(
                                "[{}] {} · {:.1}ms{bg_tag}{ai_tag}",
                                t.index + 1,
                                t.branch,
                                t.frame_ms
                            )
                        };
                    }
                }
            }
        }

        self.cmd.tick_toast();
        self.refresh_inspector_overlay(view);
        let stage_st = self.session.stage_status();
        let dormant_tag = if stage_st.dormant_count > 0 {
            format!(" · {}z", stage_st.dormant_count)
        } else {
            String::new()
        };
        let footer = if stage_st.total_pages > 1 {
            format!(
                "p{}/{} · {}w{dormant_tag} · {} · cmd+k",
                stage_st.page + 1,
                stage_st.total_pages,
                stage_st.total_branches,
                stage_st.background.as_str()
            )
        } else {
            format!(
                "{}x{}{dormant_tag} · {} · cmd+k",
                stage_st.cols,
                stage_st.rows,
                stage_st.background.as_str()
            )
        };
        let scale_px = view.scale.round().max(1.0) as u32;
        let cmd_rev = self.cmd.revision();
        let pen_rev = self.play.pen_revision();
        let tile_img_info: Vec<(Placement, (u32, u32))> = stage_frame
            .tiles
            .iter()
            .map(|t| {
                let sz = t
                    .picture
                    .and_then(|h| self.session.runtime().host().image_size(h).ok())
                    .unwrap_or((0, 0));
                let img_place = if sz.0 > 0 && sz.1 > 0 {
                    entelechy_gpu::present::placement_in(sz.0, sz.1, t.cell)
                } else {
                    t.cell
                };
                (img_place, sz)
            })
            .collect();
        let focused_mark_info = {
            let now_s = self.play.now();
            let focused_place = tile_img_info
                .get(stage_frame.focused_index)
                .copied()
                .unwrap_or((Placement::default(), (0, 0)));
            let focused_cell = stage_frame
                .tiles
                .get(stage_frame.focused_index)
                .map(|t| t.cell);
            self.play
                .attention()
                .active_mark(&focused_place.0, focused_place.1, now_s)
                .and_then(|active| {
                    let label = self.play.attention().mark(now_s)?.label.as_ref()?.clone();
                    Some((active, label, focused_cell))
                })
        };
        let stage_mark_sig = focused_mark_info.as_ref().map(|(m, label, _)| {
            (
                m.x.round() as i32,
                m.y.round() as i32,
                (m.alpha * 32.0).round() as u8,
                label.clone(),
            )
        });
        let overlay_key = StageOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            tiles: stage_frame
                .tiles
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    (
                        t.cell,
                        tile_img_info[i].0,
                        self.stage_badge_labels.get(i).cloned().unwrap_or_default(),
                        t.focused,
                        t.error.is_some(),
                    )
                })
                .collect(),
            footer: Some(footer.clone()),
            cmd_rev,
            pen_rev,
            insp_rev: self.inspector_overlay_rev,
            insp_open: self.inspector.is_open(),
            mark_label: stage_mark_sig,
        };
        let needs_rebuild = self
            .stage_overlay
            .as_ref()
            .is_none_or(|(k, _)| *k != overlay_key);
        if needs_rebuild {
            let badges: Vec<hud::MultiverseTileBadge<'_>> = stage_frame
                .tiles
                .iter()
                .enumerate()
                .map(|(i, t)| hud::MultiverseTileBadge {
                    cell: t.cell,
                    label: self
                        .stage_badge_labels
                        .get(i)
                        .map(String::as_str)
                        .unwrap_or(""),
                    focused: t.focused,
                    failed: t.error.is_some(),
                })
                .collect();
            let mut panel =
                hud::multiverse_overlay_with_footer(&badges, Some(&footer), win_w, win_h, scale_px);
            if !self.play.is_standalone() {
                let att = self.play.attention();
                for (i, t) in stage_frame.tiles.iter().enumerate() {
                    let img_place = tile_img_info[i].0;
                    for stroke in att.strokes() {
                        let on_tile = stroke.universe.as_deref() == Some(t.branch.as_str())
                            || (stroke.universe.is_none() && t.branch == "main");
                        if !on_tile {
                            continue;
                        }
                        let pts: Vec<(f32, f32)> = stroke
                            .points
                            .iter()
                            .map(|pt| pt.to_window(&img_place))
                            .collect();
                        hud::draw_stroke_keyed(
                            &mut panel,
                            &pts,
                            stroke.closed,
                            stroke.color.rgb24(),
                            scale_px,
                            Some(stroke.id),
                            Some(t.cell),
                        );
                    }
                    if let Some(active) = att.active_stroke() {
                        let on_tile = active.universe.as_deref() == Some(t.branch.as_str())
                            || (active.universe.is_none() && t.branch == "main");
                        if on_tile {
                            let pts: Vec<(f32, f32)> = active
                                .points
                                .iter()
                                .map(|pt| pt.to_window(&img_place))
                                .collect();
                            hud::draw_stroke_keyed(
                                &mut panel,
                                &pts,
                                false,
                                active.color.rgb24(),
                                scale_px,
                                None,
                                Some(t.cell),
                            );
                        }
                    }
                }
                if let Some((active, label, clip_cell)) = &focused_mark_info {
                    hud::draw_mark_label_keyed(
                        &mut panel,
                        active.x,
                        active.y,
                        active.radius,
                        active.alpha,
                        label,
                        scale_px,
                        *clip_cell,
                    );
                }
                if self.play.pen_active() {
                    let focused_u = stage_st.focused_branch.as_deref();
                    let count = att
                        .strokes()
                        .iter()
                        .filter(|s| s.matches_universe(focused_u))
                        .count();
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
            }
            if let Some((_, insp_panel)) = &self.inspector_overlay {
                hud::stamp_panel_alpha(&mut panel, insp_panel);
            }
            if let Some(cmd_panel) = self.cmd.render_panel(&self.session, win_w, win_h, scale_px) {
                hud::stamp_panel_keyed(&mut panel, &cmd_panel);
            }
            self.stage_overlay = Some((overlay_key, panel));
            self.stage_overlay_rev = self.stage_overlay_rev.wrapping_add(1).max(1);
        }

        let focused_reticle = self.play.active_reticle().map(|m| Reticle {
            x: m.x,
            y: m.y,
            radius: m.radius,
            alpha: m.alpha,
        });

        let mut presented_placements: Option<Vec<Placement>> = None;
        let mut presented_sizes: Vec<(u32, u32)> = vec![(0, 0); stage_frame.tiles.len()];

        // Zero-readback GPU multi-tile presentation path.
        if self.window.is_some() && self.presenter.is_some() && self.display.is_some() {
            if window_minimized {
                presented_placements = Some(stage_frame.tiles.iter().map(|t| t.cell).collect());
            } else {
                let mut gpu_tiles = Vec::with_capacity(stage_frame.tiles.len());
                for (idx, tile) in stage_frame.tiles.iter().enumerate() {
                    if let Some(handle) = tile.picture
                        && let Some((device, w, h, encoding)) = self.session.on_device(handle)
                    {
                        presented_sizes[idx] = (w, h);
                        gpu_tiles.push(Tile {
                            device: Some(device),
                            width: w,
                            height: h,
                            encoding,
                            cell: tile.cell,
                            reticle: if tile.focused { focused_reticle } else { None },
                        });
                    } else {
                        gpu_tiles.push(Tile {
                            device: None,
                            width: 0,
                            height: 0,
                            encoding: entelechy_kernel::Encoding::Word,
                            cell: tile.cell,
                            reticle: None,
                        });
                    }
                }
                let overlay = self.stage_overlay.as_ref().map(|(_, p)| Overlay {
                    pixels: &p.pixels,
                    width: p.width,
                    height: p.height,
                    centered: false,
                    origin: Some((0, 0)),
                    keyed: true,
                    reticle: None,
                    revision: Some(self.stage_overlay_rev),
                    dirty_rows: None,
                });
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    window.pre_present_notify();
                    display.present_tiles(presenter, &gpu_tiles, win_w, win_h, overlay)
                };
                match result {
                    Ok(Some(placements)) => {
                        self.last_present_error = None;
                        presented_placements = Some(placements);
                    }
                    Ok(None) => {
                        presented_placements =
                            Some(stage_frame.tiles.iter().map(|t| t.cell).collect());
                    }
                    Err(err) => {
                        self.note_present_error("present_tiles", &err);
                        presented_placements =
                            Some(stage_frame.tiles.iter().map(|t| t.cell).collect());
                    }
                }
            }
        }

        // Software blit fallback (CPU / JIT backends or non-resident tiles).
        #[cfg(feature = "software-blit")]
        if presented_placements.is_none()
            && let (Some(window), Some(surface)) = (&self.window, &mut self.surface)
        {
            let size = window.inner_size();
            if let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
                && surface.resize(w, h).is_ok()
                && let Ok(mut buffer) = surface.buffer_mut()
            {
                buffer.fill(0x000A_0B0E);
                let mut placements = Vec::with_capacity(stage_frame.tiles.len());
                for (idx, tile) in stage_frame.tiles.iter().enumerate() {
                    if let Some(handle) = tile.picture
                        && let Ok(img) = self.session.picture(handle)
                    {
                        let (iw, ih) = (img.width(), img.height());
                        presented_sizes[idx] = (iw, ih);
                        let placed = play::present_into(
                            img.pixels(),
                            iw,
                            ih,
                            tile.cell,
                            size.width,
                            size.height,
                            &mut buffer,
                        );
                        placements.push(placed);
                    } else {
                        placements.push(tile.cell);
                    }
                }
                if let Some(mark) = self.play.active_reticle() {
                    hud::stamp_reticle(mark, &mut buffer, size.width, size.height);
                }
                if let Some((_, panel)) = &self.stage_overlay {
                    hud::stamp_keyed(panel, &mut buffer, size.width, size.height);
                }
                let _ = buffer.present();
                presented_placements = Some(placements);
            }
        }

        let placements = presented_placements
            .unwrap_or_else(|| stage_frame.tiles.iter().map(|t| t.cell).collect());
        self.stage_cells = stage_frame
            .tiles
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let img_place = placements.get(i).copied().unwrap_or(t.cell);
                let sz = if presented_sizes[i] != (0, 0) {
                    presented_sizes[i]
                } else {
                    tile_img_info[i].1
                };
                (t.cell, img_place, t.branch.clone(), sz)
            })
            .collect();

        // Update Play's landed placement & size to the focused tile so pointer
        // coordinates and shared attention map directly into the focused game.
        if let Some(focused_tile) = stage_frame.tiles.get(stage_frame.focused_index) {
            self.last_output = focused_tile.picture;
            let focused_size = presented_sizes
                .get(stage_frame.focused_index)
                .copied()
                .unwrap_or((0, 0));
            if focused_size != (0, 0) {
                self.last_size = focused_size;
            }
            let focused_place = placements
                .get(stage_frame.focused_index)
                .copied()
                .unwrap_or(focused_tile.cell);
            self.play.landed(Some(focused_place), self.last_size);
        }

        stage_frame.focused_report
    }

    /// Refreshes the window's title from [`WindowHooks::title`].
    pub fn update_title(&self) {
        if let Some(window) = &self.window {
            window.set_title(&self.hooks.title(&self.session));
        }
    }

    /// Resets transient output, audio, and cursor state after switching scenes.
    pub fn after_scene_switch(&mut self) {
        self.stop_sound_worker();
        self.offload_checked = None;
        self.last_output = None;
        self.last_frame = None;
        self.last_size = (0, 0);
        self.loading_presented = false;
        self.stage_cells.clear();
        self.last_stage_click = None;
        self.stage_overlay = None;
        self.stage_badge_tick = None;
        self.stage_badge_labels.clear();
        self.cmd_overlay = None;
        self.inspector_overlay = None;
        self.inspector_dirty_rows = None;
        self.frozen_resize_dims = None;
        self.last_game_eval = None;
        self.last_full_frame_ms = None;
        self.inspector.on_scene_switch();
        self.pen_overlay = None;
        self.pen_drag = None;
        self.audio = None;
        self.audio_failed = false;
        self.pointer_look = Some(play::PointerLook::System);
        self.say();
        self.update_title();
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    /// Resizes the window to fit `(width, height) * scale` when no explicit
    /// `--window` size was requested.
    pub fn fit_initial_output(&self, width: u32, height: u32) {
        if self.requested.is_some() || width == 0 || height == 0 {
            return;
        }
        let wanted = (width * self.scale, height * self.scale);
        if wanted != DEFAULT_WINDOW
            && let Some(window) = &self.window
        {
            let _ = window.request_inner_size(LogicalSize::new(wanted.0, wanted.1));
        }
    }

    fn refresh_cmd_overlay(&mut self, view: View) -> bool {
        self.cmd.tick_toast();
        if !self.cmd.is_open() && self.cmd.active_toast().is_none() {
            return self.cmd_overlay.take().is_some();
        }
        let (win_w, win_h) = match &self.window {
            Some(window) => {
                let s = window.inner_size();
                (s.width.max(1), s.height.max(1))
            }
            None => (
                view.window[0].round().max(1.0) as u32,
                view.window[1].round().max(1.0) as u32,
            ),
        };
        let scale_px = view.scale.round().max(1.0) as u32;
        let st = self.session.stage_status();
        let key = CmdOverlayKey {
            width: win_w,
            height: win_h,
            scale: scale_px,
            cmd_rev: self.cmd.revision(),
            focused_branch: st.focused_branch,
            stage_page: st.page,
            total_branches: st.total_branches,
        };
        let needs_rebuild = self.cmd_overlay.as_ref().is_none_or(|(k, _)| *k != key);
        if needs_rebuild {
            self.cmd_overlay = self
                .cmd
                .render_panel(&self.session, win_w, win_h, scale_px)
                .map(|panel| (key, panel));
            return true;
        }
        false
    }

    fn refresh_inspector_overlay(&mut self, view: View) {
        if self.play.is_standalone() {
            self.inspector_overlay = None;
            self.inspector_dirty_rows = None;
            return;
        }
        self.inspector.tick();
        let selected_node = self.inspector.selected_graph_node().map(str::to_owned);
        self.play.set_selected_node(selected_node.clone());
        self.inspector
            .sync_mentions(self.play.attention().mentions());
        self.play
            .set_telemetry_active(&mut self.session, self.inspector.wants_debug_telemetry());
        let (win_w, win_h) = match &self.window {
            Some(window) => {
                let s = window.inner_size();
                (s.width.max(1), s.height.max(1))
            }
            None => (
                view.window[0].round().max(1.0) as u32,
                view.window[1].round().max(1.0) as u32,
            ),
        };
        let scale_px = view.scale.round().max(1.0) as u32;
        let mut proto = self.hooks.protocol_status();
        let host_now = self.play.now();
        let online_now = self.play.online_agents();
        proto.online_agents = online_now.iter().map(|a| a.name.clone()).collect();
        let active_u_now = self.active_universe_name();
        self.inspector.set_session_universe(active_u_now.clone());
        let busy_rec = self
            .play
            .attention()
            .mentions()
            .iter()
            .rev()
            .find(|m| {
                m.role == play::attention::MentionRole::Human
                    && m.status == play::attention::MentionStatus::Working
                    && active_u_now.as_deref().is_some_and(|u| {
                        m.universe
                            .as_deref()
                            .unwrap_or("main")
                            .eq_ignore_ascii_case(u)
                    })
            })
            .or_else(|| {
                self.play.attention().mentions().iter().rev().find(|m| {
                    m.role == play::attention::MentionRole::Human
                        && m.status == play::attention::MentionStatus::Working
                })
            });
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
        let working_tick =
            if proto.busy_agent.is_some() || self.play.attention().has_active_mentions() {
                (host_now * 4.0) as u64
            } else {
                0
            };
        let active_u = self.active_universe_name();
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
        let mut agents_sig = 0xcbf2_9ce4_8422_2325u64
            ^ (proto.online_agents.len() as u64)
            ^ (u64::from(proto.agent_running) << 32);
        for name in &proto.online_agents {
            agents_sig = fnv_bytes(agents_sig, name.as_bytes());
        }
        if let Some(busy) = &proto.busy_agent {
            agents_sig = fnv_bytes(agents_sig ^ 0x55AA, busy.as_bytes());
        }
        let selected_node_sig = fnv_opt_str(selected_node.as_deref());
        let mentions_rev = self.play.mentions_revision();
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
        let param_count = self.session.graph().map(|g| g.params.len()).unwrap_or(0);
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
        let ms_tenths = self.inspector_frame_ms.map(|m| (m * 10.0).round() as u32);
        let debug_tick = if self.inspector.wants_debug_telemetry() {
            (clock() * 4.0) as u64
        } else {
            0
        };
        let graph_tick = if self.inspector.wants_graph_animation() && !self.play.paused() {
            (clock() * 24.0) as u64
        } else {
            0
        };
        let preview_sig = fnv_opt_str(self.play.preview_node().map(|n| n.0.as_ref()));
        let pen_active = self.play.pen_active();
        let pen_color_idx = match self.play.pen_color() {
            play::attention::PenColor::Crimson => 0,
            play::attention::PenColor::Gold => 1,
            play::attention::PenColor::Cyan => 2,
            play::attention::PenColor::Emerald => 3,
        };
        let st = self.session.stage_status();
        let stage_branch_sig = fnv_opt_str(st.focused_branch.as_deref());
        let stage_worlds = st.total_branches.max(1);
        let key = InspectorOverlayKey {
            base: InspectorStaticKey {
                width: win_w,
                height: win_h,
                scale: scale_px,
                chrome_rev: self.inspector.chrome_revision(),
                theme: self.inspector.theme(),
                open: self.inspector.is_open(),
                paused: self.play.paused(),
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
        let anim_time = if self.play.paused() {
            self.play.time() as f32
        } else {
            clock() as f32
        };

        // Fast-path 1 (24 Hz living dataflow tick): only `graph_tick` advanced;
        // update only the cached graph canvas animation layer in place with a
        // tight partial GPU row band.
        if let Some((prev_key, panel)) = &mut self.inspector_overlay
            && prev_key.base == key.base
            && prev_key.canvas_rev == key.canvas_rev
            && prev_key.graph_tick != key.graph_tick
            && let Some(dirty) = self.inspector.render_graph_animation_only(panel, anim_time)
        {
            *prev_key = key;
            self.inspector_overlay_rev = self.inspector_overlay_rev.wrapping_add(1).max(1);
            self.inspector_dirty_rows = Some(dirty);
            return;
        }

        // Fast-path 2 (pure graph canvas interaction: pan, zoom, node drag, star hover):
        // outer chrome, tabs, splitter, and parameter pane are untouched; repaint
        // solely the graph canvas viewport in place and upload only its dirty rows.
        if let Some((prev_key, panel)) = &mut self.inspector_overlay
            && prev_key.base == key.base
            && prev_key.canvas_rev != key.canvas_rev
        {
            let info = crate::inspector::InspectorFrameInfo {
                preview_node: self.play.preview_node().map(ToString::to_string),
                stats: self.play.stats_snapshot(),
                anim_time,
                ..Default::default()
            };
            if let Some(dirty) =
                self.inspector
                    .render_graph_canvas_only(panel, &self.session, &info)
            {
                *prev_key = key;
                self.inspector_overlay_rev = self.inspector_overlay_rev.wrapping_add(1).max(1);
                self.inspector_dirty_rows = Some(dirty);
                return;
            }
        }

        let scene_name = self
            .session
            .capsule_trust()
            .map(|t| t.title.clone())
            .or_else(|| self.session.graph().map(|g| g.name.clone()))
            .unwrap_or_else(|| "entelechy".to_owned());
        let preview_node = self.play.preview_node().map(ToString::to_string);
        let stage_branch = st.focused_branch.unwrap_or_else(|| "main".to_owned());
        let info = crate::inspector::InspectorFrameInfo {
            title: scene_name,
            backend: self.hooks.backend_name().to_owned(),
            frame_ms: self.inspector_frame_ms,
            paused: self.play.paused(),
            protocol: proto,
            stats: self.play.stats_snapshot(),
            preview_node,
            pen_active,
            pen_color_idx,
            active_strokes,
            selected_node,
            mentions: self.play.attention().mentions().iter().cloned().collect(),
            stage_branch,
            stage_worlds,
            anim_time,
            host_now,
        };
        let mut panel = self
            .inspector_overlay
            .take()
            .map(|(_, p)| p)
            .unwrap_or_default();
        self.inspector
            .render_into_panel(&mut panel, &self.session, &info, win_w, win_h, scale_px);
        if panel.width == 0 || panel.height == 0 {
            self.inspector_overlay = None;
            self.inspector_dirty_rows = None;
        } else {
            self.inspector_overlay_rev = self.inspector_overlay_rev.wrapping_add(1).max(1);
            self.inspector_dirty_rows = None;
            self.inspector_overlay = Some((key, panel));
        }
    }

    fn active_universe_name(&self) -> Option<String> {
        self.session
            .multiverse_head()
            .and_then(|(b, ..)| b.map(str::to_owned))
            .or_else(|| self.session.stage_status().focused_branch)
            .or_else(|| Some("main".to_owned()))
    }

    fn refresh_pen_overlay(&mut self, win_w: u32, win_h: u32, scale_px: u32, place: Placement) {
        if self.play.is_standalone() || win_w == 0 || win_h == 0 {
            self.pen_overlay = None;
            return;
        }
        let active_u = self.active_universe_name();
        let now_s = self.play.now();
        let out_sz = if self.last_size != (0, 0) {
            self.last_size
        } else {
            self.play.output_size()
        };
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
        let has_insp = self.inspector_overlay.is_some();
        let has_hud = self.play.panel().is_some();
        let has_cmd = self.cmd_overlay.is_some();
        // When only a single layer (e.g. Inspector pill/drawer alone) is visible,
        // skip the fullscreen composite buffer and upload only that compact panel!
        let need_composite = need_pen || (has_insp && (has_hud || has_cmd));
        if !need_composite {
            self.pen_overlay = None;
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
            cmd_rev: self.cmd.revision(),
            has_cmd,
            insp_rev: self.inspector_overlay_rev,
            has_insp,
            hud_sig,
            mark_label: mark_label_sig,
        };
        if self.pen_overlay.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        let mut panel = self.pen_overlay.take().map(|(_, p)| p).unwrap_or_default();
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
        if let Some((_, insp_panel)) = &self.inspector_overlay {
            hud::stamp_panel_alpha(&mut panel, insp_panel);
        }
        if let Some((_, cmd_panel)) = &self.cmd_overlay {
            hud::stamp_panel_keyed(&mut panel, cmd_panel);
        }
        self.pen_overlay_rev = self.pen_overlay_rev.wrapping_add(1).max(1);
        self.pen_overlay = Some((key, panel));
    }

    fn overlay<'a>(
        play: &'a Play,
        cmd_panel: Option<&'a hud::Panel>,
        insp_panel: Option<InspectorOverlayRef<'a>>,
        pen_panel: Option<(&'a hud::Panel, u64)>,
    ) -> Option<Overlay<'a>> {
        let reticle = play.active_reticle().map(|m| Reticle {
            x: m.x,
            y: m.y,
            radius: m.radius,
            alpha: m.alpha,
        });
        if let Some((panel, rev)) = pen_panel {
            return Some(Overlay {
                pixels: &panel.pixels,
                width: panel.width,
                height: panel.height,
                centered: false,
                origin: Some((0, 0)),
                keyed: true,
                reticle,
                revision: Some(rev),
                dirty_rows: None,
            });
        }
        if let Some(insp) = insp_panel
            && cmd_panel.is_none()
            && play.panel().is_none()
        {
            return Some(Overlay {
                pixels: &insp.panel.pixels,
                width: insp.panel.width,
                height: insp.panel.height,
                centered: false,
                origin: insp.panel.origin,
                keyed: true,
                reticle,
                revision: Some(insp.rev),
                dirty_rows: insp.dirty_rows,
            });
        }
        let panel = cmd_panel.or_else(|| play.panel());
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

    fn show_blank_overlay(&mut self) -> bool {
        let win_info = self
            .window
            .as_ref()
            .map(|w| (w.inner_size(), w.scale_factor().round().max(1.0) as u32));
        if let Some((size, scale_px)) = win_info {
            let place = self.play.placement();
            self.refresh_pen_overlay(size.width, size.height, scale_px, place);
        }
        if let (Some(window), Some(presenter), Some(display)) =
            (&self.window, &mut self.presenter, &self.display)
        {
            let size = window.inner_size();
            let overlay = Self::overlay(
                &self.play,
                self.cmd_overlay.as_ref().map(|(_, p)| p),
                self.inspector_overlay
                    .as_ref()
                    .map(|(_, panel)| InspectorOverlayRef {
                        panel,
                        rev: self.inspector_overlay_rev,
                        dirty_rows: self.inspector_dirty_rows,
                    }),
                self.pen_overlay
                    .as_ref()
                    .map(|(_, p)| (p, self.pen_overlay_rev)),
            );
            window.pre_present_notify();
            return display
                .present_blank(presenter, size.width, size.height, overlay)
                .unwrap_or(false);
        }
        self.blit().is_some()
    }

    fn show_failed(&mut self) -> Option<Placement> {
        let win_info = self
            .window
            .as_ref()
            .map(|w| (w.inner_size(), w.scale_factor().round().max(1.0) as u32));
        if let Some((size, scale_px)) = win_info {
            let place = self.play.placement();
            self.refresh_pen_overlay(size.width, size.height, scale_px, place);
        }
        let vp_opt = self.window.as_ref().map(|w| {
            let size = w.inner_size();
            let scale_px = w.scale_factor().round().max(1.0) as u32;
            self.scene_viewport(size.width, size.height, scale_px)
        });
        if let (Some(window), Some(presenter), Some(display)) =
            (&self.window, &mut self.presenter, &self.display)
        {
            let size = window.inner_size();
            if size.width == 0 || size.height == 0 {
                return None;
            }
            let vp = vp_opt.unwrap_or_default();
            let overlay = Self::overlay(
                &self.play,
                self.cmd_overlay.as_ref().map(|(_, p)| p),
                self.inspector_overlay
                    .as_ref()
                    .map(|(_, panel)| InspectorOverlayRef {
                        panel,
                        rev: self.inspector_overlay_rev,
                        dirty_rows: self.inspector_dirty_rows,
                    }),
                self.pen_overlay
                    .as_ref()
                    .map(|(_, p)| (p, self.pen_overlay_rev)),
            );
            if vp.width > 0
                && vp.height > 0
                && let Some(output) = self.last_output
                && let Some((device, width, height, encoding)) = self.session.on_device(output)
            {
                window.pre_present_notify();
                if let Ok(placement) = display.present_in(
                    presenter,
                    device,
                    width,
                    height,
                    encoding,
                    vp,
                    size.width,
                    size.height,
                    overlay,
                ) {
                    return placement;
                }
            }
            window.pre_present_notify();
            let _ = display.present_blank(presenter, size.width, size.height, overlay);
            return None;
        }
        self.blit()
    }

    fn show(
        &mut self,
        output: entelechy_kernel::Handle,
    ) -> (Option<Placement>, &'static str, bool) {
        let dev_dims = self
            .window
            .as_ref()
            .zip(self.session.on_device(output))
            .map(|(w, (_, width, height, _))| {
                let size = w.inner_size();
                let scale_px = w.scale_factor().round().max(1.0) as u32;
                let vp = self.scene_viewport(size.width, size.height, scale_px);
                let place = if vp.width > 0 && vp.height > 0 {
                    entelechy_gpu::present::placement_in(width, height, vp)
                } else {
                    Placement::default()
                };
                (size, scale_px, vp, place)
            });
        if let Some((size, scale_px, _, place)) = dev_dims {
            self.refresh_pen_overlay(size.width, size.height, scale_px, place);
        }
        let show_vp = dev_dims.map(|(_, _, vp, _)| vp);
        if self.window.is_some() && self.presenter.is_some() && self.display.is_some() {
            let (size, scale_px) = {
                let window = self.window.as_ref().expect("checked");
                (
                    window.inner_size(),
                    window.scale_factor().round().max(1.0) as u32,
                )
            };
            if size.width == 0 || size.height == 0 {
                return (None, "window minimized", false);
            }
            let vp =
                show_vp.unwrap_or_else(|| self.scene_viewport(size.width, size.height, scale_px));
            if let Some((device, width, height, encoding)) = self.session.on_device(output) {
                let overlay = Self::overlay(
                    &self.play,
                    self.cmd_overlay.as_ref().map(|(_, p)| p),
                    self.inspector_overlay
                        .as_ref()
                        .map(|(_, panel)| InspectorOverlayRef {
                            panel,
                            rev: self.inspector_overlay_rev,
                            dirty_rows: self.inspector_dirty_rows,
                        }),
                    self.pen_overlay
                        .as_ref()
                        .map(|(_, p)| (p, self.pen_overlay_rev)),
                );
                if vp.width == 0 || vp.height == 0 {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    window.pre_present_notify();
                    let _ = display.present_blank(presenter, size.width, size.height, overlay);
                    self.last_size = (width, height);
                    return (Some(Placement::default()), "inspector maximized", false);
                }
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    window.pre_present_notify();
                    display.present_in(
                        presenter,
                        device,
                        width,
                        height,
                        encoding,
                        vp,
                        size.width,
                        size.height,
                        overlay,
                    )
                };
                match result {
                    Ok(Some(placement)) => {
                        self.last_present_error = None;
                        self.last_size = (width, height);
                        return (Some(placement), "presented on the device", false);
                    }
                    Ok(None) => {
                        self.last_size = (width, height);
                        return (None, "window not ready", false);
                    }
                    Err(error) => {
                        if should_download_after_present_error(&error) {
                            eprintln!("present failed: {error}; downloading instead");
                        } else {
                            self.note_present_error("present", &error);
                            return (None, "window not ready", false);
                        }
                    }
                }
            }
            // Output is host-resident (e.g. constant-folded blank canvas, JIT-routed
            // node, `native.load_image`, or F6 scalar preview): present directly through
            // the active GPU swapchain instead of falling into `self.blit()` where
            // `self.surface` is `None` (which would freeze the window!).
            if vp.width == 0 || vp.height == 0 {
                self.refresh_pen_overlay(size.width, size.height, scale_px, Placement::default());
                let window = self.window.as_ref().expect("checked");
                let presenter = self.presenter.as_mut().expect("checked");
                let display = self.display.as_ref().expect("checked");
                let overlay = Self::overlay(
                    &self.play,
                    self.cmd_overlay.as_ref().map(|(_, p)| p),
                    self.inspector_overlay
                        .as_ref()
                        .map(|(_, panel)| InspectorOverlayRef {
                            panel,
                            rev: self.inspector_overlay_rev,
                            dirty_rows: self.inspector_dirty_rows,
                        }),
                    self.pen_overlay
                        .as_ref()
                        .map(|(_, p)| (p, self.pen_overlay_rev)),
                );
                window.pre_present_notify();
                let _ = display.present_blank(presenter, size.width, size.height, overlay);
                return (Some(Placement::default()), "inspector maximized", false);
            }
            if let Ok(image) = self.session.picture(output) {
                let (w, h) = (image.width(), image.height());
                let place = entelechy_gpu::present::placement_in(w, h, vp);
                self.refresh_pen_overlay(size.width, size.height, scale_px, place);
                let result = {
                    let window = self.window.as_ref().expect("checked");
                    let presenter = self.presenter.as_mut().expect("checked");
                    let display = self.display.as_ref().expect("checked");
                    let overlay = Self::overlay(
                        &self.play,
                        self.cmd_overlay.as_ref().map(|(_, p)| p),
                        self.inspector_overlay
                            .as_ref()
                            .map(|(_, panel)| InspectorOverlayRef {
                                panel,
                                rev: self.inspector_overlay_rev,
                                dirty_rows: self.inspector_dirty_rows,
                            }),
                        self.pen_overlay
                            .as_ref()
                            .map(|(_, p)| (p, self.pen_overlay_rev)),
                    );
                    window.pre_present_notify();
                    display.present_pixels_in(
                        presenter,
                        image.pixels(),
                        w,
                        h,
                        vp,
                        size.width,
                        size.height,
                        overlay,
                    )
                };
                match result {
                    Ok(Some(placement)) => {
                        self.last_present_error = None;
                        self.last_size = (w, h);
                        return (Some(placement), "uploaded to device presenter", false);
                    }
                    Ok(None) => {
                        self.last_size = (w, h);
                        return (None, "window not ready", false);
                    }
                    Err(error) => {
                        self.note_present_error("host present", &error);
                        return (None, "window not ready", false);
                    }
                }
            }
            self.refresh_pen_overlay(size.width, size.height, scale_px, Placement::default());
            let window = self.window.as_ref().expect("checked");
            let presenter = self.presenter.as_mut().expect("checked");
            let display = self.display.as_ref().expect("checked");
            let overlay = Self::overlay(
                &self.play,
                self.cmd_overlay.as_ref().map(|(_, p)| p),
                self.inspector_overlay
                    .as_ref()
                    .map(|(_, panel)| InspectorOverlayRef {
                        panel,
                        rev: self.inspector_overlay_rev,
                        dirty_rows: self.inspector_dirty_rows,
                    }),
                self.pen_overlay
                    .as_ref()
                    .map(|(_, p)| (p, self.pen_overlay_rev)),
            );
            window.pre_present_notify();
            let _ = display.present_blank(presenter, size.width, size.height, overlay);
            return (Some(Placement::default()), "blank with overlay", false);
        }
        let downloaded = match self.session.picture(output) {
            Ok(image) => {
                self.last_size = (image.width(), image.height());
                self.last_frame = Some(image);
                true
            }
            Err(_) => false,
        };
        (self.blit(), "downloaded and blitted", downloaded)
    }

    fn sound(&mut self, sound: Option<entelechy_kernel::Handle>) {
        if !self.audio_allowed || self.audio_failed {
            return;
        }
        let Some(handle) = sound else {
            return;
        };
        let (frames, words_per_frame) = {
            let host = self.session.runtime().host();
            (
                host.domain(handle).map(|d| d.count()).unwrap_or(0),
                host.schema(handle).map(|s| s.value_words()).unwrap_or(0),
            )
        };
        if self.audio.is_none() {
            match Audio::open(frames) {
                Ok(audio) => {
                    eprintln!("audio: {}", audio.describe());
                    self.play.sound_opened(audio.describe());
                    self.audio = Some(audio);
                }
                Err(error) => {
                    eprintln!("audio unavailable: {error}");
                    self.audio_failed = true;
                    return;
                }
            }
        }
        let Some(words) = self.play.heard(&mut self.session, handle) else {
            return;
        };
        if let Some(audio) = &mut self.audio {
            audio.push(&words, words_per_frame);
        }
    }

    #[cfg(feature = "software-blit")]
    fn blit(&mut self) -> Option<Placement> {
        if self.presenter.is_some() && self.last_frame.is_none() {
            return None;
        }
        let (win_size, scale_px) = {
            let Some(window) = &self.window else {
                return None;
            };
            (
                window.inner_size(),
                window.scale_factor().round().max(1.0) as u32,
            )
        };
        let vp = self.scene_viewport(win_size.width, win_size.height, scale_px);
        let planned_place = if vp.width > 0 && vp.height > 0 {
            let inner = play::placement(self.last_size.0, self.last_size.1, vp.width, vp.height);
            Placement {
                x: vp.x.saturating_add(inner.x),
                y: vp.y.saturating_add(inner.y),
                width: inner.width,
                height: inner.height,
            }
        } else {
            Placement::default()
        };
        self.refresh_pen_overlay(win_size.width, win_size.height, scale_px, planned_place);
        let (Some(window), Some(surface)) = (&self.window, &mut self.surface) else {
            return None;
        };
        let size = window.inner_size();
        let (Some(width), Some(height)) =
            (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
        else {
            return None;
        };
        if surface.resize(width, height).is_err() {
            return None;
        }
        let Ok(mut buffer) = surface.buffer_mut() else {
            return None;
        };
        buffer.fill(0);
        let pixels = self
            .last_frame
            .as_ref()
            .map_or(&[][..], entelechy_kernel::Image::pixels);
        let placement = if vp.width > 0 && vp.height > 0 {
            play::present_into(
                pixels,
                self.last_size.0,
                self.last_size.1,
                vp,
                size.width,
                size.height,
                &mut buffer,
            )
        } else {
            Placement::default()
        };
        if let Some(mark) = self.play.active_reticle() {
            hud::stamp_reticle(mark, &mut buffer, size.width, size.height);
        }
        if let Some((_, pen_panel)) = &self.pen_overlay {
            hud::stamp_keyed(pen_panel, &mut buffer, size.width, size.height);
        } else if let Some(panel) = self
            .cmd_overlay
            .as_ref()
            .map(|(_, p)| p)
            .or_else(|| self.play.panel())
        {
            hud::stamp(panel, &mut buffer, size.width, size.height);
        } else if let Some((_, insp_panel)) = &self.inspector_overlay {
            hud::stamp_keyed(insp_panel, &mut buffer, size.width, size.height);
        }
        let _ = buffer.present();
        Some(placement)
    }

    #[cfg(not(feature = "software-blit"))]
    fn blit(&mut self) -> Option<Placement> {
        None
    }

    fn sync_inspector_cursor(&mut self) {
        if self.play.is_standalone() || self.play.pen_active() {
            return;
        }
        let want = self.inspector.cursor_hint();
        if want == self.inspector_cursor {
            return;
        }
        self.inspector_cursor = want;
        let Some(window) = &self.window else {
            return;
        };
        let icon = match want {
            crate::inspector::InspectorCursor::Default => CursorIcon::Default,
            crate::inspector::InspectorCursor::Grab => CursorIcon::Grab,
            crate::inspector::InspectorCursor::Grabbing => CursorIcon::Grabbing,
            crate::inspector::InspectorCursor::ResizeEW => CursorIcon::EwResize,
            crate::inspector::InspectorCursor::ResizeNS => CursorIcon::NsResize,
            crate::inspector::InspectorCursor::ResizeNWSE => CursorIcon::NwseResize,
        };
        window.set_cursor(icon);
    }

    fn wear(&mut self, event_loop: &ActiveEventLoop) {
        if !self.play.is_standalone() && self.play.pen_active() {
            if !self.pen_cursor_applied
                && let Some(window) = &self.window
            {
                window.set_cursor(CursorIcon::Crosshair);
                self.pen_cursor_applied = true;
            }
            return;
        }
        if self.pen_cursor_applied {
            self.pen_cursor_applied = false;
            self.inspector_cursor = crate::inspector::InspectorCursor::Default;
            if self.pointer_look.is_none()
                && let Some(window) = &self.window
            {
                window.set_cursor(CursorIcon::Default);
            }
        }
        self.sync_inspector_cursor();
        if self.inspector_cursor != crate::inspector::InspectorCursor::Default {
            return;
        }
        let (Some(window), Some(look)) = (&self.window, self.pointer_look.take()) else {
            return;
        };
        match look {
            play::PointerLook::System => window.set_cursor(CursorIcon::Default),
            play::PointerLook::Picture {
                width,
                height,
                rgba,
                hotspot,
            } => {
                let side = |n: u32| n as u16;
                match CustomCursor::from_rgba(
                    rgba,
                    side(width),
                    side(height),
                    side(hotspot.0),
                    side(hotspot.1),
                ) {
                    Ok(source) => window.set_cursor(event_loop.create_custom_cursor(source)),
                    Err(error) => eprintln!("pointer refused by the system: {error}"),
                }
            }
        }
    }

    fn hold(&mut self) {
        let Some(window) = &self.window else { return };
        let locked = window
            .set_cursor_grab(CursorGrabMode::Locked)
            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
        if locked.is_ok() {
            window.set_cursor_visible(false);
            if self.pointer_mode == PointerMode::Lock {
                window.set_ime_allowed(false);
                self.composing = false;
            }
            self.held = Some(self.cursor);
        }
    }

    fn let_go(&mut self) {
        let (Some(at), Some(window)) = (self.held.take(), &self.window) else {
            return;
        };
        let _ = window.set_cursor_grab(CursorGrabMode::None);
        let _ = window.set_cursor_position(winit::dpi::PhysicalPosition::new(at.0, at.1));
        window.set_cursor_visible(true);
        if self.pointer_mode == PointerMode::Lock {
            window.set_ime_allowed(true);
        }
        self.cursor = at;
    }

    /// Runs the native `winit` event loop until the window closes.
    pub fn run(mut self) -> ExitCode {
        let event_loop = match EventLoop::new() {
            Ok(event_loop) => event_loop,
            Err(error) => {
                eprintln!("error: cannot start the event loop: {error}");
                return ExitCode::FAILURE;
            }
        };
        event_loop.set_control_flow(ControlFlow::Poll);
        match event_loop.run_app(&mut self) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::FAILURE
            }
        }
    }

    fn request_ui_redraw(&mut self) {
        self.next_resting_redraw = None;
        self.play.wake();
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    /// Schedules periodic redraws while the scene is resting without calling
    /// `window.request_redraw()` on every `about_to_wait` pass (which would
    /// bypass `ControlFlow::WaitUntil` and spin at 1,000+ FPS on Windows).
    fn pace_resting_redraw(&mut self, event_loop: &ActiveEventLoop, period: Duration) {
        let now = Instant::now();
        let target = now + period;
        let due = self.next_resting_redraw.is_none_or(|at| now >= at);
        if due {
            self.next_resting_redraw = Some(target);
            event_loop.set_control_flow(ControlFlow::WaitUntil(target));
            if let Some(window) = &self.window {
                window.request_redraw();
            }
        } else if let Some(at) = self.next_resting_redraw {
            let next = at.min(target);
            self.next_resting_redraw = Some(next);
            event_loop.set_control_flow(ControlFlow::WaitUntil(next));
        }
    }

    fn cancel_active_agent_work(&mut self, scope: Option<&str>, from_console: bool) {
        use crate::inspector::ConsoleLineKind;
        let active_u = self.active_universe_name();
        let cancelled = match scope {
            Some(s) if s.eq_ignore_ascii_case("all") => self.play.cancel_active_mentions(None),
            Some(u) => self.play.cancel_active_mentions_in_universe(None, Some(u)),
            None => {
                let local = self
                    .play
                    .cancel_active_mentions_in_universe(None, active_u.as_deref());
                if local.is_empty() {
                    self.play.cancel_active_mentions(None)
                } else {
                    local
                }
            }
        };
        self.inspector
            .sync_mentions(self.play.attention().mentions());
        let msg = if cancelled.is_empty() {
            "no active @agent task to stop".to_owned()
        } else {
            let list = cancelled
                .iter()
                .map(|id| format!("#{id}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("stopped {list}")
        };
        if from_console {
            self.inspector
                .push_console_line(ConsoleLineKind::Info, &msg);
        }
        self.cmd.show_toast(msg, false);
        self.request_ui_redraw();
    }

    fn execute_command_outcome(
        &mut self,
        outcome: crate::cmd::CommandOutcome,
        from_console: bool,
        event_loop: &ActiveEventLoop,
    ) {
        use crate::inspector::ConsoleLineKind;
        match outcome {
            crate::cmd::CommandOutcome::Handled => {
                self.stop_sound_worker();
                self.stage_badge_tick = None;
                self.update_title();
                self.request_ui_redraw();
            }
            crate::cmd::CommandOutcome::OpenPath(path) => {
                let view = self.view();
                if self
                    .hooks
                    .open_path(path, &mut self.session, &mut self.play, view)
                {
                    self.after_scene_switch();
                } else {
                    self.say();
                }
            }
            crate::cmd::CommandOutcome::ForkCapsule(name) => {
                let view = self.view();
                if self
                    .hooks
                    .fork_capsule(name, &mut self.session, &mut self.play, view)
                {
                    self.after_scene_switch();
                } else {
                    self.say();
                }
            }
            crate::cmd::CommandOutcome::PackCapsule { out, key, title } => {
                match self
                    .hooks
                    .pack_capsule(out, key, title, &mut self.session, &mut self.play)
                {
                    Ok(msg) => {
                        if from_console {
                            self.inspector.push_console_line(ConsoleLineKind::Ok, &msg);
                        }
                        self.cmd.show_toast(msg, false);
                        self.say();
                        self.request_ui_redraw();
                    }
                    Err(err) => {
                        if from_console {
                            self.inspector.push_console_line(ConsoleLineKind::Err, &err);
                        }
                        self.cmd.show_toast(err, true);
                        self.say();
                        self.request_ui_redraw();
                    }
                }
            }
            crate::cmd::CommandOutcome::StartServe(addr) => {
                match self
                    .hooks
                    .start_serve(addr, &mut self.session, &mut self.play)
                {
                    Ok(msg) => {
                        if from_console {
                            self.inspector.push_console_line(ConsoleLineKind::Ok, &msg);
                        }
                        self.cmd.show_toast(msg, false);
                        self.update_title();
                        self.request_ui_redraw();
                    }
                    Err(err) => {
                        if from_console {
                            self.inspector.push_console_line(ConsoleLineKind::Err, &err);
                        }
                        self.cmd.show_toast(err, true);
                        self.request_ui_redraw();
                    }
                }
            }
            crate::cmd::CommandOutcome::AgentMention(mention) => {
                let active_u = self.active_universe_name();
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
                self.play
                    .set_selected_node(self.inspector.selected_graph_node().map(str::to_owned));
                let superseded = self
                    .play
                    .cancel_active_mentions_in_universe(Some(&mention.target), active_u.as_deref());
                let rec = self.play.push_human_mention(
                    &mention.target,
                    &mention.text,
                    stroke_ids,
                    active_u,
                );
                self.inspector
                    .sync_mentions(self.play.attention().mentions());
                if let Some(&prev_id) = superseded.last() {
                    self.cmd.show_toast(
                        format!("interrupted #{prev_id} -> @{} #{}", mention.target, rec.id),
                        false,
                    );
                }
                if !from_console {
                    self.inspector
                        .open_tab(crate::inspector::InspectorTab::Session);
                }
                let proto = self.hooks.protocol_status();
                let online = self.play.online_agents();
                if online.is_empty() && !proto.agent_running {
                    let hint = if proto.serving {
                        format!(
                            "queued #{} · click [copy mcp] or attach any AI partner to reply",
                            rec.id
                        )
                    } else {
                        format!(
                            "queued #{} · click [serve :7788] or start with --agent <cmd>",
                            rec.id
                        )
                    };
                    self.inspector
                        .push_console_line(ConsoleLineKind::Info, hint);
                }
                self.request_ui_redraw();
            }
            crate::cmd::CommandOutcome::AgentControl(action) => {
                match self
                    .hooks
                    .agent_control(&action, &mut self.session, &mut self.play)
                {
                    Ok(msg) => {
                        if from_console {
                            self.inspector.push_console_line(ConsoleLineKind::Ok, &msg);
                        }
                        self.cmd.show_toast(msg, false);
                        self.request_ui_redraw();
                    }
                    Err(err) => {
                        if from_console {
                            self.inspector.push_console_line(ConsoleLineKind::Err, &err);
                        }
                        self.cmd.show_toast(err, true);
                        self.request_ui_redraw();
                    }
                }
            }
            crate::cmd::CommandOutcome::CancelAgent(scope) => {
                self.cancel_active_agent_work(scope.as_deref(), from_console);
            }
            crate::cmd::CommandOutcome::Inspector(arg) => {
                if let Some(raw) = arg {
                    if let Some(rel) = raw.strip_prefix("cap:") {
                        self.inspector.open_capsule_item(rel);
                    } else if raw.eq_ignore_ascii_case("fit") {
                        self.inspector
                            .open_tab(crate::inspector::InspectorTab::Graph);
                        self.inspector.fit_graph();
                    } else if raw.eq_ignore_ascii_case("kernel") || raw.eq_ignore_ascii_case("law")
                    {
                        self.inspector
                            .open_tab(crate::inspector::InspectorTab::Graph);
                        self.inspector
                            .set_graph_pane_mode(crate::inspector::GraphPaneMode::Kernel);
                    } else if raw.eq_ignore_ascii_case("toggle-params") {
                        self.inspector
                            .open_tab(crate::inspector::InspectorTab::Graph);
                        self.inspector.toggle_graph_params();
                    } else if raw.eq_ignore_ascii_case("max")
                        || raw.eq_ignore_ascii_case("maximize")
                        || raw.eq_ignore_ascii_case("full")
                    {
                        self.inspector.toggle_maximize();
                    } else if raw.eq_ignore_ascii_case("theme") || raw.eq_ignore_ascii_case("skin")
                    {
                        let next = self.inspector.cycle_theme();
                        self.cmd
                            .show_toast(format!("theme: {}", next.label()), false);
                    } else if let Some(theme) = crate::theme::InspectorTheme::parse(&raw) {
                        self.inspector.set_theme(theme);
                        self.cmd
                            .show_toast(format!("theme: {}", theme.label()), false);
                    } else if let Some(mode) = crate::graph_canvas::GraphLayoutMode::parse(&raw) {
                        self.inspector.set_graph_mode(mode);
                    } else if let Some(dock) = crate::inspector::InspectorDock::parse(&raw) {
                        self.inspector.set_dock(dock);
                    } else if let Some(parsed) = crate::inspector::InspectorTab::parse(&raw) {
                        self.inspector.open_tab(parsed);
                    } else {
                        self.inspector.toggle();
                    }
                } else {
                    self.inspector.toggle();
                }
                self.request_ui_redraw();
            }
            crate::cmd::CommandOutcome::ProtocolJson(line) => {
                let view = self.view();
                let displayed = self.last_output;
                let started = Instant::now();
                match self.hooks.run_protocol_json(
                    &line,
                    &mut self.session,
                    &mut self.play,
                    view,
                    displayed,
                ) {
                    Ok((op, ok, summary)) => {
                        let ms = started.elapsed().as_secs_f32() * 1000.0;
                        self.inspector
                            .push_protocol_event(&op, "cmd", "", ok, &summary, ms);
                        if from_console {
                            self.inspector.push_console_line(
                                if ok {
                                    ConsoleLineKind::Ok
                                } else {
                                    ConsoleLineKind::Err
                                },
                                &summary,
                            );
                        } else {
                            self.cmd.show_toast(summary, !ok);
                        }
                        self.stop_sound_worker();
                        self.update_title();
                        self.request_ui_redraw();
                    }
                    Err(err) => {
                        if from_console {
                            self.inspector.push_console_line(ConsoleLineKind::Err, &err);
                        } else {
                            self.cmd.show_toast(err, true);
                        }
                        self.request_ui_redraw();
                    }
                }
            }
            crate::cmd::CommandOutcome::Quit => {
                let _ = self.confirm();
                event_loop.exit();
            }
        }
    }

    fn handle_inspector_action(
        &mut self,
        action: crate::inspector::InspectorAction,
        event_loop: &ActiveEventLoop,
    ) -> bool {
        use crate::inspector::{ConsoleLineKind, InspectorAction};
        use entelechy_session::Clipboard;
        match action {
            InspectorAction::PassThrough => false,
            InspectorAction::Consumed => {
                self.request_ui_redraw();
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
                self.say();
                self.request_ui_redraw();
                true
            }
            InspectorAction::ForkCapsule => {
                self.execute_command_outcome(
                    crate::cmd::CommandOutcome::ForkCapsule(None),
                    false,
                    event_loop,
                );
                true
            }
            InspectorAction::StartServe(addr) => {
                self.execute_command_outcome(
                    crate::cmd::CommandOutcome::StartServe(addr),
                    false,
                    event_loop,
                );
                true
            }
            InspectorAction::CopyAttachCommand(cmd) => {
                let mut clip = SystemClipboard;
                match clip.put(&cmd) {
                    Ok(()) => {
                        self.cmd.show_toast(format!("copied: {cmd}"), false);
                    }
                    Err(err) => {
                        self.cmd.show_toast(err, true);
                    }
                }
                self.request_ui_redraw();
                true
            }
            InspectorAction::CopyText(text) => {
                let mut clip = SystemClipboard;
                match clip.put(&text) {
                    Ok(()) => {
                        self.cmd.show_toast("copied to clipboard", false);
                    }
                    Err(err) => {
                        self.cmd.show_toast(err, true);
                    }
                }
                self.request_ui_redraw();
                true
            }
            InspectorAction::ParamChanged { .. } => {
                self.request_ui_redraw();
                true
            }
            InspectorAction::ParamsReset(count) => {
                self.cmd
                    .show_toast(format!("reset {count} param(s)"), false);
                self.request_ui_redraw();
                true
            }
            InspectorAction::CancelAgent => {
                self.cancel_active_agent_work(None, false);
                true
            }
            InspectorAction::SubmitCommand(line) => {
                let global_cmd = crate::inspector::is_global_console_command(&line);
                let cmd_universe = if global_cmd {
                    None
                } else {
                    self.active_universe_name()
                };
                let exec = self
                    .cmd
                    .execute_for_console(&line, &mut self.session, &mut self.play);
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
                self.execute_command_outcome(exec.outcome, true, event_loop);
                true
            }
        }
    }
}

impl<H: WindowHooks> ApplicationHandler for WindowRunner<H> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let (logical_width, logical_height) = match self.requested {
            Some(size) => size,
            None if self.last_size == (0, 0) => DEFAULT_WINDOW,
            None => (self.last_size.0 * self.scale, self.last_size.1 * self.scale),
        };
        let attributes = Window::default_attributes()
            .with_title(self.hooks.initial_title())
            .with_inner_size(LogicalSize::new(logical_width, logical_height));
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                eprintln!("cannot create a window: {error}");
                event_loop.exit();
                return;
            }
        };
        let size = window.inner_size();
        if let Some(display) = &self.display {
            match display.presenter(window.clone(), size.width, size.height) {
                Ok(presenter) => {
                    self.presenter = Some(presenter);
                    eprintln!("presenting on the device");
                }
                Err(error) => eprintln!("device presentation unavailable ({error}); blitting"),
            }
        }
        if self.presenter.is_none() {
            #[cfg(feature = "software-blit")]
            {
                let context = softbuffer::Context::new(window.clone());
                let surface =
                    context.and_then(|context| softbuffer::Surface::new(&context, window.clone()));
                match surface {
                    Ok(surface) => self.surface = Some(surface),
                    Err(error) => {
                        eprintln!("cannot present to the window: {error}");
                        event_loop.exit();
                        return;
                    }
                }
            }
            #[cfg(not(feature = "software-blit"))]
            {
                eprintln!(
                    "cannot present to the window: GPU presenter unavailable and software blitting is not included in this runtime"
                );
                event_loop.exit();
                return;
            }
        }
        window.set_ime_allowed(true);
        self.window = Some(window);
        self.update_title();
        let _ = self.frame();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                let _ = self.confirm();
                event_loop.exit();
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = (position.x, position.y);
                if let Some((place, out_size)) = self.pen_drag {
                    let [ox, oy] = play::to_output(
                        &place,
                        position.x as f32,
                        position.y as f32,
                        out_size.0,
                        out_size.1,
                    );
                    let inside = place.width > 0
                        && place.height > 0
                        && position.x as f32 >= place.x as f32
                        && position.y as f32 >= place.y as f32
                        && (position.x as f32) < (place.x + place.width) as f32
                        && (position.y as f32) < (place.y + place.height) as f32;
                    let pt = play::attention::AttentionPoint::from_output(ox, oy, out_size, inside);
                    self.play.pen_move_at(pt);
                    return;
                }
                if !self.play.is_standalone()
                    && self.held.is_none()
                    && !self.cmd.is_open()
                    && self.pen_drag.is_none()
                {
                    let rev_before = self.inspector.revision();
                    let action = self.inspector.on_cursor_moved(
                        position.x,
                        position.y,
                        self.modifiers.shift_key(),
                        &mut self.session,
                    );
                    self.sync_inspector_cursor();
                    if action == crate::inspector::InspectorAction::Consumed
                        && self.inspector.revision() == rev_before
                    {
                        return;
                    }
                    if self.handle_inspector_action(action, event_loop) {
                        return;
                    }
                }
                if self.held.is_none()
                    && self.pointer_mode != PointerMode::Lock
                    && !self.play.pen_active()
                    && !self.cmd.is_open()
                {
                    self.play.pointer(position.x as f32, position.y as f32);
                }
            }
            WindowEvent::Focused(focused) => {
                self.play.focused(focused);
                if !focused {
                    if self.pen_drag.take().is_some() {
                        let _ = self.play.pen_end();
                    }
                    self.inspector.cancel_drags();
                    self.frozen_resize_dims = None;
                    self.swallowed_button = None;
                    self.let_go();
                    self.play.release_all();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let held = state == ElementState::Pressed;
                if held && self.cmd.is_open() {
                    self.cmd.close();
                    self.play.wake();
                    return;
                }
                if !held && button == MouseButton::Left && self.pen_drag.take().is_some() {
                    let _ = self.play.pen_end();
                    return;
                }
                if !self.play.is_standalone() && self.held.is_none() && self.pen_drag.is_none() {
                    let proto = self.hooks.protocol_status();
                    let was_resizing = self.inspector.is_resizing_dock();
                    let pre_resize_dims = if !was_resizing && held {
                        self.window.as_ref().map(|w| {
                            let s = w.inner_size();
                            let spx = w.scale_factor().round().max(1.0) as u32;
                            let vp = self.scene_viewport(s.width, s.height, spx);
                            if vp.width > 0 && vp.height > 0 {
                                [vp.width as f32, vp.height as f32]
                            } else {
                                [s.width as f32, s.height as f32]
                            }
                        })
                    } else {
                        None
                    };
                    let insp_btn = match button {
                        MouseButton::Left => crate::inspector::InspectorMouseButton::Left,
                        MouseButton::Middle => crate::inspector::InspectorMouseButton::Middle,
                        _ => crate::inspector::InspectorMouseButton::Right,
                    };
                    let action = self.inspector.on_mouse_button(
                        self.cursor.0,
                        self.cursor.1,
                        held,
                        insp_btn,
                        &mut self.session,
                        &proto,
                    );
                    if self.inspector.is_resizing_dock() {
                        if !was_resizing {
                            self.frozen_resize_dims = pre_resize_dims;
                        }
                    } else if self.frozen_resize_dims.is_some() {
                        self.frozen_resize_dims = None;
                    }
                    self.sync_inspector_cursor();
                    if self.handle_inspector_action(action, event_loop) {
                        return;
                    }
                }
                if !self.play.is_standalone() && self.play.pen_active() {
                    match (button, held) {
                        (MouseButton::Left, true) => {
                            let cx = self.cursor.0 as f32;
                            let cy = self.cursor.1 as f32;
                            let target =
                                if self.session.stage_is_active() && !self.stage_cells.is_empty() {
                                    let ux = self.cursor.0.max(0.0) as u32;
                                    let uy = self.cursor.1.max(0.0) as u32;
                                    self.stage_cells
                                        .iter()
                                        .position(|(cell, _, _, _)| {
                                            ux >= cell.x
                                                && uy >= cell.y
                                                && ux < cell.x.saturating_add(cell.width)
                                                && uy < cell.y.saturating_add(cell.height)
                                        })
                                        .map(|hit_idx| {
                                            if hit_idx != self.session.stage_focused_index() {
                                                let _ = self.session.stage_focus_index(hit_idx);
                                                self.stop_sound_worker();
                                                self.update_title();
                                            }
                                            let (_, img_place, ref branch, out_size) =
                                                self.stage_cells[hit_idx];
                                            let sz = if out_size != (0, 0) {
                                                out_size
                                            } else {
                                                self.last_size
                                            };
                                            (img_place, sz, Some(branch.clone()))
                                        })
                                } else {
                                    let sz = if self.last_size != (0, 0) {
                                        self.last_size
                                    } else {
                                        self.play.output_size()
                                    };
                                    Some((self.play.placement(), sz, self.active_universe_name()))
                                };
                            if let Some((place, out_size, universe)) = target
                                && place.width > 0
                                && place.height > 0
                            {
                                let [ox, oy] =
                                    play::to_output(&place, cx, cy, out_size.0, out_size.1);
                                let pt = play::attention::AttentionPoint::from_output(
                                    ox, oy, out_size, true,
                                );
                                self.pen_drag = Some((place, out_size));
                                self.play.pen_begin_at(pt, universe);
                            }
                        }
                        (MouseButton::Right, true) => {
                            let u = self.active_universe_name();
                            if self.play.pen_undo(u.as_deref()) {
                                self.cmd.show_toast("pen: undone latest stroke", false);
                            }
                        }
                        _ => {}
                    }
                    return;
                }
                if held
                    && button == MouseButton::Left
                    && self.session.stage_is_active()
                    && !self.stage_cells.is_empty()
                {
                    let cx = self.cursor.0.max(0.0) as u32;
                    let cy = self.cursor.1.max(0.0) as u32;
                    if let Some(hit_idx) = self.stage_cells.iter().position(|(cell, _, _, _)| {
                        cx >= cell.x
                            && cy >= cell.y
                            && cx < cell.x.saturating_add(cell.width)
                            && cy < cell.y.saturating_add(cell.height)
                    }) {
                        let now = Instant::now();
                        if let Some((prev_idx, prev_at)) = self.last_stage_click
                            && prev_idx == hit_idx
                            && now.duration_since(prev_at) <= Duration::from_millis(320)
                        {
                            self.last_stage_click = None;
                            let _ = self.session.stage_focus_index(hit_idx);
                            self.session.stage_toggle_enabled();
                            self.stop_sound_worker();
                            self.update_title();
                            self.play.wake();
                            return;
                        }
                        self.last_stage_click = Some((hit_idx, now));
                        if hit_idx != self.session.stage_focused_index() {
                            let _ = self.session.stage_focus_index(hit_idx);
                            self.stop_sound_worker();
                            self.update_title();
                            self.play.wake();
                            return;
                        }
                    }
                }
                if held && self.pointer_mode != PointerMode::Free && self.held.is_none() {
                    self.hold();
                    if self.pointer_mode == PointerMode::Lock && !self.play.replaying() {
                        self.swallowed_button = Some(button);
                        return;
                    }
                }
                if !held && self.swallowed_button == Some(button) {
                    self.swallowed_button = None;
                    return;
                }
                match button {
                    MouseButton::Left => self.play.button(0, held),
                    MouseButton::Right => self.play.button(1, held),
                    MouseButton::Middle => self.play.button(2, held),
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !self.cmd.is_open() {
                    let (x, y) = match delta {
                        MouseScrollDelta::LineDelta(x, y) => (x, y),
                        MouseScrollDelta::PixelDelta(p) => (p.x as f32 / 40.0, p.y as f32 / 40.0),
                    };
                    if !self.play.is_standalone() && self.held.is_none() {
                        let action = self.inspector.on_wheel(
                            self.cursor.0,
                            self.cursor.1,
                            y,
                            self.modifiers.shift_key(),
                            &mut self.session,
                        );
                        if self.handle_inspector_action(action, event_loop) {
                            return;
                        }
                    }
                    if !self.play.pen_active() {
                        self.play.wheel(x, y);
                    }
                }
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
                let m = self.modifiers;
                self.play
                    .modifiers(m.shift_key(), m.control_key(), m.alt_key(), m.super_key());
            }
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.play.wake();
            }
            WindowEvent::DroppedFile(path) => {
                let view = self.view();
                if self
                    .hooks
                    .drop_path(path, &mut self.session, &mut self.play, view)
                {
                    self.after_scene_switch();
                } else {
                    self.say();
                }
            }
            WindowEvent::Ime(Ime::Preedit(text, _)) => self.composing = !text.is_empty(),
            WindowEvent::Ime(Ime::Commit(text)) => {
                self.composing = false;
                if self.cmd.is_open() {
                    self.cmd.insert_text(&text);
                    self.play.wake();
                } else if self.inspector.insert_ime_text(&text) {
                    self.request_ui_redraw();
                } else if !self.play.pen_active() {
                    self.play.typed(&text);
                }
            }
            WindowEvent::Ime(Ime::Disabled) => self.composing = false,
            WindowEvent::KeyboardInput { event, .. } => {
                let logical_key = event.key_without_modifiers();
                let KeyEvent {
                    state,
                    repeat,
                    text,
                    ..
                } = event;
                let down = state == ElementState::Pressed;
                let shortcut = self.modifiers.control_key() || self.modifiers.super_key();
                let opener = if cfg!(target_os = "macos") {
                    self.modifiers.super_key()
                } else {
                    self.modifiers.control_key()
                };
                let key_name = match &logical_key {
                    Key::Named(named) => Some(format!("{named:?}")),
                    Key::Character(text) => Some(text.to_string()),
                    _ => None,
                };

                // Toggle collapsible Studio Inspector drawer (`F12` or `Cmd/Ctrl+\`).
                let is_inspector_toggle = !self.play.is_standalone()
                    && down
                    && !repeat
                    && key_name
                        .as_deref()
                        .is_some_and(|n| n == "F12" || (shortcut && n == "\\"));
                if is_inspector_toggle {
                    if !self.inspector.is_open() {
                        self.swallowed_button = None;
                        self.let_go();
                        self.play.release_all();
                    }
                    self.inspector.toggle();
                    self.request_ui_redraw();
                    return;
                }

                // Unified `F10`: open/toggle the upgraded `DEBUG` tab inside the Inspector
                // (replacing the legacy top-left F10 text HUD).
                let is_debug_toggle = !self.play.is_standalone()
                    && down
                    && !repeat
                    && key_name.as_deref() == Some("F10");
                if is_debug_toggle {
                    if !self.inspector.is_open() {
                        self.swallowed_button = None;
                        self.let_go();
                        self.play.release_all();
                    }
                    self.inspector
                        .toggle_tab(crate::inspector::InspectorTab::Debug);
                    self.request_ui_redraw();
                    return;
                }

                // Unified `F1` / `Cmd/Ctrl+K` / `Cmd/Ctrl+P`: open/toggle the persistent `CMD`
                // tab inside the Inspector with keyboard focused (replacing the separate F1 modal).
                let is_cmd_toggle = !self.play.is_standalone()
                    && down
                    && !repeat
                    && key_name.as_deref().is_some_and(|n| {
                        n == "F1"
                            || (shortcut
                                && (n.eq_ignore_ascii_case("k") || n.eq_ignore_ascii_case("p")))
                    });
                if is_cmd_toggle {
                    if self.cmd.is_open() {
                        self.cmd.close();
                    }
                    if !self.inspector.is_open() {
                        self.swallowed_button = None;
                        self.let_go();
                        self.play.release_all();
                    }
                    self.inspector
                        .toggle_tab(crate::inspector::InspectorTab::Session);
                    self.request_ui_redraw();
                    return;
                }

                // While Command Palette is open, isolate all keyboard input exclusively to it.
                if self.cmd.is_open() {
                    if !down {
                        return;
                    }
                    let name = key_name.as_deref().unwrap_or("");
                    match name {
                        "Escape" => {
                            self.cmd.close();
                            self.play.wake();
                        }
                        "Enter" => {
                            let outcome = self.cmd.submit(&mut self.session, &mut self.play);
                            self.execute_command_outcome(outcome, false, event_loop);
                        }
                        "Tab" => {
                            self.cmd.complete(&self.session);
                            self.play.wake();
                        }
                        "Backspace" => {
                            self.cmd.backspace();
                            self.play.wake();
                        }
                        "Delete" => {
                            self.cmd.delete();
                            self.play.wake();
                        }
                        "ArrowLeft" => {
                            self.cmd.move_left();
                            self.play.wake();
                        }
                        "ArrowRight" => {
                            self.cmd.move_right();
                            self.play.wake();
                        }
                        "Home" => {
                            self.cmd.move_home();
                            self.play.wake();
                        }
                        "End" => {
                            self.cmd.move_end();
                            self.play.wake();
                        }
                        "ArrowUp" => {
                            self.cmd.move_up(&self.session);
                            self.play.wake();
                        }
                        "ArrowDown" => {
                            self.cmd.move_down(&self.session);
                            self.play.wake();
                        }
                        _ if shortcut && name.eq_ignore_ascii_case("u") => {
                            self.cmd.clear_input();
                            self.play.wake();
                        }
                        _ if !shortcut && !self.composing => {
                            if let Some(typed) = &text {
                                self.cmd.insert_text(typed);
                                self.play.wake();
                            }
                        }
                        _ => {}
                    }
                    return;
                }

                // While the Inspector owns keyboard focus (CMD console or inline param editor),
                // route keystrokes exclusively to it so nothing leaks into the running scene.
                if self.inspector.wants_keyboard() {
                    if !down {
                        return;
                    }
                    let name = key_name.as_deref().unwrap_or("");
                    let paste = if shortcut && name.eq_ignore_ascii_case("v") {
                        use entelechy_session::Clipboard;
                        let mut clip = SystemClipboard;
                        clip.text()
                    } else {
                        None
                    };
                    let typed = if self.composing {
                        None
                    } else {
                        text.as_deref()
                    };
                    let action = self.inspector.on_key(
                        name,
                        typed,
                        shortcut,
                        &mut self.session,
                        &self.cmd,
                        paste,
                    );
                    let _ = self.handle_inspector_action(action, event_loop);
                    return;
                }

                // Native Atom Pen (`F4` toggle, `Shift+F4` quick clear).
                if !self.play.is_standalone()
                    && down
                    && !repeat
                    && key_name.as_deref() == Some("F4")
                {
                    if self.modifiers.shift_key() {
                        let u = self.active_universe_name();
                        let mut cleared = self.play.pen_clear(u.as_deref());
                        if cleared == 0 {
                            cleared = self.play.pen_clear(None);
                        }
                        self.pen_drag = None;
                        let msg = if cleared == 0 {
                            "pen: no strokes to clear".to_owned()
                        } else {
                            format!("pen: cleared {cleared} stroke(s)")
                        };
                        self.cmd.show_toast(msg, false);
                    } else {
                        let on = self.play.toggle_pen();
                        self.pen_drag = None;
                        if on {
                            self.swallowed_button = None;
                            self.let_go();
                            self.play.release_all();
                            self.cmd.show_toast(
                                format!(
                                    "pen on · {} · drag circle · @ ask ai · c color · z undo · x clear · f4/esc exit",
                                    self.play.pen_color().as_str()
                                ),
                                false,
                            );
                        } else {
                            let count = self.play.attention().strokes().len();
                            let msg = if count > 0 {
                                format!("pen off · {count} stroke(s) kept · shift+f4 clear")
                            } else {
                                "pen off".to_owned()
                            };
                            self.cmd.show_toast(msg, false);
                        }
                    }
                    self.play.wake();
                    return;
                }

                // While Atom Pen mode is armed, handle pen hotkeys without leaking
                // keystrokes into the running scene (while keeping F2/F3/F7-F10/Cmd live).
                if !self.play.is_standalone() && self.play.pen_active() {
                    let name = key_name.as_deref().unwrap_or("");
                    let allow_through = matches!(
                        name,
                        "F2" | "F3"
                            | "F5"
                            | "F6"
                            | "F7"
                            | "F8"
                            | "F9"
                            | "F10"
                            | "PageUp"
                            | "PageDown"
                    ) || (shortcut && !name.eq_ignore_ascii_case("z"));
                    if !allow_through {
                        if down && !repeat {
                            match name {
                                "Escape" => {
                                    self.pen_drag = None;
                                    self.play.set_pen_active(false);
                                    let count = self.play.attention().strokes().len();
                                    let msg = if count > 0 {
                                        format!("pen off · {count} stroke(s) kept · shift+f4 clear")
                                    } else {
                                        "pen off".to_owned()
                                    };
                                    self.cmd.show_toast(msg, false);
                                    self.play.wake();
                                }
                                "Backspace" | "Delete" => {
                                    let u = self.active_universe_name();
                                    let n = self.play.pen_clear(u.as_deref());
                                    self.pen_drag = None;
                                    self.cmd
                                        .show_toast(format!("pen: cleared {n} stroke(s)"), false);
                                    self.play.wake();
                                }
                                _ if text.as_deref() == Some("@") => {
                                    if self.pen_drag.take().is_some() {
                                        let _ = self.play.pen_end();
                                    }
                                    self.play.set_pen_active(false);
                                    self.inspector.focus_session_mention("@agent ");
                                    self.request_ui_redraw();
                                }
                                _ if name.eq_ignore_ascii_case("z") => {
                                    let u = self.active_universe_name();
                                    if self.play.pen_undo(u.as_deref()) {
                                        self.cmd.show_toast("pen: undone latest stroke", false);
                                        self.play.wake();
                                    }
                                }
                                _ if name.eq_ignore_ascii_case("x") => {
                                    let u = self.active_universe_name();
                                    let n = self.play.pen_clear(u.as_deref());
                                    self.pen_drag = None;
                                    self.cmd
                                        .show_toast(format!("pen: cleared {n} stroke(s)"), false);
                                    self.play.wake();
                                }
                                _ if name.eq_ignore_ascii_case("c") => {
                                    let col = self.play.cycle_pen_color();
                                    self.cmd
                                        .show_toast(format!("pen color: {}", col.as_str()), false);
                                    self.play.wake();
                                }
                                "1" | "2" | "3" | "4" => {
                                    use play::attention::PenColor;
                                    let col = match name {
                                        "1" => PenColor::Crimson,
                                        "2" => PenColor::Gold,
                                        "3" => PenColor::Cyan,
                                        _ => PenColor::Emerald,
                                    };
                                    self.play.set_pen_color(col);
                                    self.cmd
                                        .show_toast(format!("pen color: {}", col.as_str()), false);
                                    self.play.wake();
                                }
                                _ => {}
                            }
                        }
                        return;
                    }
                }

                if (self.hooks.wants_folder() || self.hooks.wants_open_shortcut())
                    && opener
                    && matches!(&logical_key, Key::Character(c) if c.eq_ignore_ascii_case("o"))
                {
                    if down && !repeat {
                        self.modifiers = ModifiersState::empty();
                        self.play.release_all();
                        if self.hooks.wants_folder() {
                            if self.hooks.choose_folder(&mut self.session) {
                                self.update_title();
                            }
                        } else {
                            let view = self.view();
                            if self
                                .hooks
                                .open_shortcut(&mut self.session, &mut self.play, view)
                            {
                                self.after_scene_switch();
                            } else {
                                self.say();
                            }
                        }
                    }
                    return;
                }
                if down
                    && !self.composing
                    && !shortcut
                    && let Some(text) = &text
                {
                    self.play.typed(text);
                }
                if repeat {
                    return;
                }
                let Some(name) = key_name else {
                    return;
                };
                if down && !self.play.is_standalone() && self.session.stage_tile_count() >= 2 {
                    if name == "F2" {
                        self.session.stage_toggle_enabled();
                        self.stop_sound_worker();
                        self.update_title();
                        self.play.wake();
                        return;
                    }
                    if name == "F3" {
                        self.session.stage_toggle_background();
                        self.stage_badge_tick = None;
                        self.update_title();
                        self.play.wake();
                        return;
                    }
                    if self.session.stage_total_pages() > 1
                        && (name == "PageUp" || (shortcut && name == "["))
                    {
                        if let Ok(st) = self.session.stage_page_prev() {
                            self.stop_sound_worker();
                            self.stage_badge_tick = None;
                            self.update_title();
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
                            self.play.wake();
                        }
                        return;
                    }
                    if self.session.stage_total_pages() > 1
                        && (name == "PageDown" || (shortcut && name == "]"))
                    {
                        if let Ok(st) = self.session.stage_page_next() {
                            self.stop_sound_worker();
                            self.stage_badge_tick = None;
                            self.update_title();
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
                            self.play.wake();
                        }
                        return;
                    }
                    if shortcut
                        && name.len() == 1
                        && let Some(digit) = name.chars().next().and_then(|c| c.to_digit(10))
                        && (1..=9).contains(&digit)
                    {
                        let idx = (digit - 1) as usize;
                        if idx < self.session.stage_visible_count() {
                            let _ = self.session.stage_focus_index(idx);
                            self.stop_sound_worker();
                            self.update_title();
                            self.play.wake();
                            return;
                        }
                    }
                }
                if down
                    && name == "Escape"
                    && self.pointer_mode == PointerMode::Lock
                    && self.held.is_some()
                {
                    self.swallowed_button = None;
                    self.let_go();
                    self.play.release_all();
                    return;
                }
                self.play.key(&mut self.session, &name, down);
                self.sync_audio_pause();
                self.say();
            }
            WindowEvent::RedrawRequested => {
                if self.device_is_ahead() {
                    std::thread::sleep(Duration::from_millis(1));
                } else {
                    self.frame();
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        let (Some(at), Some(window)) = (self.held, &self.window) else {
            return;
        };
        if let DeviceEvent::MouseMotion { delta } = event {
            let scale = window.scale_factor();
            if self.pointer_mode == PointerMode::Lock {
                self.play
                    .move_pointer((delta.0 * scale) as f32, (delta.1 * scale) as f32);
            } else {
                let size = window.inner_size();
                let next = crate::pointer::held_step(at, delta, scale, (size.width, size.height));
                self.held = Some(next);
                self.play.pointer(next.0 as f32, next.1 as f32);
            }
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.stop_sound_worker();
        self.confirm();
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        H::poll_pending(self, event_loop);
        self.wear(event_loop);
        let has_pad = self
            .gamepad
            .as_ref()
            .is_some_and(|gamepad| gamepad.connected() > 0);
        if self.hooks.is_loading() {
            self.pace_resting_redraw(event_loop, Duration::from_millis(16));
            return;
        }
        if self.play.resting() && !has_pad && !self.cmd.is_open() {
            let now_s = self.play.now();
            let mark_alive = self.play.attention().mark(now_s).is_some();
            let had_mark_label = self
                .pen_overlay
                .as_ref()
                .is_some_and(|(k, _)| k.mark_label.is_some());
            if mark_alive || had_mark_label {
                self.pace_resting_redraw(event_loop, Duration::from_millis(16));
                return;
            }
            if self.inspector.wants_graph_animation() && !self.play.paused() {
                self.pace_resting_redraw(event_loop, Duration::from_millis(40));
                return;
            }
            let has_active_mention = self.play.attention().mentions().iter().any(|m| {
                m.role == play::attention::MentionRole::Human
                    && matches!(
                        m.status,
                        play::attention::MentionStatus::Pending
                            | play::attention::MentionStatus::Working
                    )
            });
            if has_active_mention {
                self.pace_resting_redraw(event_loop, Duration::from_millis(200));
                return;
            }
            if self.cmd.tick_toast() || self.inspector.has_active_flash() {
                if self.inspector.has_active_flash() {
                    self.pace_resting_redraw(event_loop, Duration::from_millis(100));
                } else {
                    self.next_resting_redraw = None;
                    event_loop.set_control_flow(ControlFlow::WaitUntil(
                        Instant::now() + Duration::from_millis(100),
                    ));
                }
                return;
            }
            if self.cmd_overlay.is_some() {
                self.cmd_overlay = None;
                self.next_resting_redraw = None;
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
                return;
            }
            self.next_resting_redraw = None;
            let sleep_ms = if self.hooks.is_serving() { 16 } else { 250 };
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + Duration::from_millis(sleep_ms),
            ));
            return;
        }
        self.next_resting_redraw = None;
        event_loop.set_control_flow(ControlFlow::Poll);
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

/// Whether a GPU device presentation error can be recovered by reading the
/// resident image back to the host and uploading unpacked RGBA pixels.
/// Swapchain, surface, and device-lost errors share the same faulted GPU
/// device and must never trigger a GPU download fallback.
fn should_download_after_present_error(error: &str) -> bool {
    error.contains("compressed texture") || error.contains("pixel encoding")
}

#[cfg(test)]
mod tests {
    use super::should_download_after_present_error;

    #[test]
    fn present_error_download_fallback_only_allows_format_unpacking() {
        assert!(should_download_after_present_error(
            "resident compressed texture cannot be presented directly without unpacking"
        ));
        assert!(should_download_after_present_error(
            "pixel encoding `u8` cannot be presented directly on the GPU"
        ));
        assert!(!should_download_after_present_error(
            "no surface texture: Validation"
        ));
        assert!(!should_download_after_present_error(
            "the GPU device was lost (the device said: DX12 TDR)"
        ));
    }
}
