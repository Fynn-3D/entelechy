//! Shared native window loop (`winit` + `wgpu` presenter + `softbuffer`
//! fallback + `cpal` audio + `gilrs` gamepads) for both `entelechy-player`
//! and standalone exported applications (`entelechy-runner`).

#[cfg(feature = "studio")]
mod actions;
mod audio_sync;
mod events;
mod frame;
mod overlays;
mod studio;

use std::process::ExitCode;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use entelechy_gpu::present::{Display, Presenter};
use entelechy_graph::{Graph, NodeId};
use entelechy_session::Session;
use entelechy_session::audio_slice::AudioSlice;
pub use entelechy_session::bundle::PointerMode;
use entelechy_stage::{self as play, Placement, Play, View};
use winit::dpi::LogicalSize;
use winit::event::MouseButton;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::ModifiersState;
use winit::window::{CursorGrabMode, CursorIcon, CustomCursor, Fullscreen, Window};

use crate::audio::Audio;
use crate::gamepad::Gamepad;
use crate::sound_worker::SoundWorker;

use studio::StudioSlot;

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
    /// Whether the optional built-in Studio UI starts mounted (`false` in
    /// standalone `entelechy-runner` and `--minimal` Player launches).
    pub studio_mounted: bool,
    /// Whether the window launches directly into borderless fullscreen (`--fullscreen`).
    pub fullscreen: bool,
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

    /// Whether deferred protocol requests are still queued for the next turn.
    fn has_deferred(&self) -> bool {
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
        if path.as_os_str().is_empty() {
            return self.open_shortcut(session, play, view);
        }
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
    #[cfg(feature = "studio")]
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
    fullscreen_requested: bool,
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
    cursor_in_window: bool,
    held: Option<(f64, f64)>,
    swallowed_button: Option<MouseButton>,
    modifiers: ModifiersState,
    composing: bool,
    /// Optional pluggable Studio + Multiverse Stage slot (ZST when built without `studio`).
    studio: StudioSlot,
    /// Last OS cursor icon applied by Studio / Atom Pen (single source of truth
    /// so OS cursor always reflects live state even when `StudioHost` already
    /// refreshed its logical cursor internally).
    #[cfg(feature = "studio")]
    applied_cursor: Option<CursorIcon>,
    /// Whether the OS crosshair cursor is currently applied for Atom Pen mode.
    #[cfg(not(feature = "studio"))]
    pen_cursor_applied: bool,
    /// Smoothed wall-clock total frame cost including GPU `show()` present wait
    /// (captures Metal swapchain backpressure missed by CPU submit time alone).
    last_full_frame_ms: Option<f32>,
    /// Next scheduled periodic redraw deadline while the scene is resting so
    /// `about_to_wait` never spin-loops `window.request_redraw()` at 1,000+ FPS.
    next_resting_redraw: Option<Instant>,
    /// Most recent GPU presentation error already printed to stderr, used to
    /// deduplicate repeated swapchain/device-lost notices while keeping Player alive.
    last_present_error: Option<String>,
    /// Fatal startup/presentation error recorded during `resumed`, surfaced
    /// cleanly to callers of [`Self::run_checked`] instead of exiting silently.
    fatal_error: Option<String>,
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
        let mut studio = StudioSlot::new(config.studio_mounted);
        studio.set_fullscreen(config.fullscreen);
        Self {
            session,
            play,
            hooks,
            scale: config.scale,
            requested: config.requested,
            fullscreen_requested: config.fullscreen,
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
            cursor_in_window: true,
            held: None,
            swallowed_button: None,
            modifiers: ModifiersState::empty(),
            composing: false,
            studio,
            #[cfg(feature = "studio")]
            applied_cursor: None,
            #[cfg(not(feature = "studio"))]
            pen_cursor_applied: false,
            last_full_frame_ms: None,
            next_resting_redraw: None,
            last_present_error: None,
            fatal_error: None,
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
        self.studio
            .scene_viewport(self.play.is_standalone(), win_w, win_h, scale_px)
    }

    /// Current physical scene viewport dimensions, scale factor, and audio queue state.
    pub fn view(&self) -> View {
        let (window, scale) = match &self.window {
            Some(window) => {
                let size = window.inner_size();
                let scale = window.scale_factor() as f32;
                let dims = if let Some(frozen) = self.studio.frozen_resize_dims() {
                    frozen
                } else if size.width == 0 || size.height == 0 {
                    // Minimized window on Windows reports `0x0`: keep the last valid
                    // non-zero viewport so scenes reading `window()` never fail.
                    let (fw, fh) = if self.last_size.0 > 0 && self.last_size.1 > 0 {
                        self.last_size
                    } else {
                        self.requested.unwrap_or(DEFAULT_WINDOW)
                    };
                    [fw as f32, fh as f32]
                } else {
                    #[cfg(feature = "studio")]
                    let dims = {
                        let raw = View {
                            window: [size.width as f32, size.height as f32],
                            scale,
                            rate: 0.0,
                            queued: 0,
                        };
                        self.studio
                            .effective_scene_view(
                                raw,
                                self.play.is_standalone(),
                                self.play.replaying(),
                            )
                            .window
                    };
                    #[cfg(not(feature = "studio"))]
                    let dims = {
                        let scale_px = scale.round().max(1.0) as u32;
                        let vp = self.scene_viewport(size.width, size.height, scale_px);
                        if vp.width > 0 && vp.height > 0 {
                            [vp.width as f32, vp.height as f32]
                        } else {
                            [size.width as f32, size.height as f32]
                        }
                    };
                    dims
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
        self.last_full_frame_ms = None;
        self.studio.on_scene_switch();
        self.sync_inspector_cursor();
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
    /// `--window` size or fullscreen mode was requested.
    pub fn fit_initial_output(&self, width: u32, height: u32) {
        if self.requested.is_some()
            || self.fullscreen_requested
            || self.is_fullscreen()
            || width == 0
            || height == 0
        {
            return;
        }
        let wanted = (width * self.scale, height * self.scale);
        if wanted != DEFAULT_WINDOW
            && let Some(window) = &self.window
        {
            let _ = window.request_inner_size(LogicalSize::new(wanted.0, wanted.1));
        }
    }

    /// Whether the native window is currently in borderless fullscreen mode.
    pub fn is_fullscreen(&self) -> bool {
        self.window
            .as_ref()
            .map_or(self.fullscreen_requested, |w| w.fullscreen().is_some())
    }

    /// Enters or exits native borderless fullscreen mode and synchronizes Studio chrome.
    pub fn set_fullscreen(&mut self, fullscreen: bool) -> bool {
        self.fullscreen_requested = fullscreen;
        if let Some(window) = &self.window {
            let mode = fullscreen.then(|| Fullscreen::Borderless(window.current_monitor()));
            window.set_fullscreen(mode);
        }
        self.studio.set_fullscreen(fullscreen);
        self.next_resting_redraw = None;
        self.play.wake();
        if let Some(window) = &self.window {
            window.request_redraw();
        }
        fullscreen
    }

    /// Toggles native borderless fullscreen mode (`F11` / `Alt+Enter`) and returns the new state.
    pub fn toggle_fullscreen(&mut self) -> bool {
        let next = !self.is_fullscreen();
        self.set_fullscreen(next)
    }
    #[cfg(feature = "studio")]
    fn sync_inspector_cursor(&mut self) {
        let Some(window) = &self.window else {
            return;
        };
        if !self.play.is_standalone() && self.play.pen_active() {
            if self.applied_cursor != Some(CursorIcon::Crosshair) {
                window.set_cursor(CursorIcon::Crosshair);
                self.applied_cursor = Some(CursorIcon::Crosshair);
            }
            return;
        }
        let want = if self.studio_active() {
            let _ = self.studio.sync_cursor_hint();
            match self.studio.cursor() {
                crate::inspector::InspectorCursor::Default => CursorIcon::Default,
                crate::inspector::InspectorCursor::Grab => CursorIcon::Grab,
                crate::inspector::InspectorCursor::Grabbing => CursorIcon::Grabbing,
                crate::inspector::InspectorCursor::ResizeEW => CursorIcon::EwResize,
                crate::inspector::InspectorCursor::ResizeNS => CursorIcon::NsResize,
                crate::inspector::InspectorCursor::ResizeNWSE => CursorIcon::NwseResize,
                crate::inspector::InspectorCursor::Crosshair => CursorIcon::Crosshair,
                crate::inspector::InspectorCursor::Text => CursorIcon::Text,
            }
        } else {
            CursorIcon::Default
        };
        if self.applied_cursor != Some(want) {
            window.set_cursor(want);
            self.applied_cursor = Some(want);
        }
    }

    #[cfg(not(feature = "studio"))]
    fn sync_inspector_cursor(&mut self) {}

    fn wear(&mut self, event_loop: &ActiveEventLoop) {
        #[cfg(not(feature = "studio"))]
        {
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
                if self.pointer_look.is_none()
                    && let Some(window) = &self.window
                {
                    window.set_cursor(CursorIcon::Default);
                }
            }
        }
        self.sync_inspector_cursor();
        #[cfg(feature = "studio")]
        if (!self.play.is_standalone() && self.play.pen_active())
            || self.studio.cursor_is_custom(self.play.is_standalone())
        {
            return;
        }
        let (Some(window), Some(look)) = (&self.window, self.pointer_look.take()) else {
            return;
        };
        match look {
            play::PointerLook::System => {
                window.set_cursor(CursorIcon::Default);
                #[cfg(feature = "studio")]
                {
                    self.applied_cursor = Some(CursorIcon::Default);
                }
            }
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
                    Ok(source) => {
                        window.set_cursor(event_loop.create_custom_cursor(source));
                        #[cfg(feature = "studio")]
                        {
                            self.applied_cursor = Some(CursorIcon::Default);
                        }
                    }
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
            self.studio.clear_pointer_capture();
        }
    }

    fn let_go(&mut self) {
        self.studio.clear_pointer_capture();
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

    /// Runs the native `winit` event loop until the window closes, returning
    /// any fatal window/GPU startup error instead of exiting silently.
    pub fn run_checked(mut self) -> Result<(), String> {
        let event_loop =
            EventLoop::new().map_err(|error| format!("cannot start the event loop: {error}"))?;
        event_loop.set_control_flow(ControlFlow::Poll);
        event_loop
            .run_app(&mut self)
            .map_err(|error| error.to_string())?;
        if let Some(fatal) = self.fatal_error {
            return Err(fatal);
        }
        Ok(())
    }

    /// Runs the native `winit` event loop until the window closes.
    pub fn run(self) -> ExitCode {
        match self.run_checked() {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::FAILURE
            }
        }
    }

    #[cfg(feature = "studio")]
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
