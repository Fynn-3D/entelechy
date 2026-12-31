//! Shared native window loop (`winit` + `wgpu` presenter + `softbuffer`
//! fallback + `cpal` audio + `gilrs` gamepads) for both `entelechy-player`
//! and standalone exported applications (`entelechy-runner`).

mod audio_sync;
mod boot;
mod events;
mod frame;
mod overlays;

pub use boot::{BootHooks, ReadyWindow};

use std::process::ExitCode;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use entelechy_gpu::present::{Display, Presenter};
use entelechy_graph::{Graph, NodeId};
use entelechy_session::audio_slice::AudioSlice;
pub use entelechy_session::bundle::PointerMode;
use entelechy_session::{Session, ShellRoute};
use entelechy_stage::{self as play, Placement, Play, View};
use winit::dpi::LogicalSize;
use winit::event::MouseButton;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::ModifiersState;
use winit::window::{CursorGrabMode, CursorIcon, CustomCursor, Fullscreen, Window};

use crate::audio::Audio;
use crate::gamepad::Gamepad;
use crate::sound_worker::SoundWorker;

use audio_sync::PendingAudioStart;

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
    /// Whether the window launches directly into borderless fullscreen (`--fullscreen`).
    pub fullscreen: bool,
}

/// Host callbacks differentiating the live `entelechy-player` from a standalone
/// `entelechy-runner` application.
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

    /// Opens a dropped `.esn`, `.entc`, `.replay`, or project folder in place;
    /// returns true if switched.
    fn drop_path(
        &mut self,
        _path: std::path::PathBuf,
        _session: &mut Session,
        _play: &mut Play,
        _view: View,
    ) -> bool {
        false
    }

    /// Whether the most recent `drop_path` or `open_shortcut` hot-swapped a
    /// Shell `.entc` cartridge in-place without switching the target world.
    fn take_shell_swapped(&mut self) -> bool {
        false
    }

    /// Whether a mounted self-hosted Shell scene is currently active.
    fn shell_active(&self) -> bool {
        false
    }

    /// Latest input and sub-viewport routing emitted by the Shell (`to stage`).
    fn shell_route(&self) -> ShellRoute {
        ShellRoute::default()
    }

    /// Whether the Shell has pending input requiring a redraw even if the
    /// target world is resting.
    fn shell_needs_frame(&self) -> bool {
        false
    }

    /// Toggles the mounted Shell on or off (`F12`), returning `Some(active)`
    /// when a Shell is mounted.
    fn shell_toggle(&mut self) -> Option<bool> {
        None
    }

    /// Delivers a window cursor position in physical pixels to the Shell.
    fn shell_pointer(&mut self, _x: f32, _y: f32) {}

    /// Delivers a pointer button press/release to the Shell.
    fn shell_button(&mut self, _which: u8, _down: bool) {}

    /// Delivers a mouse scroll wheel delta to the Shell.
    fn shell_wheel(&mut self, _x: f32, _y: f32) {}

    /// Syncs held modifier flags to the Shell.
    fn shell_modifiers(&mut self, _shift: bool, _control: bool, _alt: bool, _command: bool) {}

    /// Delivers a named key press/release to the Shell.
    fn shell_key(&mut self, _name: &str, _down: bool) {}

    /// Delivers typed/IME text to the Shell.
    fn shell_typed(&mut self, _text: &str) {}

    /// Releases all held keys and pointer buttons in the Shell.
    fn shell_release_all(&mut self) {}

    /// Notifies the Shell that the target scene switched so projected world
    /// tables refresh immediately.
    fn shell_on_scene_switch(&mut self) {}

    /// Borrows the active Shell [`Session`] for zero-copy GPU presentation.
    fn shell_session(&self) -> Option<&Session> {
        None
    }

    /// Mutably borrows the active Shell [`Session`] for Host picture fallback.
    fn shell_session_mut(&mut self) -> Option<&mut Session> {
        None
    }

    /// Steps the mounted Shell over the target world's freshly rendered frame,
    /// returning the Shell's output picture handle to present, or `None` to
    /// fall back atomically to the target world's own picture.
    fn shell_step(
        &mut self,
        _target: &mut Session,
        _target_play: &mut Play,
        _full_view: View,
        _target_view: View,
        _target_picture: Option<entelechy_kernel::Handle>,
        _world_size: (u32, u32),
    ) -> Option<entelechy_kernel::Handle> {
        None
    }
}

/// Which world owns the current mouse button drag when a Shell is mounted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PointerOwner {
    Shell,
    Target,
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
    /// Last output picture dimensions in pixels.
    pub last_size: (u32, u32),
    /// Last presented Multiverse Stage tile cells for click-to-focus.
    stage_cells: Vec<Placement>,
    audio: Option<Audio>,
    sound_worker: Option<SoundWorker>,
    starting_audio: Option<PendingAudioStart>,
    pending_audio_slice: Option<(Arc<Graph>, AudioSlice)>,
    offload_checked: Option<(Arc<Graph>, Option<NodeId>)>,
    gamepad: Option<Gamepad>,
    audio_allowed: bool,
    audio_failed: bool,
    pointer_look: Option<play::PointerLook>,
    shell_cursor: u8,
    pointer_mode: PointerMode,
    cursor: (f64, f64),
    held: Option<(f64, f64)>,
    swallowed_button: Option<MouseButton>,
    pointer_owner: Option<PointerOwner>,
    buttons_down: u8,
    modifiers: ModifiersState,
    composing: bool,
    /// Next scheduled periodic redraw deadline while the scene is resting so
    /// `about_to_wait` never spin-loops `window.request_redraw()` on Windows.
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
            last_size: (0, 0),
            stage_cells: Vec::new(),
            audio: None,
            sound_worker: None,
            starting_audio: None,
            pending_audio_slice: None,
            offload_checked: None,
            gamepad,
            audio_allowed: config.audio_allowed,
            audio_failed: false,
            pointer_look: None,
            shell_cursor: 0,
            pointer_mode: config.pointer_mode,
            cursor: (0.0, 0.0),
            held: None,
            swallowed_button: None,
            pointer_owner: None,
            buttons_down: 0,
            modifiers: ModifiersState::empty(),
            composing: false,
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

    /// Current physical scene viewport dimensions, scale factor, and audio queue state.
    pub fn view(&self) -> View {
        let (window, scale) = match &self.window {
            Some(window) => {
                let size = window.inner_size();
                let scale = window.scale_factor() as f32;
                let dims = if size.width == 0 || size.height == 0 {
                    // Minimized window on Windows reports `0x0`: keep the last valid
                    // non-zero viewport so scenes reading `window()` never fail.
                    let (fw, fh) = if self.last_size.0 > 0 && self.last_size.1 > 0 {
                        self.last_size
                    } else {
                        self.requested.unwrap_or(DEFAULT_WINDOW)
                    };
                    [fw as f32, fh as f32]
                } else {
                    [size.width as f32, size.height as f32]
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

    /// Whether the native window is currently minimized (`0x0` inner size).
    pub(super) fn is_minimized(&self) -> bool {
        self.window.as_ref().is_some_and(|w| {
            let s = w.inner_size();
            s.width == 0 || s.height == 0
        })
    }

    fn window_pixel_size(&self, view: View) -> (u32, u32) {
        match &self.window {
            Some(window) => {
                let s = window.inner_size();
                (s.width.max(1), s.height.max(1))
            }
            None => (
                view.window[0].round().max(1.0) as u32,
                view.window[1].round().max(1.0) as u32,
            ),
        }
    }

    fn device_is_ahead(&self) -> bool {
        should_pace_for_audio(
            self.play.paused(),
            self.sound_worker.is_some(),
            self.audio.as_ref().map(Audio::has_room),
        )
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
        self.stage_cells.clear();
        self.audio = None;
        self.audio_failed = false;
        self.pointer_owner = None;
        self.buttons_down = 0;
        self.pointer_look = Some(play::PointerLook::System);
        self.shell_cursor = 0;
        self.hooks.shell_on_scene_switch();
        self.say();
        self.update_title();
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    /// Resets transient pointer/cursor routing and refreshes the window title
    /// after hot-swapping a Shell `.entc` cartridge in-place without touching
    /// the running target world or its audio stream.
    pub fn after_shell_swap(&mut self) {
        self.pointer_owner = None;
        self.buttons_down = 0;
        self.shell_cursor = 0;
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

    /// Enters or exits native borderless fullscreen mode.
    pub fn set_fullscreen(&mut self, fullscreen: bool) -> bool {
        self.fullscreen_requested = fullscreen;
        if let Some(window) = &self.window {
            let mode = fullscreen.then(|| Fullscreen::Borderless(window.current_monitor()));
            window.set_fullscreen(mode);
        }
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

    pub(super) fn sync_shell_cursor(&mut self) {
        let desired = if self.hooks.shell_active() {
            self.hooks.shell_route().cursor
        } else {
            0
        };
        if desired == self.shell_cursor {
            return;
        }
        self.shell_cursor = desired;
        let Some(window) = &self.window else {
            return;
        };
        let icon = match desired {
            1 => CursorIcon::Pointer,
            2 => CursorIcon::Grab,
            3 => CursorIcon::Grabbing,
            4 => CursorIcon::EwResize,
            5 => CursorIcon::NsResize,
            6 => CursorIcon::Text,
            7 => CursorIcon::Crosshair,
            _ => CursorIcon::Default,
        };
        window.set_cursor(icon);
    }

    fn wear(&mut self, event_loop: &ActiveEventLoop) {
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

    /// Attaches a freshly created (or boot-handed-off) native window, opening
    /// a GPU swapchain presenter or software fallback surface on it. Returns
    /// `false` with [`Self::fatal_error`] populated if presentation cannot start.
    pub(super) fn attach_window(
        &mut self,
        window: Arc<Window>,
        event_loop: &ActiveEventLoop,
    ) -> bool {
        let size = window.inner_size();
        let mut gpu_present_err: Option<String> = None;
        if let Some(display) = &self.display {
            match display.presenter(window.clone(), size.width, size.height) {
                Ok(presenter) => {
                    self.presenter = Some(presenter);
                    eprintln!("presenting on the device");
                }
                Err(error) => {
                    eprintln!("device presentation unavailable ({error}); blitting");
                    gpu_present_err = Some(error.to_string());
                }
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
                        let msg = match gpu_present_err {
                            Some(why) => {
                                format!(
                                    "cannot present to the window (GPU: {why}; software: {error})"
                                )
                            }
                            None => format!("cannot present to the window: {error}"),
                        };
                        eprintln!("{msg}");
                        self.fatal_error = Some(msg);
                        event_loop.exit();
                        return false;
                    }
                }
            }
            #[cfg(not(feature = "software-blit"))]
            {
                let msg = match gpu_present_err {
                    Some(why) => format!(
                        "GPU presenter unavailable ({why}) and software blitting is not included in this runtime"
                    ),
                    None => format!(
                        "GPU presenter unavailable (active backend `{}` has no GPU display) and software blitting is not included in this runtime",
                        self.session.runtime().backend_name()
                    ),
                };
                eprintln!("{msg}");
                self.fatal_error = Some(msg);
                event_loop.exit();
                return false;
            }
        }
        window.set_ime_allowed(true);
        self.window = Some(window);
        self.update_title();
        true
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

/// Whether video frame pacing should yield to the inline hardware audio ring.
/// While paused the hardware audio stream stops draining its ring, so yielding
/// on a full ring would deadlock frame rendering and Shell UI responsiveness.
fn should_pace_for_audio(paused: bool, has_worker: bool, audio_has_room: Option<bool>) -> bool {
    !paused && !has_worker && audio_has_room == Some(false)
}

#[cfg(test)]
mod tests {
    use super::{should_download_after_present_error, should_pace_for_audio};

    #[test]
    fn paused_inline_audio_never_deadlocks_frame_pacing() {
        assert!(should_pace_for_audio(false, false, Some(false)));
        assert!(!should_pace_for_audio(false, false, Some(true)));
        assert!(!should_pace_for_audio(false, false, None));
        assert!(!should_pace_for_audio(false, true, Some(false)));
        assert!(!should_pace_for_audio(true, false, Some(false)));
    }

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
