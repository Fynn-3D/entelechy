//! Window-first asynchronous boot phase for native [`WindowRunner`] hosts.
//!
//! Opens the OS window immediately (~50 ms) and paints the centered Living Seed
//! boot card while graphics device wake-up (`Warm::open_for_window` /
//! `Session::open_bundle`) runs on a worker thread, then hands off seamlessly
//! to the GPU swapchain on the exact same `Arc<Window>` without creating a
//! second window.

#[cfg(feature = "software-blit")]
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use entelechy_gpu::present::Display;
use entelechy_session::Session;
use entelechy_stage::Play;
use entelechy_stage::hud::StageCard;
#[cfg(feature = "software-blit")]
use entelechy_stage::hud::{self, Panel};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState};
use winit::platform::modifier_supplement::KeyEventExtModifierSupplement;
use winit::window::{Fullscreen, Theme, Window, WindowId};

use crate::gamepad::Gamepad;

use super::{DEFAULT_WINDOW, WindowConfig, WindowHooks, WindowRunner};

/// Payload handed from [`BootHooks::poll_ready`] into [`WindowRunner`] the
/// instant background runtime initialization completes.
pub struct ReadyWindow<H> {
    /// Initialized Entelechy session (or placeholder while a scene compiles).
    pub session: Session,
    /// Initialized device-free play state.
    pub play: Play,
    /// Optional GPU display handle, if a GPU backend opened.
    pub display: Option<Display>,
    /// Optional gamepad manager opened alongside or after boot.
    pub gamepad: Option<Gamepad>,
    /// Front-specific window hooks (`DevHooks` or standalone `AppHooks`).
    pub hooks: H,
    /// Optional initial output dimensions already known from frame 0 warm-up.
    pub initial_size: Option<(u32, u32)>,
}

/// Host callbacks driving the brief pre-GPU boot phase so the native window
/// and Living Seed boot card appear immediately while GPU device wake-up runs
/// off the UI thread.
pub trait BootHooks<H: WindowHooks>: Sized {
    /// Initial window title shown immediately upon window creation.
    fn initial_title(&self) -> &str;

    /// Centered Living Seed boot card painted while waiting for the GPU/runtime.
    fn boot_card(&self) -> StageCard;

    /// Starts background runtime/GPU initialization right after the native
    /// window is created and its initial Living Seed boot card has painted.
    ///
    /// Starting GPU driver loading after window creation avoids Windows NT
    /// loader-lock contention with `CreateWindowExW` / DWM / GDI during cold
    /// discrete GPU wake-up and hands the worker the exact OS HiDPI viewport.
    fn start_boot(&mut self, size: (u32, u32), scale: f32) -> Result<(), String>;

    /// Non-blocking poll for completion of background runtime initialization.
    /// Returns `Ok(Some(ready))` when ready to attach to the open window,
    /// `Ok(None)` while still booting, or `Err(fatal)` to exit with an error.
    fn poll_ready(&mut self) -> Result<Option<ReadyWindow<H>>, String>;
}

/// Pre-GPU software boot painting is enabled only where dropping `softbuffer`
/// leaves the native window surface untouched for a subsequent `wgpu::Surface`
/// swapchain (Win32 GDI `BitBlt` and Linux X11 `XPutImage`).
///
/// macOS `softbuffer` leaves an added `CALayer` sublayer attached on `Drop`,
/// and Linux Wayland binds the `wl_surface` buffer protocol with `wl_shm`.
fn can_boot_paint_software() -> bool {
    #[cfg(all(feature = "software-blit", target_os = "windows"))]
    {
        true
    }
    #[cfg(all(feature = "software-blit", target_os = "linux"))]
    {
        std::env::var_os("WAYLAND_DISPLAY").is_none()
    }
    #[cfg(not(all(
        feature = "software-blit",
        any(target_os = "windows", target_os = "linux")
    )))]
    {
        false
    }
}

#[cfg(feature = "software-blit")]
fn paint_card_into(card: &StageCard, scale: u32, width: u32, height: u32, buffer: &mut [u32]) {
    buffer.fill(0);
    let panel: Panel = hud::stage_card(card, scale.max(1));
    hud::stamp(&panel, buffer, width, height);
}

struct BootState<B> {
    config: WindowConfig,
    boot: B,
    window: Option<Arc<Window>>,
    #[cfg(feature = "software-blit")]
    surface: Option<softbuffer::Surface<Arc<Window>, Arc<Window>>>,
    modifiers: ModifiersState,
    pending_drop: Option<PathBuf>,
}

impl<B> BootState<B> {
    #[cfg(feature = "software-blit")]
    fn ensure_boot_surface(&mut self) {
        if self.surface.is_some() || !can_boot_paint_software() {
            return;
        }
        let Some(window) = &self.window else {
            return;
        };
        if let Ok(context) = softbuffer::Context::new(window.clone())
            && let Ok(surface) = softbuffer::Surface::new(&context, window.clone())
        {
            self.surface = Some(surface);
        }
    }

    #[cfg(not(feature = "software-blit"))]
    fn ensure_boot_surface(&mut self) {
        let _ = can_boot_paint_software();
    }

    fn paint_boot_card<H: WindowHooks>(&mut self)
    where
        B: BootHooks<H>,
    {
        #[cfg(feature = "software-blit")]
        {
            let (Some(window), Some(surface)) = (&self.window, &mut self.surface) else {
                return;
            };
            let size = window.inner_size();
            let (Some(width), Some(height)) =
                (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
            else {
                return;
            };
            if surface.resize(width, height).is_err() {
                return;
            }
            let Ok(mut buffer) = surface.buffer_mut() else {
                return;
            };
            let scale = window.scale_factor().round().max(1.0) as u32;
            let card = self.boot.boot_card();
            paint_card_into(&card, scale, size.width, size.height, &mut buffer);
            let _ = buffer.present();
        }
        #[cfg(not(feature = "software-blit"))]
        {
            let _ = &self.window;
        }
    }

    fn drop_boot_surface(&mut self) {
        #[cfg(feature = "software-blit")]
        {
            self.surface = None;
        }
    }
}

enum AppPhase<B, H> {
    Booting(BootState<B>),
    Running(Box<WindowRunner<H>>),
    Failed(String),
}

struct BootApp<B, H> {
    phase: AppPhase<B, H>,
}

impl<B: BootHooks<H>, H: WindowHooks> BootApp<B, H> {
    fn try_handoff(&mut self, event_loop: &ActiveEventLoop) -> bool {
        let AppPhase::Booting(state) = &mut self.phase else {
            return false;
        };
        if state.window.is_none() {
            return false;
        }
        match state.boot.poll_ready() {
            Ok(None) => false,
            Err(fatal) => {
                eprintln!("error: {fatal}");
                state.drop_boot_surface();
                self.phase = AppPhase::Failed(fatal);
                event_loop.exit();
                true
            }
            Ok(Some(ready)) => {
                // Release any pre-GPU software surface BEFORE creating the GPU
                // swapchain on the existing native window handle.
                state.drop_boot_surface();
                let window = state.window.take().expect("checked");
                let pending_drop = state.pending_drop.take();
                let config = WindowConfig {
                    scale: state.config.scale,
                    requested: state.config.requested,
                    pointer_mode: state.config.pointer_mode,
                    audio_allowed: state.config.audio_allowed,
                    fullscreen: state.config.fullscreen,
                };
                let mut runner = WindowRunner::new(
                    ready.session,
                    ready.play,
                    ready.display,
                    ready.gamepad,
                    config,
                    ready.hooks,
                );
                if let Some(size) = ready.initial_size {
                    runner.last_size = size;
                }
                runner.say();
                if !runner.attach_window(window, event_loop) {
                    let msg = runner
                        .fatal_error
                        .take()
                        .unwrap_or_else(|| "cannot attach window presenter".to_owned());
                    self.phase = AppPhase::Failed(msg);
                    event_loop.exit();
                    return true;
                }
                if let Some((w, h)) = ready.initial_size {
                    runner.fit_initial_output(w, h);
                }
                if let Some(path) = pending_drop {
                    let view = runner.view();
                    if runner
                        .hooks
                        .drop_path(path, &mut runner.session, &mut runner.play, view)
                    {
                        runner.after_scene_switch();
                    } else if runner.hooks.take_shell_swapped() {
                        runner.after_shell_swap();
                    } else {
                        runner.say();
                    }
                }
                let _ = runner.frame();
                self.phase = AppPhase::Running(Box::new(runner));
                true
            }
        }
    }
}

impl<B: BootHooks<H>, H: WindowHooks> ApplicationHandler for BootApp<B, H> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        match &mut self.phase {
            AppPhase::Running(runner) => runner.resumed(event_loop),
            AppPhase::Failed(_) => {}
            AppPhase::Booting(state) => {
                if state.window.is_some() {
                    return;
                }
                let (logical_width, logical_height) =
                    state.config.requested.unwrap_or(DEFAULT_WINDOW);
                let mut attributes = Window::default_attributes()
                    .with_title(state.boot.initial_title())
                    .with_inner_size(LogicalSize::new(logical_width, logical_height))
                    .with_theme(Some(Theme::Dark));
                if state.config.fullscreen {
                    attributes = attributes.with_fullscreen(Some(Fullscreen::Borderless(None)));
                }
                let window = match event_loop.create_window(attributes) {
                    Ok(window) => Arc::new(window),
                    Err(error) => {
                        let msg = format!("cannot create a window: {error}");
                        eprintln!("{msg}");
                        self.phase = AppPhase::Failed(msg);
                        event_loop.exit();
                        return;
                    }
                };
                let size = window.inner_size();
                let scale = window.scale_factor() as f32;
                state.window = Some(window);

                // Paint the centered Living Seed boot card BEFORE spawning GPU
                // driver initialization so Windows `CreateWindowExW` / DWM /
                // GDI never contend on the NT loader lock with Vulkan/DX12 ICD
                // wake-up (`nvoglv64.dll`), keeping time-to-window ~30-50 ms
                // even on cold discrete laptop GPUs.
                state.ensure_boot_surface();
                state.paint_boot_card();

                if let Err(fatal) = state
                    .boot
                    .start_boot((size.width.max(1), size.height.max(1)), scale)
                {
                    eprintln!("error: {fatal}");
                    state.drop_boot_surface();
                    self.phase = AppPhase::Failed(fatal);
                    event_loop.exit();
                    return;
                }

                // Fast path: if the runtime already finished immediately (e.g.
                // synchronous/in-memory tests), hand off right away.
                let _ = self.try_handoff(event_loop);
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        match &mut self.phase {
            AppPhase::Running(runner) => runner.window_event(event_loop, id, event),
            AppPhase::Failed(_) => {}
            AppPhase::Booting(state) => match event {
                WindowEvent::CloseRequested => {
                    state.drop_boot_surface();
                    event_loop.exit();
                }
                WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                    if let Some(window) = &state.window {
                        state.config.fullscreen = window.fullscreen().is_some();
                    }
                    state.paint_boot_card();
                }
                WindowEvent::RedrawRequested => {
                    state.paint_boot_card();
                }
                WindowEvent::DroppedFile(path) => {
                    state.pending_drop = Some(path);
                }
                WindowEvent::ModifiersChanged(modifiers) => {
                    state.modifiers = modifiers.state();
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    let logical_key = event.key_without_modifiers();
                    let KeyEvent {
                        state: ks, repeat, ..
                    } = event;
                    if ks == ElementState::Pressed && !repeat {
                        let key_name = match &logical_key {
                            Key::Named(named) => Some(format!("{named:?}")),
                            Key::Character(text) => Some(text.to_string()),
                            _ => None,
                        };
                        let is_f11 = matches!(key_name.as_deref(), Some("F11"))
                            && !state.modifiers.shift_key()
                            && !state.modifiers.control_key()
                            && !state.modifiers.alt_key()
                            && !state.modifiers.super_key();
                        let is_alt_enter = matches!(key_name.as_deref(), Some("Enter"))
                            && state.modifiers.alt_key()
                            && !state.modifiers.control_key()
                            && !state.modifiers.super_key();
                        if is_f11 || is_alt_enter {
                            state.config.fullscreen = !state.config.fullscreen;
                            if let Some(window) = &state.window {
                                let mode = state
                                    .config
                                    .fullscreen
                                    .then(|| Fullscreen::Borderless(window.current_monitor()));
                                window.set_fullscreen(mode);
                            }
                            state.paint_boot_card();
                        }
                    }
                }
                _ => {}
            },
        }
    }

    fn device_event(&mut self, event_loop: &ActiveEventLoop, id: DeviceId, event: DeviceEvent) {
        if let AppPhase::Running(runner) = &mut self.phase {
            runner.device_event(event_loop, id, event);
        }
    }

    fn exiting(&mut self, event_loop: &ActiveEventLoop) {
        match &mut self.phase {
            AppPhase::Running(runner) => runner.exiting(event_loop),
            AppPhase::Booting(state) => state.drop_boot_surface(),
            AppPhase::Failed(_) => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        match &mut self.phase {
            AppPhase::Running(runner) => runner.about_to_wait(event_loop),
            AppPhase::Failed(_) => {}
            AppPhase::Booting(_) => {
                if self.try_handoff(event_loop) {
                    if let AppPhase::Running(runner) = &mut self.phase {
                        runner.about_to_wait(event_loop);
                    }
                    return;
                }
                event_loop.set_control_flow(ControlFlow::WaitUntil(
                    Instant::now() + Duration::from_millis(12),
                ));
            }
        }
    }
}

impl<H: WindowHooks> WindowRunner<H> {
    /// Opens the native window immediately, displays [`BootHooks::boot_card`]
    /// while background runtime/GPU initialization completes, and seamlessly
    /// hands off to the live [`WindowRunner`] on the same OS window.
    pub fn run_booting<B: BootHooks<H>>(config: WindowConfig, boot: B) -> Result<(), String> {
        let event_loop =
            EventLoop::new().map_err(|error| format!("cannot start the event loop: {error}"))?;
        event_loop.set_control_flow(ControlFlow::WaitUntil(
            Instant::now() + Duration::from_millis(12),
        ));
        let mut app = BootApp {
            phase: AppPhase::Booting(BootState {
                config,
                boot,
                window: None,
                #[cfg(feature = "software-blit")]
                surface: None,
                modifiers: ModifiersState::empty(),
                pending_drop: None,
            }),
        };
        event_loop
            .run_app(&mut app)
            .map_err(|error| error.to_string())?;
        match app.phase {
            AppPhase::Running(runner) => match runner.fatal_error {
                Some(fatal) => Err(fatal),
                None => Ok(()),
            },
            AppPhase::Failed(fatal) => Err(fatal),
            AppPhase::Booting(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "software-blit")]
    #[test]
    fn boot_card_paints_cleanly_across_window_sizes() {
        let card = StageCard {
            badge: "native · starting".to_owned(),
            title: Some("megacity".to_owned()),
            progress: Some(0.06),
            failed: false,
            detail: "waking graphics device...".to_owned(),
        };
        for (w, h, scale) in [(1u32, 1u32, 1u32), (320, 180, 1), (960, 540, 2)] {
            let mut buf = vec![0x00FF_00FFu32; (w * h) as usize];
            paint_card_into(&card, scale, w, h, &mut buf);
            assert!(
                !buf.contains(&0x00FF_00FF),
                "boot paint clears entire framebuffer on {w}x{h}"
            );
            if w >= 960 {
                assert_eq!(buf[0], 0, "outer background clears to Obsidian black");
            }
            if w >= 320 {
                assert!(
                    buf.contains(&0x00FF_B000),
                    "Living Seed Solar-Gold emblem/badge renders into boot frame"
                );
            }
        }
    }

    #[test]
    fn software_boot_paint_policy_matches_platform_surface_contract() {
        #[cfg(target_os = "macos")]
        assert!(!can_boot_paint_software());
        #[cfg(all(feature = "software-blit", target_os = "windows"))]
        assert!(can_boot_paint_software());
    }
}
