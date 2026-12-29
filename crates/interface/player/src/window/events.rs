//! Minimal native `winit::application::ApplicationHandler` shell forwarding
//! window, keyboard, pointer, gamepad, drag-and-drop, and Multiverse Stage
//! events directly into [`entelechy_stage::Play`] and [`WindowHooks`].

use std::sync::Arc;
use std::time::{Duration, Instant};

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, Ime, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::keyboard::{Key, ModifiersState};
use winit::platform::modifier_supplement::KeyEventExtModifierSupplement;
use winit::window::{Fullscreen, Window, WindowId};

use super::{DEFAULT_WINDOW, PointerMode, WindowHooks, WindowRunner};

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
        let mut attributes = Window::default_attributes()
            .with_title(self.hooks.initial_title())
            .with_inner_size(LogicalSize::new(logical_width, logical_height));
        if self.fullscreen_requested {
            attributes = attributes.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                let msg = format!("cannot create a window: {error}");
                eprintln!("{msg}");
                self.fatal_error = Some(msg);
                event_loop.exit();
                return;
            }
        };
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
                        return;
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
                if self.held.is_none() && self.pointer_mode != PointerMode::Lock {
                    self.play.pointer(position.x as f32, position.y as f32);
                }
            }
            WindowEvent::Focused(focused) => {
                self.play.focused(focused);
                if !focused {
                    self.swallowed_button = None;
                    self.let_go();
                    self.play.release_all();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let held = state == ElementState::Pressed;
                if held
                    && button == MouseButton::Left
                    && self.held.is_none()
                    && self.session.stage_is_active()
                    && self.cursor.0.is_finite()
                    && self.cursor.1.is_finite()
                    && self.cursor.0 >= 0.0
                    && self.cursor.1 >= 0.0
                {
                    let (cx, cy) = (self.cursor.0 as u32, self.cursor.1 as u32);
                    if let Some(idx) = self.stage_cells.iter().position(|c| {
                        cx >= c.x
                            && cy >= c.y
                            && cx < c.x.saturating_add(c.width)
                            && cy < c.y.saturating_add(c.height)
                    }) && idx != self.session.stage_focused_index()
                        && self.session.stage_focus_index(idx).is_ok()
                    {
                        self.stop_sound_worker();
                        self.update_title();
                        self.play.wake();
                        return;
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
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x, y),
                    MouseScrollDelta::PixelDelta(p) => (p.x as f32 / 40.0, p.y as f32 / 40.0),
                };
                self.play.wheel(x, y);
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
                let m = self.modifiers;
                self.play
                    .modifiers(m.shift_key(), m.control_key(), m.alt_key(), m.super_key());
            }
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(window) = &self.window {
                    self.fullscreen_requested = window.fullscreen().is_some();
                }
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
                self.play.typed(&text);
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

                // Native borderless fullscreen toggle (`F11` or `Alt+Enter`).
                if down && !repeat && !self.composing {
                    let is_f11 = matches!(key_name.as_deref(), Some("F11"))
                        && !self.modifiers.shift_key()
                        && !self.modifiers.control_key()
                        && !self.modifiers.alt_key()
                        && !self.modifiers.super_key();
                    let is_alt_enter = matches!(key_name.as_deref(), Some("Enter"))
                        && self.modifiers.alt_key()
                        && !self.modifiers.control_key()
                        && !self.modifiers.super_key();
                    if is_f11 || is_alt_enter {
                        let _ = self.toggle_fullscreen();
                        return;
                    }
                }

                // Minimal Multiverse Stage hotkeys (`F2`, `F3`, `Ctrl/Cmd+1..9`, `PageUp`/`PageDown`).
                if down && !repeat && !self.composing && self.session.stage_tile_count() >= 2 {
                    match key_name.as_deref() {
                        Some("F2") if !shortcut && !self.modifiers.alt_key() => {
                            let _ = self.session.stage_toggle_enabled();
                            self.stop_sound_worker();
                            self.update_title();
                            self.play.wake();
                            return;
                        }
                        Some("F3")
                            if !shortcut
                                && !self.modifiers.alt_key()
                                && self.session.stage_is_active() =>
                        {
                            let _ = self.session.stage_toggle_background();
                            self.update_title();
                            self.play.wake();
                            return;
                        }
                        Some("PageUp") => {
                            let _ = self.session.stage_page_prev();
                            self.stop_sound_worker();
                            self.update_title();
                            self.play.wake();
                            return;
                        }
                        Some("PageDown") => {
                            let _ = self.session.stage_page_next();
                            self.stop_sound_worker();
                            self.update_title();
                            self.play.wake();
                            return;
                        }
                        Some("[") if shortcut => {
                            let _ = self.session.stage_page_prev();
                            self.stop_sound_worker();
                            self.update_title();
                            self.play.wake();
                            return;
                        }
                        Some("]") if shortcut => {
                            let _ = self.session.stage_page_next();
                            self.stop_sound_worker();
                            self.update_title();
                            self.play.wake();
                            return;
                        }
                        Some(d) if shortcut && d.len() == 1 => {
                            if let Some(digit) = d.chars().next().and_then(|c| c.to_digit(10))
                                && (1..=9).contains(&digit)
                                && self.session.stage_focus_index((digit - 1) as usize).is_ok()
                            {
                                self.stop_sound_worker();
                                self.update_title();
                                self.play.wake();
                                return;
                            }
                        }
                        _ => {}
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
        // Sleep cleanly when minimized on Windows (`0x0`) instead of spinning
        // `ControlFlow::Poll` while `frame()` early-returns `None`.
        if self.is_minimized()
            && !self.hooks.has_deferred()
            && !self.play.replaying()
            && self.audio.is_none()
            && self.starting_audio.is_none()
        {
            self.next_resting_redraw = None;
            let sleep_ms = if self.hooks.is_serving() { 16 } else { 250 };
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + Duration::from_millis(sleep_ms),
            ));
            return;
        }
        if self.play.resting() && !self.hooks.has_deferred() && !has_pad {
            if self.starting_audio.is_some() {
                self.pace_resting_redraw(event_loop, Duration::from_millis(16));
                return;
            }
            let now_s = self.play.now();
            if self.play.attention().mark(now_s).is_some() {
                self.pace_resting_redraw(event_loop, Duration::from_millis(16));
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
