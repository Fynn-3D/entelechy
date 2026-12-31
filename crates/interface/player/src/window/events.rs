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
use winit::window::{Fullscreen, Theme, Window, WindowId};

use super::{DEFAULT_WINDOW, PointerMode, PointerOwner, WindowHooks, WindowRunner};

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
            .with_inner_size(LogicalSize::new(logical_width, logical_height))
            .with_theme(Some(Theme::Dark));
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
        if !self.attach_window(window, event_loop) {
            return;
        }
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
                let (x, y) = (position.x as f32, position.y as f32);
                if self.hooks.shell_active() {
                    if self.pointer_owner != Some(PointerOwner::Target) {
                        self.hooks.shell_pointer(x, y);
                    }
                    let route = self.hooks.shell_route();
                    if self.held.is_none()
                        && self.pointer_mode != PointerMode::Lock
                        && (!route.capture_pointer
                            || self.pointer_owner == Some(PointerOwner::Target))
                    {
                        self.play.pointer(x, y);
                    }
                } else if self.held.is_none() && self.pointer_mode != PointerMode::Lock {
                    self.play.pointer(x, y);
                }
            }
            WindowEvent::Focused(focused) => {
                self.play.focused(focused);
                if !focused {
                    self.swallowed_button = None;
                    self.pointer_owner = None;
                    self.buttons_down = 0;
                    self.let_go();
                    self.play.release_all();
                    self.hooks.shell_release_all();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let held = state == ElementState::Pressed;
                let which = match button {
                    MouseButton::Left => Some(0u8),
                    MouseButton::Right => Some(1u8),
                    MouseButton::Middle => Some(2u8),
                    _ => None,
                };
                if self.hooks.shell_active() && !self.session.stage_is_active() {
                    let route = self.hooks.shell_route();
                    if held {
                        if self.buttons_down == 0 {
                            self.pointer_owner = Some(if route.capture_pointer {
                                PointerOwner::Shell
                            } else {
                                PointerOwner::Target
                            });
                        }
                        if let Some(bit) = which {
                            self.buttons_down |= 1 << bit;
                        }
                    } else if let Some(bit) = which {
                        self.buttons_down &= !(1 << bit);
                    }
                    let owner = self.pointer_owner.unwrap_or(if route.capture_pointer {
                        PointerOwner::Shell
                    } else {
                        PointerOwner::Target
                    });
                    if self.buttons_down == 0 {
                        self.pointer_owner = None;
                    }
                    if owner == PointerOwner::Shell {
                        if let Some(b) = which {
                            self.hooks.shell_button(b, held);
                        }
                        if !held && let Some(b) = which {
                            // Never leave target world stuck with a held button.
                            self.play.button(b, false);
                        }
                        return;
                    }
                }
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
                if let Some(b) = which {
                    self.play.button(b, held);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x, y),
                    MouseScrollDelta::PixelDelta(p) => (p.x as f32 / 40.0, p.y as f32 / 40.0),
                };
                if self.hooks.shell_active() {
                    let route = self.hooks.shell_route();
                    if route.capture_pointer {
                        self.hooks.shell_wheel(x, y);
                        return;
                    }
                }
                self.play.wheel(x, y);
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
                let m = self.modifiers;
                self.play
                    .modifiers(m.shift_key(), m.control_key(), m.alt_key(), m.super_key());
                self.hooks.shell_modifiers(
                    m.shift_key(),
                    m.control_key(),
                    m.alt_key(),
                    m.super_key(),
                );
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
                } else if self.hooks.take_shell_swapped() {
                    self.after_shell_swap();
                } else {
                    self.say();
                }
            }
            WindowEvent::Ime(Ime::Preedit(text, _)) => self.composing = !text.is_empty(),
            WindowEvent::Ime(Ime::Commit(text)) => {
                self.composing = false;
                if self.hooks.shell_active() && self.hooks.shell_route().capture_keyboard {
                    self.hooks.shell_typed(&text);
                } else {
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
                    let is_f12 = matches!(key_name.as_deref(), Some("F12"))
                        && !self.modifiers.shift_key()
                        && !self.modifiers.control_key()
                        && !self.modifiers.alt_key()
                        && !self.modifiers.super_key();
                    if is_f12 && let Some(active) = self.hooks.shell_toggle() {
                        if !active && !self.hooks.is_serving() {
                            self.play.set_always_clocked(&mut self.session, false);
                        }
                        self.pointer_owner = None;
                        self.buttons_down = 0;
                        self.play.release_all();
                        self.hooks.shell_release_all();
                        self.sync_shell_cursor();
                        self.play.wake();
                        self.update_title();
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
                            } else if self.hooks.take_shell_swapped() {
                                self.after_shell_swap();
                            } else {
                                self.say();
                            }
                        }
                    }
                    return;
                }
                let shell_global_shortcut = self.hooks.shell_active()
                    && shortcut
                    && !self.modifiers.alt_key()
                    && matches!(
                        key_name.as_deref(),
                        Some("z" | "Z" | "y" | "Y" | "s" | "S" | "p" | "P")
                    );
                let shell_captures_kb = (self.hooks.shell_active()
                    && self.hooks.shell_route().capture_keyboard)
                    || shell_global_shortcut;
                if down
                    && !self.composing
                    && !shortcut
                    && let Some(text) = &text
                {
                    if shell_captures_kb {
                        self.hooks.shell_typed(text);
                    } else {
                        self.play.typed(text);
                    }
                }
                if repeat {
                    return;
                }
                let Some(name) = key_name else {
                    return;
                };
                if shell_captures_kb {
                    self.hooks.shell_key(&name, down);
                    if !down {
                        self.play.key(&mut self.session, &name, false);
                    }
                    return;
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
        if event_loop.exiting() {
            return;
        }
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
        if self.play.resting()
            && !self.hooks.shell_needs_frame()
            && !self.hooks.has_deferred()
            && !has_pad
        {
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
