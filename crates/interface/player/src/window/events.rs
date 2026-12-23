//! `winit::application::ApplicationHandler` event loop and input routing.

use std::sync::Arc;
use std::time::{Duration, Instant};

use entelechy_session::play;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, Ime, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::keyboard::{Key, ModifiersState};
use winit::platform::modifier_supplement::KeyEventExtModifierSupplement;
use winit::window::{Window, WindowId};

#[cfg(feature = "studio")]
use super::SystemClipboard;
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
        let attributes = Window::default_attributes()
            .with_title(self.hooks.initial_title())
            .with_inner_size(LogicalSize::new(logical_width, logical_height));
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
                #[cfg(feature = "studio")]
                if self.studio_active()
                    && self.held.is_none()
                    && !self.studio.cmd.is_open()
                    && self.pen_drag.is_none()
                {
                    let rev_before = self.studio.inspector.revision();
                    let action = self.studio.inspector.on_cursor_moved(
                        position.x,
                        position.y,
                        self.modifiers.shift_key(),
                        &mut self.session,
                    );
                    self.sync_inspector_cursor();
                    if action == crate::inspector::InspectorAction::Consumed
                        && self.studio.inspector.revision() == rev_before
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
                    && !self.studio.cmd_open(self.play.is_standalone())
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
                    self.studio.cancel_drags();
                    self.frozen_resize_dims = None;
                    self.swallowed_button = None;
                    self.let_go();
                    self.play.release_all();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let held = state == ElementState::Pressed;
                #[cfg(feature = "studio")]
                if held && self.studio_active() && self.studio.cmd.is_open() {
                    self.studio.cmd.close();
                    self.play.wake();
                    return;
                }
                if !held && button == MouseButton::Left && self.pen_drag.take().is_some() {
                    let _ = self.play.pen_end();
                    return;
                }
                #[cfg(feature = "studio")]
                if self.studio_active() && self.held.is_none() && self.pen_drag.is_none() {
                    let proto = self.hooks.protocol_status();
                    let was_resizing = self.studio.inspector.is_resizing_dock();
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
                    let action = self.studio.inspector.on_mouse_button(
                        self.cursor.0,
                        self.cursor.1,
                        held,
                        insp_btn,
                        &mut self.session,
                        &proto,
                    );
                    if self.studio.inspector.is_resizing_dock() {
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
                                self.studio_toast("pen: undone latest stroke", false);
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
                if !self.studio.cmd_open(self.play.is_standalone()) {
                    let (x, y) = match delta {
                        MouseScrollDelta::LineDelta(x, y) => (x, y),
                        MouseScrollDelta::PixelDelta(p) => (p.x as f32 / 40.0, p.y as f32 / 40.0),
                    };
                    #[cfg(feature = "studio")]
                    if self.studio_active() && self.held.is_none() {
                        let action = self.studio.inspector.on_wheel(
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
                #[cfg(feature = "studio")]
                if self.studio_active() {
                    if self.studio.cmd.is_open() {
                        self.studio.cmd.insert_text(&text);
                        self.play.wake();
                        return;
                    } else if self.studio.inspector.insert_ime_text(&text) {
                        self.request_ui_redraw();
                        return;
                    }
                }
                if !self.play.pen_active() {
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

                // Mount or unmount the entire Studio UI layer (`Shift+F12`),
                // switching cleanly between pure minimal Player and Studio workbench.
                #[cfg(feature = "studio")]
                if !self.play.is_standalone()
                    && down
                    && !repeat
                    && self.modifiers.shift_key()
                    && key_name.as_deref() == Some("F12")
                {
                    let next = !self.studio.mounted;
                    self.set_studio_mounted(next);
                    if next {
                        self.swallowed_button = None;
                        self.let_go();
                        self.play.release_all();
                    }
                    return;
                }

                // Toggle collapsible Studio Inspector drawer (`F12` or `Cmd/Ctrl+\`).
                #[cfg(feature = "studio")]
                {
                    let is_inspector_toggle = self.studio_active()
                        && down
                        && !repeat
                        && key_name
                            .as_deref()
                            .is_some_and(|n| n == "F12" || (shortcut && n == "\\"));
                    if is_inspector_toggle {
                        if !self.studio.inspector.is_open() {
                            self.swallowed_button = None;
                            self.let_go();
                            self.play.release_all();
                        }
                        self.studio.inspector.toggle();
                        self.request_ui_redraw();
                        return;
                    }

                    // Unified `F10`: open/toggle the upgraded `DEBUG` tab inside the Inspector
                    // (replacing the legacy top-left F10 text HUD).
                    let is_debug_toggle = self.studio_active()
                        && down
                        && !repeat
                        && key_name.as_deref() == Some("F10");
                    if is_debug_toggle {
                        if !self.studio.inspector.is_open() {
                            self.swallowed_button = None;
                            self.let_go();
                            self.play.release_all();
                        }
                        self.studio
                            .inspector
                            .toggle_tab(crate::inspector::InspectorTab::Debug);
                        self.request_ui_redraw();
                        return;
                    }

                    // Unified `F1` / `Cmd/Ctrl+K` / `Cmd/Ctrl+P`: open/toggle the persistent `CMD`
                    // tab inside the Inspector with keyboard focused (replacing the separate F1 modal).
                    let is_cmd_toggle = self.studio_active()
                        && down
                        && !repeat
                        && key_name.as_deref().is_some_and(|n| {
                            n == "F1"
                                || (shortcut
                                    && (n.eq_ignore_ascii_case("k") || n.eq_ignore_ascii_case("p")))
                        });
                    if is_cmd_toggle {
                        if self.studio.cmd.is_open() {
                            self.studio.cmd.close();
                        }
                        if !self.studio.inspector.is_open() {
                            self.swallowed_button = None;
                            self.let_go();
                            self.play.release_all();
                        }
                        self.studio
                            .inspector
                            .toggle_tab(crate::inspector::InspectorTab::Session);
                        self.request_ui_redraw();
                        return;
                    }

                    // Unified `Ctrl/Cmd+F`: open & focus the contextual Studio Search bar
                    // across CAPSULE, GRAPH, DEBUG, and SESSION without stealing plain `F`.
                    let is_studio_find = self.studio_active()
                        && down
                        && !repeat
                        && shortcut
                        && key_name
                            .as_deref()
                            .is_some_and(|n| n.eq_ignore_ascii_case("f"));
                    if is_studio_find {
                        if self.studio.cmd.is_open() {
                            self.studio.cmd.close();
                        }
                        if !self.studio.inspector.is_open() {
                            self.swallowed_button = None;
                            self.let_go();
                            self.play.release_all();
                        }
                        self.studio.inspector.open_search();
                        self.request_ui_redraw();
                        return;
                    }

                    // While Command Palette is open, isolate all keyboard input exclusively to it.
                    if self.studio_active() && self.studio.cmd.is_open() {
                        if !down {
                            return;
                        }
                        let name = key_name.as_deref().unwrap_or("");
                        match name {
                            "Escape" => {
                                self.studio.cmd.close();
                                self.play.wake();
                            }
                            "Enter" => {
                                let outcome =
                                    self.studio.cmd.submit(&mut self.session, &mut self.play);
                                self.execute_command_outcome(outcome, false, event_loop);
                            }
                            "Tab" => {
                                self.studio.cmd.complete(&self.session);
                                self.play.wake();
                            }
                            "Backspace" => {
                                self.studio.cmd.backspace();
                                self.play.wake();
                            }
                            "Delete" => {
                                self.studio.cmd.delete();
                                self.play.wake();
                            }
                            "ArrowLeft" => {
                                self.studio.cmd.move_left();
                                self.play.wake();
                            }
                            "ArrowRight" => {
                                self.studio.cmd.move_right();
                                self.play.wake();
                            }
                            "Home" => {
                                self.studio.cmd.move_home();
                                self.play.wake();
                            }
                            "End" => {
                                self.studio.cmd.move_end();
                                self.play.wake();
                            }
                            "ArrowUp" => {
                                self.studio.cmd.move_up(&self.session);
                                self.play.wake();
                            }
                            "ArrowDown" => {
                                self.studio.cmd.move_down(&self.session);
                                self.play.wake();
                            }
                            _ if shortcut && name.eq_ignore_ascii_case("u") => {
                                self.studio.cmd.clear_input();
                                self.play.wake();
                            }
                            _ if !shortcut && !self.composing => {
                                if let Some(typed) = &text {
                                    self.studio.cmd.insert_text(typed);
                                    self.play.wake();
                                }
                            }
                            _ => {}
                        }
                        return;
                    }

                    // While the Inspector owns keyboard focus (CMD console or inline param editor),
                    // route keystrokes exclusively to it so nothing leaks into the running scene.
                    if self.studio_active() && self.studio.inspector.wants_keyboard() {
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
                        let host = &mut self.studio.host;
                        let action = host.inspector.on_key_ext(
                            name,
                            typed,
                            shortcut,
                            self.modifiers.shift_key(),
                            &mut self.session,
                            &host.cmd,
                            paste,
                        );
                        let _ = self.handle_inspector_action(action, event_loop);
                        return;
                    }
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
                        self.studio_toast(msg, false);
                    } else {
                        let on = self.play.toggle_pen();
                        self.pen_drag = None;
                        if on {
                            self.swallowed_button = None;
                            self.let_go();
                            self.play.release_all();
                            self.studio_toast(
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
                            self.studio_toast(msg, false);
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
                                    self.studio_toast(msg, false);
                                    self.play.wake();
                                }
                                "Backspace" | "Delete" => {
                                    let u = self.active_universe_name();
                                    let n = self.play.pen_clear(u.as_deref());
                                    self.pen_drag = None;
                                    self.studio_toast(format!("pen: cleared {n} stroke(s)"), false);
                                    self.play.wake();
                                }
                                _ if text.as_deref() == Some("@") => {
                                    if self.pen_drag.take().is_some() {
                                        let _ = self.play.pen_end();
                                    }
                                    self.play.set_pen_active(false);
                                    #[cfg(feature = "studio")]
                                    if self.studio_active() {
                                        self.studio.inspector.focus_session_mention("@agent ");
                                    }
                                    self.request_ui_redraw();
                                }
                                _ if name.eq_ignore_ascii_case("z") => {
                                    let u = self.active_universe_name();
                                    if self.play.pen_undo(u.as_deref()) {
                                        self.studio_toast("pen: undone latest stroke", false);
                                        self.play.wake();
                                    }
                                }
                                _ if name.eq_ignore_ascii_case("x") => {
                                    let u = self.active_universe_name();
                                    let n = self.play.pen_clear(u.as_deref());
                                    self.pen_drag = None;
                                    self.studio_toast(format!("pen: cleared {n} stroke(s)"), false);
                                    self.play.wake();
                                }
                                _ if name.eq_ignore_ascii_case("c") => {
                                    let col = self.play.cycle_pen_color();
                                    self.studio_toast(
                                        format!("pen color: {}", col.as_str()),
                                        false,
                                    );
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
                                    self.studio_toast(
                                        format!("pen color: {}", col.as_str()),
                                        false,
                                    );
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
                            self.studio_toast(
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
                            self.studio_toast(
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
        if self.play.resting() && !has_pad && !self.studio.cmd_open(self.play.is_standalone()) {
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
            if self.studio.wants_graph_animation(self.play.is_standalone()) && !self.play.paused() {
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
            if self.studio.tick_toast(self.play.is_standalone())
                || self.studio.has_active_flash(self.play.is_standalone())
            {
                if self.studio.has_active_flash(self.play.is_standalone()) {
                    self.pace_resting_redraw(event_loop, Duration::from_millis(100));
                } else {
                    self.next_resting_redraw = None;
                    event_loop.set_control_flow(ControlFlow::WaitUntil(
                        Instant::now() + Duration::from_millis(100),
                    ));
                }
                return;
            }
            if self.studio.clear_stale_cmd_overlay() {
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
