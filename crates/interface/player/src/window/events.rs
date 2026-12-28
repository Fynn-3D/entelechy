//! Thin `winit::application::ApplicationHandler` shell delegating all Studio,
//! Atom Pen, Command Palette, Inspector, and Multiverse Stage input routing to
//! the unified [`entelechy_studio::host::StudioHost`].

use std::sync::Arc;
use std::time::{Duration, Instant};

use entelechy_stage as play;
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
#[cfg(feature = "studio")]
use super::{SystemClipboard, clock};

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
        self.studio.set_fullscreen(window.fullscreen().is_some());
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
            WindowEvent::CursorEntered { .. } => {
                self.cursor_in_window = true;
            }
            WindowEvent::CursorLeft { .. } => {
                self.cursor_in_window = false;
                self.studio.on_cursor_left(&mut self.play);
                self.sync_inspector_cursor();
            }
            WindowEvent::CursorMoved { position, .. } => {
                // On Windows, `SetCapture` keeps delivering `CursorMoved` with
                // negative or out-of-bounds coordinates while dragging outside
                // the client area (e.g. over the titlebar or taskbar); derive
                // `cursor_in_window` from actual client bounds so out-of-window
                // `DeviceEvent::Button(Released)` recovery is never suppressed.
                self.cursor_in_window = self.window.as_ref().is_some_and(|w| {
                    let sz = w.inner_size();
                    position.x >= 0.0
                        && position.y >= 0.0
                        && position.x < f64::from(sz.width)
                        && position.y < f64::from(sz.height)
                });
                self.cursor = (position.x, position.y);
                #[cfg(feature = "studio")]
                if self.held.is_none() {
                    let rev_before = self.studio.inspector.revision();
                    let action = self.studio.host.handle_pointer(
                        position.x as f32,
                        position.y as f32,
                        self.play.is_standalone(),
                        &mut self.session,
                        &mut self.play,
                    );
                    self.sync_inspector_cursor();
                    if let Some(action) = action
                        && action != crate::inspector::InspectorAction::PassThrough
                    {
                        if action == crate::inspector::InspectorAction::Consumed
                            && self.studio.inspector.revision() == rev_before
                            && !self.studio.host.is_pen_dragging()
                        {
                            return;
                        }
                        if self.handle_inspector_action(action, event_loop) {
                            return;
                        }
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
                    self.studio.on_release(&mut self.play);
                    self.sync_inspector_cursor();
                    self.swallowed_button = None;
                    self.let_go();
                    self.play.release_all();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let held = state == ElementState::Pressed;
                #[cfg(feature = "studio")]
                if self.held.is_none()
                    && let Some(which) = match button {
                        MouseButton::Left => Some(0u8),
                        MouseButton::Right => Some(1u8),
                        MouseButton::Middle => Some(2u8),
                        _ => None,
                    }
                {
                    let (win_w, win_h, spx) = self.window.as_ref().map_or((1, 1, 1), |w| {
                        let s = w.inner_size();
                        (
                            s.width.max(1),
                            s.height.max(1),
                            w.scale_factor().round().max(1.0) as u32,
                        )
                    });
                    let proto = self.hooks.protocol_status();
                    let res = self.studio.host.handle_button(
                        which,
                        held,
                        self.play.is_standalone(),
                        win_w,
                        win_h,
                        spx,
                        self.last_size,
                        clock(),
                        &proto,
                        &mut self.session,
                        &mut self.play,
                    );
                    self.sync_inspector_cursor();
                    match res {
                        entelechy_studio::host::StudioButtonResult::PassThrough => {}
                        entelechy_studio::host::StudioButtonResult::Inspector(action) => {
                            let _ = self.handle_inspector_action(action, event_loop);
                            return;
                        }
                        entelechy_studio::host::StudioButtonResult::PenFocusedStage
                        | entelechy_studio::host::StudioButtonResult::StageFocused(_)
                        | entelechy_studio::host::StudioButtonResult::StageToggledZoom(_) => {
                            self.stop_sound_worker();
                            self.update_title();
                            self.request_ui_redraw();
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
                let (x, y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (x, y),
                    MouseScrollDelta::PixelDelta(p) => (p.x as f32 / 40.0, p.y as f32 / 40.0),
                };
                #[cfg(feature = "studio")]
                if self.held.is_none()
                    && let Some(action) = self.studio.host.handle_wheel(
                        y,
                        self.play.is_standalone(),
                        &mut self.session,
                        &self.play,
                    )
                {
                    self.sync_inspector_cursor();
                    if self.handle_inspector_action(action, event_loop) {
                        return;
                    }
                }
                if !self.play.pen_active() {
                    self.play.wheel(x, y);
                }
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
                let m = self.modifiers;
                self.studio.set_modifiers(
                    m.shift_key(),
                    m.control_key(),
                    m.alt_key(),
                    m.super_key(),
                );
                self.play
                    .modifiers(m.shift_key(), m.control_key(), m.alt_key(), m.super_key());
                self.sync_inspector_cursor();
            }
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(window) = &self.window {
                    let fs = window.fullscreen().is_some();
                    self.fullscreen_requested = fs;
                    self.studio.set_fullscreen(fs);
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
                #[cfg(feature = "studio")]
                if self.studio.host.handle_typed_ime(
                    &text,
                    self.play.is_standalone(),
                    &mut self.play,
                ) {
                    self.request_ui_redraw();
                    return;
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

                // Native borderless fullscreen toggle (`F11` or `Alt+Enter`),
                // available in both integrated Studio and `--minimal` / standalone modes.
                if down && !repeat && !self.composing {
                    let is_f11 = matches!(key_name.as_deref(), Some("F11"))
                        && !self.modifiers.shift_key()
                        && !self.modifiers.control_key()
                        && !self.modifiers.alt_key()
                        && !self.modifiers.super_key();
                    let is_alt_enter = matches!(key_name.as_deref(), Some("Enter"))
                        && self.modifiers.alt_key()
                        && !self.modifiers.control_key()
                        && !self.modifiers.super_key()
                        && !self.studio.wants_text_input(self.play.is_standalone());
                    if is_f11 || is_alt_enter {
                        let fs = self.toggle_fullscreen();
                        self.studio.show_toast(
                            self.play.is_standalone(),
                            if fs {
                                "player: fullscreen (f11 to exit)"
                            } else {
                                "player: windowed"
                            },
                            false,
                        );
                        return;
                    }
                }

                #[cfg(feature = "studio")]
                {
                    let name = key_name.as_deref().unwrap_or("");
                    let paste = if down
                        && shortcut
                        && name.eq_ignore_ascii_case("v")
                        && self.studio_active()
                        && self.studio.inspector.wants_keyboard()
                    {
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
                    let res = self.studio.host.handle_key_ext(
                        name,
                        typed,
                        down,
                        repeat,
                        self.modifiers.shift_key(),
                        self.modifiers.control_key(),
                        self.modifiers.alt_key(),
                        self.modifiers.super_key(),
                        paste,
                        self.play.is_standalone(),
                        &mut self.session,
                        &mut self.play,
                    );
                    match res {
                        entelechy_studio::host::StudioKeyResult::PassThrough => {}
                        entelechy_studio::host::StudioKeyResult::MountedChanged(next) => {
                            if next {
                                self.swallowed_button = None;
                                self.let_go();
                            }
                            self.sync_inspector_cursor();
                            self.request_ui_redraw();
                            return;
                        }
                        entelechy_studio::host::StudioKeyResult::Consumed { release_pointer } => {
                            if release_pointer {
                                self.swallowed_button = None;
                                self.let_go();
                            }
                            self.sync_inspector_cursor();
                            self.request_ui_redraw();
                            return;
                        }
                        entelechy_studio::host::StudioKeyResult::StageChanged { stop_audio } => {
                            if stop_audio {
                                self.stop_sound_worker();
                            }
                            self.sync_inspector_cursor();
                            self.update_title();
                            self.request_ui_redraw();
                            return;
                        }
                        entelechy_studio::host::StudioKeyResult::CommandOutcome {
                            outcome,
                            from_console,
                        } => {
                            self.execute_command_outcome(outcome, from_console, event_loop);
                            self.sync_inspector_cursor();
                            return;
                        }
                        entelechy_studio::host::StudioKeyResult::InspectorAction(action) => {
                            let _ = self.handle_inspector_action(action, event_loop);
                            self.sync_inspector_cursor();
                            return;
                        }
                    }
                }

                if (self.hooks.wants_folder() || self.hooks.wants_open_shortcut())
                    && opener
                    && matches!(&logical_key, Key::Character(c) if c.eq_ignore_ascii_case("o"))
                {
                    if down && !repeat {
                        self.modifiers = ModifiersState::empty();
                        self.studio.set_modifiers(false, false, false, false);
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

    fn device_event(&mut self, event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        // When a user drags a Studio bar/slider or scene camera out past the OS
        // window edge and releases outside, Windows may omit `WindowEvent::MouseInput`
        // while still delivering raw `DeviceEvent::Button(Released)`. Finish and
        // release held captures cleanly so neither Studio nor the scene ever sticks.
        #[cfg(feature = "studio")]
        if self.held.is_none()
            && !self.cursor_in_window
            && matches!(
                event,
                DeviceEvent::Button {
                    state: ElementState::Released,
                    ..
                }
            )
            && self.studio.host.has_any_pointer_capture()
        {
            let studio_held = self.studio.host.held_studio_buttons();
            let (win_w, win_h, spx) = self.window.as_ref().map_or((1, 1, 1), |w| {
                let s = w.inner_size();
                (
                    s.width.max(1),
                    s.height.max(1),
                    w.scale_factor().round().max(1.0) as u32,
                )
            });
            let proto = self.hooks.protocol_status();
            for which in 0..3u8 {
                if (studio_held & (1u8 << which)) != 0 {
                    let res = self.studio.host.handle_button(
                        which,
                        false,
                        self.play.is_standalone(),
                        win_w,
                        win_h,
                        spx,
                        self.last_size,
                        clock(),
                        &proto,
                        &mut self.session,
                        &mut self.play,
                    );
                    if let entelechy_studio::host::StudioButtonResult::Inspector(action) = res {
                        let _ = self.handle_inspector_action(action, event_loop);
                    }
                }
            }
            let scene_held = self.studio.host.take_scene_buttons();
            for which in 0..3u8 {
                if (scene_held & (1u8 << which)) != 0 {
                    self.play.button(which, false);
                }
            }
            self.sync_inspector_cursor();
            self.request_ui_redraw();
            return;
        }
        let _ = event_loop;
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
        if self.play.resting()
            && !self.hooks.has_deferred()
            && !has_pad
            && !self.studio.cmd_open(self.play.is_standalone())
        {
            if self.starting_audio.is_some() {
                self.pace_resting_redraw(event_loop, Duration::from_millis(16));
                return;
            }
            let now_s = self.play.now();
            let mark_alive = self.play.attention().mark(now_s).is_some();
            if mark_alive
                || self.studio.pen_has_mark_label()
                || self.studio.is_backdrop_gliding(self.play.is_standalone())
            {
                self.pace_resting_redraw(event_loop, Duration::from_millis(16));
                return;
            }
            if self.studio.wants_graph_animation(self.play.is_standalone()) && !self.play.paused() {
                self.pace_resting_redraw(event_loop, Duration::from_millis(40));
                return;
            }
            if self.studio.wants_seam_breathing(self.play.is_standalone()) && !self.play.paused() {
                self.pace_resting_redraw(event_loop, Duration::from_millis(66));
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
