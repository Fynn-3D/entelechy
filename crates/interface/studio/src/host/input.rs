//! Studio pointer, button, wheel, IME, and keyboard shortcut routing shared
//! by Native Player and WebAssembly hosts.

use super::*;

impl StudioHost {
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
                self.sync_cursor_hint();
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
}
