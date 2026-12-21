//! Pointer, middle-mouse pan, wheel zoom, scrollbar drag, parameter scrub,
//! dock/resize drag, and keyboard/IME input handling for the Studio Inspector.

use std::time::{Duration, Instant};

use entelechy_kernel::Value;
use entelechy_session::Session;

use super::helpers::{
    backspace_at, current_param_value, delete_at, format_edit_value, ghost_suffix, insert_at,
    nudge_value, replace_component, scrub_value,
};
use super::{
    ConsoleLineKind, GraphDrag, HitTarget, Inspector, InspectorAction, InspectorDock,
    InspectorMouseButton, InspectorTab, MAX_CMD_HISTORY, PanelDrag, PanelResize, ParamInlineEdit,
    ProtocolStatus, Rect, ResizeEdge, ScrollKind, ScrollbarDrag, ScrubDrag, SplitterDrag,
};

impl Inspector {
    /// Handles pointer movement (updates hover feedback, panel drag/resize,
    /// graph pan/node drag, scrollbar drag, and parameter scrubs).
    pub fn on_cursor_moved(
        &mut self,
        px: f64,
        py: f64,
        shift: bool,
        session: &mut Session,
    ) -> InspectorAction {
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;

        if let Some(sp) = self.splitter_drag {
            let delta = if sp.wide {
                px - sp.start_px
            } else {
                py - sp.start_py
            };
            let span = sp.span_px.max(120.0);
            self.graph_split_ratio = (sp.start_ratio + (delta / span) as f32).clamp(0.22, 0.80);
            self.bump();
            return InspectorAction::Consumed;
        }

        if let Some(resize) = self.panel_resize {
            let s = self.layout.scale.max(1) as f64;
            let (win_w, win_h) = self.last_win;
            let win_w_l = (win_w as f64 / s).max(320.0) as f32;
            let win_h_l = (win_h as f64 / s).max(240.0) as f32;
            let dx = ((px - resize.start_px) / s) as f32;
            let dy = ((py - resize.start_py) / s) as f32;
            match resize.edge {
                ResizeEdge::Left => {
                    let max_w = (win_w_l * 0.65).max(240.0);
                    self.side_w_logical = (resize.start_w_logical - dx).clamp(240.0, max_w);
                }
                ResizeEdge::Right => {
                    let max_w = (win_w_l * 0.65).max(240.0);
                    self.side_w_logical = (resize.start_w_logical + dx).clamp(240.0, max_w);
                }
                ResizeEdge::Top => {
                    let max_h = (win_h_l * 0.72).max(180.0);
                    self.bottom_h_logical = Some((resize.start_h_logical - dy).clamp(180.0, max_h));
                }
                ResizeEdge::BottomRight => {
                    let max_w = (win_w_l - 16.0).max(280.0);
                    let max_h = (win_h_l - 16.0).max(200.0);
                    self.float_w_logical = (resize.start_w_logical + dx).clamp(280.0, max_w);
                    self.float_h_logical = (resize.start_h_logical + dy).clamp(200.0, max_h);
                }
            }
            self.bump();
            return InspectorAction::Consumed;
        }

        if let Some(mut drag) = self.panel_drag {
            let s = self.layout.scale.max(1) as f64;
            if !drag.moved {
                let d_logical = (px - drag.start_px).hypot(py - drag.start_py) / s;
                if d_logical >= 5.0 {
                    drag.moved = true;
                }
            }
            if drag.moved {
                let (win_w, win_h) = self.last_win;
                let fw_px =
                    (self.float_w_logical as f64 * s).min((win_w as f64 - 16.0 * s).max(200.0));
                let fh_px =
                    (self.float_h_logical as f64 * s).min((win_h as f64 - 16.0 * s).max(160.0));
                let max_x = (win_w as f64 - fw_px).max(0.0);
                let max_y = (win_h as f64 - fh_px).max(0.0);
                let nx = (px - drag.grab_offset_x).clamp(0.0, max_x);
                let ny = (py - drag.grab_offset_y).clamp(0.0, max_y);
                self.float_pos_logical = Some(((nx / s) as f32, (ny / s) as f32));

                let snap_margin = 44.0 * s;
                drag.snap_preview = if px <= snap_margin {
                    Some(InspectorDock::Left)
                } else if px >= (win_w as f64 - snap_margin).max(snap_margin) {
                    Some(InspectorDock::Right)
                } else if py >= (win_h as f64 - snap_margin).max(snap_margin) {
                    Some(InspectorDock::Bottom)
                } else {
                    None
                };
                self.bump();
            }
            self.panel_drag = Some(drag);
            return InspectorAction::Consumed;
        }

        if let Some(mut drag) = self.graph_drag.take() {
            let s = self.layout.scale.max(1);
            if !drag.moved {
                let d_logical = (px - drag.start_px).hypot(py - drag.start_py) / s as f64;
                if d_logical >= 4.0 {
                    drag.moved = true;
                }
            }
            if drag.moved {
                let dx = px - drag.last_px;
                let dy = py - drag.last_py;
                if let Some(id) = &drag.node_id {
                    self.graph.drag_node_by(id, dx, dy, s);
                } else {
                    self.graph.pan_by(dx, dy, s);
                }
                self.bump();
            }
            drag.last_px = px;
            drag.last_py = py;
            self.graph_drag = Some(drag);
            return InspectorAction::Consumed;
        }

        if let Some(drag) = self.scroll_drag {
            self.apply_scrollbar_drag(drag, py);
            return InspectorAction::Consumed;
        }

        if let Some(mut drag) = self.scrub.take() {
            let scale = self.layout.scale.max(1) as f64;
            let dx_logical = (px - drag.start_x) / scale;
            if dx_logical.abs() >= 3.0 {
                drag.moved = true;
            }
            let action = if drag.moved {
                if let Some(next_val) =
                    scrub_value(&drag.start_value, drag.component, dx_logical, shift)
                    && session.set_param(&drag.name, next_val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged {
                        name: drag.name.clone(),
                        value: next_val,
                    }
                } else {
                    InspectorAction::Consumed
                }
            } else {
                InspectorAction::Consumed
            };
            self.scrub = Some(drag);
            return action;
        }

        let inside = self.contains_point(px, py);
        let next_hover = inside.then_some((ux, uy));
        let mut graph_hover_changed = false;
        if self.open && self.tab == InspectorTab::Graph {
            let hit_node = if let (Some(bounds), Some((hx, hy))) = (self.layout.bounds, next_hover)
                && matches!(self.layout.hit_test(hx, hy), Some(HitTarget::GraphCanvas))
            {
                let lx = hx.saturating_sub(bounds.x);
                let ly = hy.saturating_sub(bounds.y);
                self.graph.hit_test_node(lx, ly).map(|h| h.id.clone())
            } else {
                None
            };
            graph_hover_changed = self.graph.set_hovered(hit_node);
        }
        if next_hover != self.hover_pos || graph_hover_changed {
            let prev_target = self
                .hover_pos
                .and_then(|(x, y)| self.layout.hit_test(x, y))
                .cloned();
            let next_target = next_hover
                .and_then(|(x, y)| self.layout.hit_test(x, y))
                .cloned();
            self.hover_pos = next_hover;
            if prev_target != next_target || graph_hover_changed {
                self.bump();
            }
        }
        if inside {
            InspectorAction::Consumed
        } else {
            InspectorAction::PassThrough
        }
    }

    /// Handles mouse button press/release in physical window coordinates.
    ///
    /// Middle mouse button (`InspectorMouseButton::Middle`) pans the Node Graph
    /// canvas from anywhere inside it — even when starting directly over a node
    /// card — without selecting or moving any node (Houdini / Blender standard).
    pub fn on_mouse_button(
        &mut self,
        px: f64,
        py: f64,
        pressed: bool,
        button: InspectorMouseButton,
        session: &mut Session,
        protocol: &ProtocolStatus,
    ) -> InspectorAction {
        let is_left = button == InspectorMouseButton::Left;
        let is_middle = button == InspectorMouseButton::Middle;

        if !pressed {
            // Release of Middle-Mouse canvas pan: end pan cleanly with no selection side effect.
            if is_middle && self.graph_drag.as_ref().is_some_and(|d| d.middle_pan) {
                self.graph_drag = None;
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && self.splitter_drag.take().is_some() {
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && self.panel_resize.take().is_some() {
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && let Some(drag) = self.panel_drag.take() {
                if drag.moved {
                    self.maximized = false;
                    self.dock = drag.snap_preview.unwrap_or(InspectorDock::Float);
                    self.graph.request_fit();
                } else {
                    let now = Instant::now();
                    let is_double = self
                        .last_header_click
                        .is_some_and(|at| now.duration_since(at) <= Duration::from_millis(360));
                    if is_double {
                        self.last_header_click = None;
                        self.maximized = !self.maximized;
                        self.graph.request_fit();
                    } else {
                        self.last_header_click = Some(now);
                    }
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left
                && self.graph_drag.as_ref().is_some_and(|d| !d.middle_pan)
                && let Some(drag) = self.graph_drag.take()
            {
                if !drag.moved {
                    match drag.node_id {
                        Some(id) => {
                            let is_double = self.graph.record_click(&id);
                            if let Some(pfx) = id.strip_prefix("grp:") {
                                if is_double {
                                    self.graph.expand_group(pfx);
                                } else {
                                    self.graph.select(Some(id));
                                }
                                self.param_scroll = 0;
                            } else if id.starts_with("out:") {
                                self.graph.select(Some(id));
                                self.param_scroll = 0;
                                if is_double {
                                    self.bump();
                                    return InspectorAction::SelectPreviewNode(None);
                                }
                            } else if id.starts_with("in:") {
                                self.graph.select(Some(id));
                                self.param_scroll = 0;
                            } else {
                                self.graph.select(Some(id.clone()));
                                self.param_scroll = 0;
                                if is_double {
                                    let next_pv =
                                        if self.last_preview_node.as_deref() == Some(id.as_str()) {
                                            None
                                        } else {
                                            Some(id)
                                        };
                                    self.bump();
                                    return InspectorAction::SelectPreviewNode(next_pv);
                                }
                            }
                        }
                        None => {
                            self.graph.clear_click_history();
                            self.graph.select(None);
                            self.param_scroll = 0;
                        }
                    }
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && self.scroll_drag.take().is_some() {
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && let Some(drag) = self.scrub.take() {
                if !drag.moved {
                    let cur = current_param_value(session, &drag.name)
                        .unwrap_or_else(|| drag.start_value.clone());
                    let text = format_edit_value(&cur, drag.component);
                    let cursor = text.chars().count();
                    self.param_edit = Some(ParamInlineEdit {
                        name: drag.name,
                        component: drag.component,
                        input: text,
                        cursor,
                    });
                    self.cmd_focused = false;
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            return if self.contains_point(px, py) {
                InspectorAction::Consumed
            } else {
                InspectorAction::PassThrough
            };
        }

        if !self.contains_point(px, py) {
            if self.wants_keyboard() {
                self.blur_keyboard();
            }
            return InspectorAction::PassThrough;
        }

        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;

        // Middle-Mouse Press inside Node Graph canvas: always start a pure camera pan
        // regardless of whether the cursor sits directly on a node card.
        if is_middle {
            if matches!(self.layout.hit_test(ux, uy), Some(HitTarget::GraphCanvas)) {
                self.graph_drag = Some(GraphDrag {
                    node_id: None,
                    middle_pan: true,
                    start_px: px,
                    start_py: py,
                    last_px: px,
                    last_py: py,
                    moved: true,
                });
                self.bump();
            }
            return InspectorAction::Consumed;
        }

        if !is_left {
            return InspectorAction::Consumed;
        }

        let Some(target) = self.layout.hit_test(ux, uy).cloned() else {
            return InspectorAction::Consumed;
        };

        if !matches!(target, HitTarget::ParamEditBox) && self.param_edit.is_some() {
            self.param_edit = None;
            self.bump();
        }
        if !matches!(
            target,
            HitTarget::CmdInputBox
                | HitTarget::CmdSuggestionRow(_)
                | HitTarget::CmdHelp
                | HitTarget::CmdClear
                | HitTarget::CmdLogArea
                | HitTarget::SelectProtocolEvent(_)
                | HitTarget::CopyProtocolEvent(_)
                | HitTarget::CopyMcp
                | HitTarget::StartServe
                | HitTarget::SetDock(_)
                | HitTarget::CycleTheme
                | HitTarget::ToggleMaximize
                | HitTarget::HeaderDrag
                | HitTarget::ResizeEdge(_)
                | HitTarget::Scrollbar(ScrollKind::SessionStream | ScrollKind::CmdSuggestions)
        ) && self.cmd_focused
        {
            self.cmd_focused = false;
            self.bump();
        }

        match target {
            HitTarget::ToggleCollapsed => {
                self.toggle();
                InspectorAction::Consumed
            }
            HitTarget::ToggleMaximize => {
                self.toggle_maximize();
                InspectorAction::Consumed
            }
            HitTarget::CycleTheme => {
                self.cycle_theme();
                InspectorAction::Consumed
            }
            HitTarget::SetDock(dock) => {
                self.dock = dock;
                self.maximized = false;
                self.panel_drag = None;
                self.panel_resize = None;
                self.splitter_drag = None;
                self.graph.request_fit();
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::HeaderDrag => {
                let s = self.layout.scale.max(1) as f64;
                let bounds = self.layout.bounds.unwrap_or(Rect {
                    x: 0,
                    y: 0,
                    w: (self.float_w_logical as f64 * s) as u32,
                    h: (self.float_h_logical as f64 * s) as u32,
                });
                let fw_px = (self.float_w_logical as f64 * s)
                    .min((self.last_win.0 as f64 - 16.0 * s).max(200.0));
                let grab_offset_x = if self.dock == InspectorDock::Float {
                    (px - bounds.x as f64).clamp(16.0 * s, (fw_px - 16.0 * s).max(16.0 * s))
                } else {
                    let frac = ((px - bounds.x as f64) / bounds.w.max(1) as f64).clamp(0.08, 0.92);
                    (frac * fw_px).clamp(20.0 * s, (fw_px - 20.0 * s).max(20.0 * s))
                };
                let grab_offset_y = (py - bounds.y as f64).clamp(4.0 * s, 18.0 * s);
                self.panel_drag = Some(PanelDrag {
                    start_px: px,
                    start_py: py,
                    grab_offset_x,
                    grab_offset_y,
                    moved: false,
                    snap_preview: None,
                });
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ResizeEdge(edge) => {
                let s = self.layout.scale.max(1) as f32;
                let (cur_w, cur_h) = self
                    .layout
                    .bounds
                    .map(|b| (b.w as f32 / s, b.h as f32 / s))
                    .unwrap_or((self.float_w_logical, self.float_h_logical));
                self.panel_resize = Some(PanelResize {
                    edge,
                    start_px: px,
                    start_py: py,
                    start_w_logical: cur_w,
                    start_h_logical: cur_h,
                });
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::Tab(tab) => {
                self.tab = tab;
                self.cmd_focused = tab == InspectorTab::Session;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ActionFork => InspectorAction::ForkCapsule,
            HitTarget::GraphCanvas => {
                let hit_id = self.layout.bounds.and_then(|b| {
                    let lx = ux.saturating_sub(b.x);
                    let ly = uy.saturating_sub(b.y);
                    self.graph.hit_test_node(lx, ly).map(|h| h.id.clone())
                });
                self.graph_drag = Some(GraphDrag {
                    node_id: hit_id,
                    middle_pan: false,
                    start_px: px,
                    start_py: py,
                    last_px: px,
                    last_py: py,
                    moved: false,
                });
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphSplitter { wide } => {
                self.splitter_drag = Some(SplitterDrag {
                    wide,
                    start_px: px,
                    start_py: py,
                    start_ratio: self.graph_split_ratio,
                    span_px: self.layout.graph_split_span.max(120) as f64,
                });
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphLayout(mode) => {
                self.graph.set_mode(mode);
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphFit => {
                self.graph.request_fit();
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphToggleGroups => {
                self.graph.toggle_all_groups();
                self.param_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphSelectNode(node_opt) => {
                self.graph.select(node_opt);
                self.param_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphExpandGroup(pfx) => {
                self.graph.expand_group(&pfx);
                self.param_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::TogglePreviewFilter => {
                self.debug_preview_images_only = !self.debug_preview_images_only;
                self.debug_preview_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SelectPreviewNode(node) => InspectorAction::SelectPreviewNode(node),
            HitTarget::StartServe => InspectorAction::StartServe(None),
            HitTarget::CopyMcp => match protocol.attach_command() {
                Some(cmd) => InspectorAction::CopyAttachCommand(cmd),
                None => InspectorAction::Consumed,
            },
            HitTarget::SelectProtocolEvent(seq) => {
                if self.selected_event == Some(seq) {
                    self.selected_event = None;
                } else {
                    self.selected_event = Some(seq);
                    self.cmd_catalog_forced = false;
                    self.cmd_popup_dismissed = true;
                    self.cmd_navigated = false;
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CopyProtocolEvent(seq) => {
                if let Some(ev) = self.protocol_events.iter().find(|e| e.seq == seq) {
                    let msg = if ev.summary.is_empty() {
                        if ev.ok { "ok" } else { "error" }
                    } else {
                        ev.summary.as_str()
                    };
                    let detail = if ev.detail.is_empty() {
                        String::new()
                    } else {
                        format!(" {}", ev.detail)
                    };
                    let sep = if msg.contains('\n') { "\n" } else { ": " };
                    let text = format!(
                        "#{} {}{} ({}, {:.1}ms){sep}{}",
                        ev.seq, ev.op, detail, ev.from, ev.elapsed_ms, msg
                    );
                    InspectorAction::CopyText(text)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamToggleBool(name) => {
                let next = match current_param_value(session, &name) {
                    Some(Value::Bool(b)) => Value::Bool(!b),
                    _ => Value::Bool(true),
                };
                if session.set_param(&name, next.clone()).is_ok() {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: next }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamReset(name) => {
                let default_val = session.graph().and_then(|g| {
                    g.params
                        .iter()
                        .find(|p| p.name == name)
                        .map(|p| p.default.clone())
                });
                if let Some(val) = default_val
                    && session.set_param(&name, val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: val }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamResetAll => {
                let to_reset: Vec<(String, Value)> = session
                    .graph()
                    .map(|g| {
                        let overrides = session.params();
                        g.params
                            .iter()
                            .filter(|p| overrides.contains_key(&p.name))
                            .map(|p| (p.name.clone(), p.default.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut count = 0usize;
                for (name, val) in to_reset {
                    if session.set_param(&name, val).is_ok() {
                        count += 1;
                    }
                }
                if count > 0 {
                    self.bump();
                    InspectorAction::ParamsReset(count)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamScrub { name, component } => {
                if let Some(cur) = current_param_value(session, &name) {
                    self.scrub = Some(ScrubDrag {
                        name,
                        component,
                        start_x: px,
                        start_value: cur,
                        moved: false,
                    });
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::ParamEditBox => InspectorAction::Consumed,
            HitTarget::CmdInputBox => {
                self.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CmdHelp => {
                self.cmd_focused = true;
                self.submit_cmd_line("help".to_owned())
            }
            HitTarget::CmdClear => {
                self.cmd_lines.clear();
                self.protocol_events.clear();
                self.stream.clear();
                self.selected_event = None;
                self.cmd_scroll_from_bottom = 0;
                self.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CmdLogArea => {
                self.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CmdSuggestionRow(idx) => {
                self.cmd_focused = true;
                if let Some(sug) = self.cmd_suggestions.get(idx).cloned() {
                    self.apply_cmd_suggestion(&sug, true)
                } else {
                    self.bump();
                    InspectorAction::Consumed
                }
            }
            HitTarget::Scrollbar(kind) => {
                if let Some(sb) = self
                    .layout
                    .scrollbars
                    .iter()
                    .copied()
                    .find(|m| m.kind == kind)
                {
                    let on_thumb = py >= sb.thumb_y as f64
                        && py <= (sb.thumb_y.saturating_add(sb.thumb_h)) as f64;
                    let grab_offset_y = if on_thumb {
                        py - sb.thumb_y as f64
                    } else {
                        (sb.thumb_h as f64) * 0.5
                    };
                    let drag = ScrollbarDrag {
                        kind: sb.kind,
                        grab_offset_y,
                        track_y: sb.track.y,
                        track_h: sb.track.h,
                        thumb_h: sb.thumb_h,
                        max_scroll: sb.max_scroll,
                        inverted: sb.inverted,
                    };
                    self.scroll_drag = Some(drag);
                    if !on_thumb {
                        self.apply_scrollbar_drag(drag, py);
                    } else {
                        self.bump();
                    }
                }
                InspectorAction::Consumed
            }
            HitTarget::DrawerBody => InspectorAction::Consumed,
        }
    }

    fn apply_scrollbar_drag(&mut self, drag: ScrollbarDrag, py: f64) {
        let travel = drag.track_h.saturating_sub(drag.thumb_h).max(1) as f64;
        let thumb_top = (py - drag.grab_offset_y - drag.track_y as f64).clamp(0.0, travel);
        let frac = thumb_top / travel;
        let raw_pos = (frac * drag.max_scroll as f64).round() as usize;
        let next = if drag.inverted {
            drag.max_scroll.saturating_sub(raw_pos.min(drag.max_scroll))
        } else {
            raw_pos.min(drag.max_scroll)
        };
        let slot = match drag.kind {
            ScrollKind::Params => &mut self.param_scroll,
            ScrollKind::DebugNodes => &mut self.debug_preview_scroll,
            ScrollKind::SessionStream => &mut self.cmd_scroll_from_bottom,
            ScrollKind::CmdSuggestions => &mut self.cmd_suggest_scroll,
        };
        if *slot != next {
            *slot = next;
            self.bump();
        }
    }

    fn reset_cmd_selection(&mut self) {
        self.cmd_selected = 0;
        self.cmd_suggest_scroll = 0;
        self.cmd_navigated = false;
        self.cmd_popup_dismissed = false;
    }

    fn submit_cmd_line(&mut self, raw: String) -> InspectorAction {
        let line = raw.trim().to_owned();
        self.cmd_input.clear();
        self.cmd_cursor = 0;
        self.cmd_history_pos = None;
        self.cmd_catalog_forced = false;
        self.reset_cmd_selection();
        self.bump();
        if line.is_empty() {
            return InspectorAction::Consumed;
        }
        if self.cmd_history.last().map(String::as_str) != Some(line.as_str()) {
            self.cmd_history.push(line.clone());
            if self.cmd_history.len() > MAX_CMD_HISTORY {
                self.cmd_history.remove(0);
            }
        }
        let echo = if line.starts_with('{') || line.starts_with(':') {
            line.clone()
        } else {
            format!(": {line}")
        };
        self.push_console_line(ConsoleLineKind::Prompt, echo);
        InspectorAction::SubmitCommand(line)
    }

    fn apply_cmd_suggestion(
        &mut self,
        sug: &crate::cmd::CommandSuggestion,
        execute_quick: bool,
    ) -> InspectorAction {
        if execute_quick && let Some(exec) = &sug.quick_exec {
            return self.submit_cmd_line(exec.clone());
        }
        if let Some(comp) = &sug.completion {
            self.cmd_input = comp.clone();
            self.cmd_cursor = self.cmd_input.chars().count();
            self.cmd_history_pos = None;
            self.cmd_catalog_forced = false;
            self.reset_cmd_selection();
            self.cmd_focused = true;
            self.bump();
        }
        InspectorAction::Consumed
    }

    /// Handles mouse wheel scrolling when the pointer is over the Inspector.
    pub fn on_wheel(
        &mut self,
        px: f64,
        py: f64,
        delta_y: f32,
        shift: bool,
        session: &mut Session,
    ) -> InspectorAction {
        if !self.open || !self.contains_point(px, py) {
            return InspectorAction::PassThrough;
        }
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;
        let steps = if delta_y > 0.0 {
            1i32
        } else if delta_y < 0.0 {
            -1i32
        } else {
            return InspectorAction::Consumed;
        };

        if self.tab == InspectorTab::Graph {
            if matches!(self.layout.hit_test(ux, uy), Some(HitTarget::GraphCanvas))
                && let Some(bounds) = self.layout.bounds
            {
                let lx = (px - bounds.x as f64).max(0.0);
                let ly = (py - bounds.y as f64).max(0.0);
                self.last_graph_wheel = Some(Instant::now());
                self.graph.zoom_at(lx, ly, steps as f32, self.layout.scale);
                self.bump();
                return InspectorAction::Consumed;
            }
            if let Some(HitTarget::ParamScrub { name, component }) =
                self.layout.hit_test(ux, uy).cloned()
                && let Some(cur) = current_param_value(session, &name)
                && let Some(next_val) = nudge_value(&cur, component, steps, shift)
                && session.set_param(&name, next_val.clone()).is_ok()
            {
                self.bump();
                return InspectorAction::ParamChanged {
                    name,
                    value: next_val,
                };
            }
        }

        match self.tab {
            InspectorTab::Graph => {
                let total = if self.layout.param_total_count > 0 {
                    self.layout.param_total_count
                } else {
                    session.graph().map(|g| g.params.len()).unwrap_or(0)
                };
                let max_scroll = total.saturating_sub(self.layout.visible_param_rows.max(1));
                if steps > 0 {
                    self.param_scroll = self.param_scroll.saturating_sub(1);
                } else {
                    self.param_scroll = (self.param_scroll + 1).min(max_scroll);
                }
                self.bump();
            }
            InspectorTab::Debug => {
                let total = if self.layout.debug_preview_count > 0 {
                    self.layout.debug_preview_count
                } else {
                    session.graph().map(|g| g.nodes.len() + 1).unwrap_or(1)
                };
                let max_scroll = total.saturating_sub(self.layout.visible_debug_nodes.max(1));
                if steps > 0 {
                    self.debug_preview_scroll = self.debug_preview_scroll.saturating_sub(1);
                } else {
                    self.debug_preview_scroll = (self.debug_preview_scroll + 1).min(max_scroll);
                }
                self.bump();
            }
            InspectorTab::Session => {
                let on_suggestions = self.cmd_popup_visible()
                    && matches!(
                        self.layout.hit_test(ux, uy),
                        Some(
                            HitTarget::CmdSuggestionRow(_)
                                | HitTarget::Scrollbar(ScrollKind::CmdSuggestions)
                        )
                    );
                if on_suggestions {
                    let total = self.cmd_suggestions.len();
                    let max_scroll =
                        total.saturating_sub(self.layout.visible_cmd_suggestions.max(1));
                    if steps > 0 {
                        self.cmd_suggest_scroll = self.cmd_suggest_scroll.saturating_sub(1);
                    } else {
                        self.cmd_suggest_scroll = (self.cmd_suggest_scroll + 1).min(max_scroll);
                    }
                } else {
                    let total = self.layout.total_cmd_visual_lines.max(self.stream.len());
                    let max_scroll = total.saturating_sub(self.layout.visible_cmd_lines.max(1));
                    if steps > 0 {
                        self.cmd_scroll_from_bottom =
                            (self.cmd_scroll_from_bottom + 2).min(max_scroll);
                    } else {
                        self.cmd_scroll_from_bottom = self.cmd_scroll_from_bottom.saturating_sub(2);
                    }
                }
                self.bump();
            }
        }
        InspectorAction::Consumed
    }

    /// Handles keyboard input while [`Self::wants_keyboard`] is true.
    pub fn on_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        session: &mut Session,
        cmd_palette: &crate::cmd::CommandPalette,
        clipboard_text: Option<String>,
    ) -> InspectorAction {
        if !self.wants_keyboard() {
            return InspectorAction::PassThrough;
        }

        if self.param_edit.is_some() {
            return self.handle_param_edit_key(key_name, text, shortcut, session);
        }

        match key_name {
            "Escape" => {
                if self.cmd_popup_visible() {
                    self.cmd_catalog_forced = false;
                    self.cmd_popup_dismissed = true;
                    self.cmd_navigated = false;
                } else if self.selected_event.is_some() {
                    self.selected_event = None;
                } else {
                    self.cmd_focused = false;
                }
                self.bump();
                InspectorAction::Consumed
            }
            "Enter" => {
                if self.cmd_input.trim().is_empty() {
                    if self.cmd_catalog_forced {
                        let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                        let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                        if let Some(sug) = suggestions.get(sel) {
                            return self.apply_cmd_suggestion(sug, true);
                        }
                    }
                    return InspectorAction::Consumed;
                }
                if self.cmd_navigated && self.cmd_popup_visible() {
                    let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                    let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                    if let Some(sug) = suggestions.get(sel) {
                        return self.apply_cmd_suggestion(sug, true);
                    }
                }
                let line = self.cmd_input.clone();
                self.submit_cmd_line(line)
            }
            "Tab" => {
                if self.cmd_input.is_empty() && !self.cmd_catalog_forced {
                    self.cmd_catalog_forced = true;
                    self.cmd_popup_dismissed = false;
                    self.cmd_selected = 0;
                    self.cmd_suggest_scroll = 0;
                    self.cmd_navigated = true;
                    self.cmd_suggestions = cmd_palette.suggest(&self.cmd_input, session);
                    self.bump();
                    return InspectorAction::Consumed;
                }
                let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                if let Some(sug) = suggestions.get(sel).or_else(|| suggestions.first()) {
                    return self.apply_cmd_suggestion(sug, false);
                }
                InspectorAction::Consumed
            }
            "Backspace" => {
                backspace_at(&mut self.cmd_input, &mut self.cmd_cursor);
                self.cmd_history_pos = None;
                if self.cmd_input.is_empty() {
                    self.cmd_catalog_forced = false;
                }
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            "Delete" => {
                delete_at(&mut self.cmd_input, self.cmd_cursor);
                self.cmd_history_pos = None;
                if self.cmd_input.is_empty() {
                    self.cmd_catalog_forced = false;
                }
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowLeft" => {
                self.cmd_cursor = self.cmd_cursor.saturating_sub(1);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowRight" => {
                let len = self.cmd_input.chars().count();
                if self.cmd_cursor == len && self.cmd_popup_visible() && !self.cmd_input.is_empty()
                {
                    let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                    let sel = self.cmd_selected.min(suggestions.len().saturating_sub(1));
                    if let Some(sug) = suggestions.get(sel)
                        && let Some(comp) = &sug.completion
                        && ghost_suffix(&self.cmd_input, comp).is_some()
                    {
                        return self.apply_cmd_suggestion(sug, false);
                    }
                }
                self.cmd_cursor = (self.cmd_cursor + 1).min(len);
                self.bump();
                InspectorAction::Consumed
            }
            "Home" => {
                self.cmd_cursor = 0;
                self.bump();
                InspectorAction::Consumed
            }
            "End" => {
                self.cmd_cursor = self.cmd_input.chars().count();
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowUp" => {
                if self.cmd_popup_visible() && self.cmd_history_pos.is_none() {
                    let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                    if !suggestions.is_empty() {
                        let vis = self.layout.visible_cmd_suggestions.max(1);
                        if self.cmd_selected > 0 {
                            self.cmd_selected -= 1;
                            if self.cmd_selected < self.cmd_suggest_scroll {
                                self.cmd_suggest_scroll = self.cmd_selected;
                            }
                        } else {
                            self.cmd_selected = suggestions.len() - 1;
                            self.cmd_suggest_scroll = self.cmd_selected.saturating_sub(vis - 1);
                        }
                        self.cmd_navigated = true;
                        self.cmd_suggestions = suggestions;
                        self.bump();
                        return InspectorAction::Consumed;
                    }
                }
                if !self.cmd_history.is_empty() {
                    let next = match self.cmd_history_pos {
                        None => self.cmd_history.len() - 1,
                        Some(0) => 0,
                        Some(i) => i - 1,
                    };
                    self.cmd_history_pos = Some(next);
                    self.cmd_input = self.cmd_history[next].clone();
                    self.cmd_cursor = self.cmd_input.chars().count();
                    self.cmd_catalog_forced = false;
                    self.cmd_selected = 0;
                    self.cmd_suggest_scroll = 0;
                    self.cmd_navigated = false;
                    self.cmd_popup_dismissed = true;
                    self.bump();
                }
                InspectorAction::Consumed
            }
            "ArrowDown" => {
                if let Some(pos) = self.cmd_history_pos {
                    if pos + 1 < self.cmd_history.len() {
                        let next = pos + 1;
                        self.cmd_history_pos = Some(next);
                        self.cmd_input = self.cmd_history[next].clone();
                        self.cmd_popup_dismissed = true;
                    } else {
                        self.cmd_history_pos = None;
                        self.cmd_input.clear();
                        self.cmd_popup_dismissed = false;
                    }
                    self.cmd_cursor = self.cmd_input.chars().count();
                    self.cmd_selected = 0;
                    self.cmd_suggest_scroll = 0;
                    self.cmd_navigated = false;
                    self.bump();
                    return InspectorAction::Consumed;
                }
                if self.cmd_popup_visible() {
                    let suggestions = cmd_palette.suggest(&self.cmd_input, session);
                    if !suggestions.is_empty() {
                        let vis = self.layout.visible_cmd_suggestions.max(1);
                        if self.cmd_selected + 1 < suggestions.len() {
                            self.cmd_selected += 1;
                            if self.cmd_selected >= self.cmd_suggest_scroll + vis {
                                self.cmd_suggest_scroll = self.cmd_selected + 1 - vis;
                            }
                        } else {
                            self.cmd_selected = 0;
                            self.cmd_suggest_scroll = 0;
                        }
                        self.cmd_navigated = true;
                        self.cmd_suggestions = suggestions;
                        self.bump();
                    }
                }
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                self.cmd_input.clear();
                self.cmd_cursor = 0;
                self.cmd_history_pos = None;
                self.reset_cmd_selection();
                self.bump();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                if let Some(pasted) = clipboard_text {
                    let single_line = pasted.replace(['\r', '\n'], " ");
                    insert_at(&mut self.cmd_input, &mut self.cmd_cursor, &single_line);
                    self.cmd_history_pos = None;
                    self.reset_cmd_selection();
                    self.bump();
                }
                InspectorAction::Consumed
            }
            _ if !shortcut => {
                if let Some(typed) = text {
                    insert_at(&mut self.cmd_input, &mut self.cmd_cursor, typed);
                    self.cmd_history_pos = None;
                    self.reset_cmd_selection();
                    self.bump();
                }
                InspectorAction::Consumed
            }
            _ => InspectorAction::Consumed,
        }
    }

    /// Inserts committed IME text into whichever Inspector input box is focused.
    pub fn insert_ime_text(&mut self, text: &str) -> bool {
        if let Some(edit) = &mut self.param_edit {
            insert_at(&mut edit.input, &mut edit.cursor, text);
            self.bump();
            return true;
        }
        if self.open && self.cmd_focused {
            insert_at(&mut self.cmd_input, &mut self.cmd_cursor, text);
            self.cmd_history_pos = None;
            self.reset_cmd_selection();
            self.bump();
            return true;
        }
        false
    }

    fn handle_param_edit_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        session: &mut Session,
    ) -> InspectorAction {
        let Some(mut edit) = self.param_edit.take() else {
            return InspectorAction::Consumed;
        };
        match key_name {
            "Escape" => {
                self.bump();
                InspectorAction::Consumed
            }
            "Enter" => {
                let raw = edit.input.trim();
                let next_val = if let Some(comp) = edit.component {
                    current_param_value(session, &edit.name)
                        .and_then(|cur| replace_component(&cur, comp, raw))
                } else {
                    crate::cmd::parse_param_value(session, &edit.name, raw).ok()
                };
                if let Some(val) = next_val
                    && session.set_param(&edit.name, val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged {
                        name: edit.name,
                        value: val,
                    }
                } else {
                    self.push_console_line(
                        ConsoleLineKind::Err,
                        format!("invalid value `{raw}` for param `{}`", edit.name),
                    );
                    self.bump();
                    InspectorAction::Consumed
                }
            }
            "Backspace" => {
                backspace_at(&mut edit.input, &mut edit.cursor);
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "Delete" => {
                delete_at(&mut edit.input, edit.cursor);
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowLeft" => {
                edit.cursor = edit.cursor.saturating_sub(1);
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            "ArrowRight" => {
                edit.cursor = (edit.cursor + 1).min(edit.input.chars().count());
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                edit.input.clear();
                edit.cursor = 0;
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ if !shortcut => {
                if let Some(typed) = text {
                    insert_at(&mut edit.input, &mut edit.cursor, typed);
                }
                self.param_edit = Some(edit);
                self.bump();
                InspectorAction::Consumed
            }
            _ => {
                self.param_edit = Some(edit);
                InspectorAction::Consumed
            }
        }
    }
}
