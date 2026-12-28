//! Pointer, middle-mouse pan, wheel zoom, scrollbar drag, parameter scrub,
//! and dock/resize/splitter drag handling for the Studio Inspector.

use std::time::Duration;

use entelechy_kernel::clock::now as clock_now;

use entelechy_kernel::Value;
use entelechy_session::Session;

use crate::graph_canvas::{
    ContextMenuAction, ContextMenuItem, GraphContextMenu, GraphEditOutcome, GraphNodeKind,
    PickerClick, PortDirection, WireSpawnContext,
};

use super::helpers::{
    current_node_param_value, current_param_value, format_edit_value, nudge_value,
    replace_record_field, resolve_field_value, scrub_value, value_differs_from_default,
};
use super::{
    GraphDrag, GraphPaneMode, HitTarget, Inspector, InspectorAction, InspectorDock,
    InspectorMouseButton, InspectorTab, PaneCollapse, PanelDrag, PanelResize, ParamInlineEdit,
    ProtocolStatus, Rect, ResizeEdge, ScrollKind, ScrollbarDrag, ScrubDrag, SplitterDrag,
    SplitterKind,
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
        self.shift_held = shift;
        let live_hover = self.contains_point(px, py).then_some((ux, uy));

        if let Some(act) = self.popover_on_cursor_moved(px, py, shift, session) {
            return act;
        }

        if let Some((rx, rw)) = self.opacity_drag {
            self.hover_pos = live_hover;
            let next = self.opacity_from_x(px, rx, rw);
            self.set_glass_opacity(next);
            return InspectorAction::Consumed;
        }

        if let Some(mut sp) = self.splitter_drag {
            self.hover_pos = live_hover;
            let s = self.layout.scale.max(1) as f64;
            let delta = if sp.wide {
                px - sp.start_px
            } else {
                py - sp.start_py
            };
            if !sp.moved && delta.abs() / s >= 3.0 {
                sp.moved = true;
            }
            if sp.moved {
                let span = sp.span_px.max(120.0);
                let next = sp.start_ratio + (delta / span) as f32;
                // Magnetic bidirectional drag-to-fold: dragging past either
                // extreme collapses that side cleanly while preserving the
                // saved split ratio; dragging back inside unfolds live.
                if next < 0.11 {
                    self.set_splitter_collapse(sp.kind, PaneCollapse::First);
                } else if next > 0.89 {
                    self.set_splitter_collapse(sp.kind, PaneCollapse::Second);
                } else {
                    if self.splitter_collapse(sp.kind) != PaneCollapse::None {
                        self.set_splitter_collapse(sp.kind, PaneCollapse::None);
                    }
                    match sp.kind {
                        SplitterKind::Capsule => self.capsule_split_ratio = next.clamp(0.16, 0.65),
                        SplitterKind::Graph => self.graph_split_ratio = next.clamp(0.22, 0.80),
                        SplitterKind::Debug => self.debug_split_ratio = next.clamp(0.30, 0.72),
                        SplitterKind::Session => self.session_split_ratio = next.clamp(0.28, 0.75),
                    }
                    self.bump();
                }
            }
            self.splitter_drag = Some(sp);
            return InspectorAction::Consumed;
        }

        if let Some(mut resize) = self.panel_resize {
            self.hover_pos = live_hover;
            let s = self.layout.scale.max(1) as f64;
            let (win_w, win_h) = self.last_win;
            let win_w_l = (win_w as f64 / s).max(320.0) as f32;
            let win_h_l = (win_h as f64 / s).max(240.0) as f32;
            let dx = ((px - resize.start_px) / s) as f32;
            let dy = ((py - resize.start_py) / s) as f32;
            match resize.edge {
                ResizeEdge::Left => {
                    let max_w = win_w_l.max(200.0);
                    let raw_w = resize.start_w_logical - dx;
                    if raw_w < 110.0 {
                        // Magnetic collapse past outer edge while preserving comfortable pre-drag width.
                        self.side_w_logical = resize.start_w_logical.clamp(200.0, max_w);
                        self.panel_resize = None;
                        self.close();
                        return InspectorAction::Consumed;
                    }
                    resize.collapse_imminent = raw_w < 200.0;
                    self.side_w_logical = if raw_w < 200.0 {
                        (200.0 - (200.0 - raw_w) * 0.5).max(155.0)
                    } else if raw_w >= max_w - 12.0 {
                        // Gentle flush snap to 100% full window width.
                        max_w
                    } else {
                        raw_w.clamp(200.0, max_w)
                    };
                }
                ResizeEdge::Right => {
                    let max_w = win_w_l.max(200.0);
                    let raw_w = resize.start_w_logical + dx;
                    if raw_w < 110.0 {
                        self.side_w_logical = resize.start_w_logical.clamp(200.0, max_w);
                        self.panel_resize = None;
                        self.close();
                        return InspectorAction::Consumed;
                    }
                    resize.collapse_imminent = raw_w < 200.0;
                    self.side_w_logical = if raw_w < 200.0 {
                        (200.0 - (200.0 - raw_w) * 0.5).max(155.0)
                    } else if raw_w >= max_w - 12.0 {
                        max_w
                    } else {
                        raw_w.clamp(200.0, max_w)
                    };
                }
                ResizeEdge::Top => {
                    let max_h = win_h_l.max(120.0);
                    let raw_h = resize.start_h_logical - dy;
                    if raw_h < 72.0 {
                        // Magnetic collapse past bottom edge while remembering pre-drag height.
                        self.bottom_h_logical = Some(resize.start_h_logical.clamp(120.0, max_h));
                        self.panel_resize = None;
                        self.close();
                        return InspectorAction::Consumed;
                    }
                    resize.collapse_imminent = raw_h < 120.0;
                    let eff_h = if raw_h < 120.0 {
                        (120.0 - (120.0 - raw_h) * 0.5).max(92.0)
                    } else if raw_h >= max_h - 12.0 {
                        // Gentle flush snap to 100% full window height.
                        max_h
                    } else {
                        raw_h.clamp(120.0, max_h)
                    };
                    self.bottom_h_logical = Some(eff_h);
                }
                ResizeEdge::BottomRight => {
                    let max_w = win_w_l.max(280.0);
                    let max_h = win_h_l.max(200.0);
                    self.float_w_logical = (resize.start_w_logical + dx).clamp(280.0, max_w);
                    self.float_h_logical = (resize.start_h_logical + dy).clamp(200.0, max_h);
                }
            }
            self.panel_resize = Some(resize);
            self.bump();
            return InspectorAction::Consumed;
        }

        if let Some(mut drag) = self.panel_drag {
            self.hover_pos = live_hover;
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

        if self.graph.wire_drag().is_some() {
            self.hover_pos = live_hover;
            if let Some(bounds) = self.layout.bounds {
                let lx = (px - bounds.x as f64).max(0.0);
                let ly = (py - bounds.y as f64).max(0.0);
                let s = self.layout.scale.max(1);
                let _ = self.graph.nudge_edge_auto_pan(lx, ly, s);
                self.graph.update_wire_drag(lx, ly, s);
                self.bump_canvas();
            }
            return InspectorAction::Consumed;
        }

        if self.graph.box_select().is_some() {
            self.hover_pos = live_hover;
            if let Some(bounds) = self.layout.bounds {
                let lx = (px - bounds.x as f64).max(0.0);
                let ly = (py - bounds.y as f64).max(0.0);
                self.graph.update_box_select(lx, ly);
                self.bump_canvas();
            }
            return InspectorAction::Consumed;
        }

        if self.graph.wire_cut().is_some() {
            self.hover_pos = live_hover;
            if let Some(bounds) = self.layout.bounds {
                let lx = (px - bounds.x as f64).max(0.0);
                let ly = (py - bounds.y as f64).max(0.0);
                self.graph.update_wire_cut(lx, ly);
                self.bump_canvas();
            }
            return InspectorAction::Consumed;
        }

        if let Some(mut drag) = self.graph_drag.take() {
            self.hover_pos = live_hover;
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
                    self.graph
                        .drag_nodes_by_snapped(id, dx, dy, s, self.alt_held);
                    if self.graph.selected_set().len() <= 1 || !self.graph.is_selected(id) {
                        self.graph.update_splice_target(id);
                    } else {
                        let _ = self.graph.take_splice_target();
                    }
                } else {
                    self.graph.pan_by(dx, dy, s);
                }
                self.bump_canvas();
            }
            drag.last_px = px;
            drag.last_py = py;
            self.graph_drag = Some(drag);
            return InspectorAction::Consumed;
        }

        if let Some(drag) = self.scroll_drag {
            self.hover_pos = live_hover;
            self.apply_scrollbar_drag(drag, py);
            return InspectorAction::Consumed;
        }

        if self.capsule_editor_selecting {
            self.hover_pos = live_hover;
            if let Some(ed) = &mut self.capsule_editor
                && ed.drag_select_to(ux, uy)
            {
                self.bump();
            }
            return InspectorAction::Consumed;
        }

        if let Some(mut drag) = self.scrub.take() {
            self.hover_pos = live_hover;
            let scale = self.layout.scale.max(1) as f64;
            let dx_logical = (px - drag.start_x) / scale;
            if dx_logical.abs() >= 3.0 {
                drag.moved = true;
            }
            let action = if drag.moved {
                let scrub_src = resolve_field_value(&drag.start_value, drag.record_field);
                if let Some(child_start) = scrub_src
                    && let Some(next_child) = scrub_value(
                        &child_start,
                        drag.component,
                        dx_logical,
                        shift,
                        drag.ui_meta.as_ref(),
                    )
                    && let Some(next_val) = match drag.record_field {
                        Some(fidx) => replace_record_field(&drag.start_value, fidx, next_child),
                        None => Some(next_child),
                    }
                {
                    drag.current_value = next_val.clone();
                    if drag.node.is_some() {
                        // Preview smoothly at 60 FPS; commit once atomically into `.esn` on release.
                        self.bump();
                        InspectorAction::Consumed
                    } else if session.set_param(&drag.name, next_val.clone()).is_ok() {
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
        if self.open && self.tab == InspectorTab::Graph && !self.graph_canvas_collapsed {
            if let (Some(bounds), Some((hx, hy))) = (self.layout.bounds, next_hover)
                && let Some((cx, cy)) = self
                    .graph
                    .panel_to_canvas(hx.saturating_sub(bounds.x), hy.saturating_sub(bounds.y))
            {
                if let Some(picker) = self.graph.picker_mut() {
                    if picker.on_hover(cx, cy) {
                        self.bump_canvas();
                    }
                    self.hover_pos = next_hover;
                    return InspectorAction::Consumed;
                }
                if let Some(menu) = self.graph.context_menu_mut() {
                    if menu.on_hover(cx, cy) {
                        self.bump_canvas();
                    }
                    self.hover_pos = next_hover;
                    return InspectorAction::Consumed;
                }
            }

            let (hit_port, hit_node, hit_edge) = if let (Some(bounds), Some((hx, hy))) =
                (self.layout.bounds, next_hover)
                && matches!(self.layout.hit_test(hx, hy), Some(HitTarget::GraphCanvas))
            {
                let lx = hx.saturating_sub(bounds.x);
                let ly = hy.saturating_sub(bounds.y);
                let s = self.layout.scale.max(1);
                if let Some(port) = self.graph.hit_test_port(lx, ly, s).cloned() {
                    (Some(port), None, None)
                } else if let Some(node) = self.graph.hit_test_node(lx, ly) {
                    (None, Some(node.id.clone()), None)
                } else {
                    let edge = self.graph.hit_test_edge(lx, ly, s).cloned();
                    (None, None, edge)
                }
            } else {
                (None, None, None)
            };
            graph_hover_changed |= self.graph.set_hovered_port(hit_port);
            graph_hover_changed |= self.graph.set_hovered(hit_node);
            graph_hover_changed |= self.graph.set_hovered_edge(hit_edge);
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
            if prev_target != next_target {
                self.bump();
            } else if graph_hover_changed {
                self.bump_canvas();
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
        let is_right = button == InspectorMouseButton::Right;

        if let Some(act) = self.popover_on_mouse_button(px, py, pressed, button, session) {
            return act;
        }

        if !pressed {
            self.hover_pos = self
                .contains_point(px, py)
                .then_some((px.max(0.0) as u32, py.max(0.0) as u32));
            if is_left && self.capsule_editor_selecting {
                self.capsule_editor_selecting = false;
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && let Some(drag) = self.graph.take_wire_drag() {
                if let Some(target) = drag.snap_target {
                    let outcome = match drag.anchor_dir {
                        PortDirection::Output => self.graph.connect_ports(
                            session,
                            &drag.anchor_node,
                            &drag.anchor_port,
                            &target.node_id,
                            &target.port,
                        ),
                        PortDirection::Input => self.graph.connect_ports(
                            session,
                            &target.node_id,
                            &target.port,
                            &drag.anchor_node,
                            &drag.anchor_port,
                        ),
                    };
                    return self.finish_graph_edit(outcome);
                }
                let s = self.layout.scale.max(1);
                let dist = (drag.cursor_cx - drag.start_cx).hypot(drag.cursor_cy - drag.start_cy);
                if dist >= 10.0 * s as f32
                    && let Some(bounds) = self.layout.bounds
                {
                    let lx = (px - bounds.x as f64).max(0.0);
                    let ly = (py - bounds.y as f64).max(0.0);
                    if let Some(hit_port) =
                        self.graph.hit_test_port(lx as u32, ly as u32, s).cloned()
                    {
                        let same_socket = hit_port.node_id == drag.anchor_node
                            && hit_port.port == drag.anchor_port
                            && hit_port.direction == drag.anchor_dir;
                        if !same_socket {
                            let msg = if hit_port.direction == drag.anchor_dir {
                                let dir_s = match drag.anchor_dir {
                                    PortDirection::Input => "input",
                                    PortDirection::Output => "output",
                                };
                                format!(
                                    "cannot connect {dir_s} `{}.{}` to {dir_s} `{}.{}`",
                                    drag.anchor_node,
                                    drag.anchor_port,
                                    hit_port.node_id,
                                    hit_port.port
                                )
                            } else {
                                format!(
                                    "type mismatch: `{}.{}` ({}) vs `{}.{}` ({})",
                                    drag.anchor_node,
                                    drag.anchor_port,
                                    drag.anchor_ty,
                                    hit_port.node_id,
                                    hit_port.port,
                                    hit_port.ty
                                )
                            };
                            return self.finish_graph_edit(GraphEditOutcome::Rejected(msg));
                        }
                    }
                    let world_pos = self.graph.screen_to_world(lx, ly, s);
                    let (cx, cy) = self.graph.panel_to_canvas(lx as u32, ly as u32).unwrap_or((
                        drag.cursor_cx.max(0.0) as u32,
                        drag.cursor_cy.max(0.0) as u32,
                    ));
                    let ctx = WireSpawnContext {
                        anchor_node: drag.anchor_node,
                        anchor_port: drag.anchor_port,
                        anchor_ty: drag.anchor_ty,
                        anchor_norm_ty: drag.anchor_norm_ty,
                        anchor_dir: drag.anchor_dir,
                        anchor_is_draft: drag.anchor_is_draft,
                    };
                    self.graph
                        .open_picker(session, cx, cy, world_pos, Some(ctx));
                    self.bump();
                    return InspectorAction::Consumed;
                }
                self.graph.select(Some(drag.anchor_node));
                self.param_scroll = 0;
                self.kernel_scroll = 0;
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_right && self.graph.wire_cut().is_some() {
                if let Some(outcome) = self.graph.finish_wire_cut(session) {
                    return self.finish_graph_edit(outcome);
                }
                self.bump_canvas();
                return InspectorAction::Consumed;
            }
            if is_left && let Some(bs) = self.graph.box_select() {
                let s = self.layout.scale.max(1) as f32;
                let dist = (bs.cur_cx - bs.start_cx).hypot(bs.cur_cy - bs.start_cy);
                if dist < 4.0 * s {
                    self.graph.cancel_box_select();
                    if !bs.additive {
                        self.graph.clear_click_history();
                        self.graph.select(None);
                        self.param_scroll = 0;
                        self.kernel_scroll = 0;
                    }
                } else {
                    self.graph.finish_box_select();
                    self.param_scroll = 0;
                    self.kernel_scroll = 0;
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            // Release of Middle-Mouse or Space+Left canvas pan: end pan cleanly with no selection side effect.
            if (is_middle || is_left) && self.graph_drag.as_ref().is_some_and(|d| d.middle_pan) {
                self.graph_drag = None;
                self.bump_canvas();
                return InspectorAction::Consumed;
            }
            if is_left && let Some(sp) = self.splitter_drag.take() {
                if !sp.moved {
                    let now = clock_now();
                    let is_double = now.is_some_and(|now| {
                        self.last_splitter_click
                            .is_some_and(|at| now.since(at) <= Duration::from_millis(360))
                    });
                    if is_double {
                        self.last_splitter_click = None;
                        match sp.kind {
                            SplitterKind::Graph => self.toggle_graph_params(),
                            SplitterKind::Capsule => {
                                self.capsule_split_ratio = 0.31;
                                self.bump();
                            }
                            SplitterKind::Debug => {
                                self.debug_split_ratio = 0.52;
                                self.bump();
                            }
                            SplitterKind::Session => {
                                self.session_split_ratio = 0.52;
                                self.bump();
                            }
                        }
                    } else {
                        self.last_splitter_click = now;
                        self.bump();
                    }
                } else {
                    self.bump();
                }
                return InspectorAction::Consumed;
            }
            if is_left && let Some(resize) = self.panel_resize.take() {
                if resize.collapse_imminent {
                    match resize.edge {
                        ResizeEdge::Top => {
                            self.bottom_h_logical = Some(120.0);
                        }
                        ResizeEdge::Left | ResizeEdge::Right => {
                            self.side_w_logical = 200.0;
                        }
                        ResizeEdge::BottomRight => {}
                    }
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && let Some(drag) = self.panel_drag.take() {
                if drag.moved {
                    self.maximized = false;
                    self.dock = drag.snap_preview.unwrap_or(InspectorDock::Float);
                    self.graph.request_fit();
                } else {
                    let now = clock_now();
                    let is_double = now.is_some_and(|now| {
                        self.last_header_click
                            .is_some_and(|at| now.since(at) <= Duration::from_millis(360))
                    });
                    if is_double {
                        self.last_header_click = None;
                        self.maximized = !self.maximized;
                        self.graph.request_fit();
                    } else {
                        self.last_header_click = now;
                    }
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left
                && self.graph_drag.as_ref().is_some_and(|d| !d.middle_pan)
                && let Some(drag) = self.graph_drag.take()
            {
                self.graph.set_node_dragging(false);
                let splice_edge = self.graph.take_splice_target();
                if !drag.moved {
                    match drag.node_id {
                        Some(id) => {
                            if self.shift_held {
                                self.graph.toggle_select(id);
                                self.param_scroll = 0;
                                self.kernel_scroll = 0;
                            } else {
                                let is_double = self.graph.record_click(&id);
                                if let Some(pfx) = id.strip_prefix("grp:") {
                                    if is_double {
                                        self.graph.expand_group(pfx);
                                    } else {
                                        self.auto_focus_tool_for_node(session, &id);
                                        self.graph.select(Some(id));
                                    }
                                    self.param_scroll = 0;
                                    self.kernel_scroll = 0;
                                } else if id.starts_with("out:") {
                                    self.graph.select(Some(id));
                                    self.param_scroll = 0;
                                    self.kernel_scroll = 0;
                                    if is_double {
                                        self.bump();
                                        return InspectorAction::SelectPreviewNode(None);
                                    }
                                } else if id.starts_with("in:") {
                                    self.graph.select(Some(id));
                                    self.param_scroll = 0;
                                    self.kernel_scroll = 0;
                                } else {
                                    self.graph.select(Some(id.clone()));
                                    self.auto_focus_tool_for_node(session, &id);
                                    self.param_scroll = 0;
                                    self.kernel_scroll = 0;
                                    if is_double {
                                        let next_pv = if self.last_preview_node.as_deref()
                                            == Some(id.as_str())
                                        {
                                            None
                                        } else {
                                            Some(id)
                                        };
                                        self.bump();
                                        return InspectorAction::SelectPreviewNode(next_pv);
                                    }
                                }
                            }
                        }
                        None => {
                            self.graph.clear_click_history();
                            self.graph.select(None);
                            self.param_scroll = 0;
                            self.kernel_scroll = 0;
                        }
                    }
                    self.bump();
                } else if let (Some(id), Some(edge)) = (drag.node_id, splice_edge) {
                    let out = self.graph.splice_node_onto_edge(session, &id, &edge);
                    return self.finish_graph_edit(out);
                } else {
                    self.bump_canvas();
                }
                return InspectorAction::Consumed;
            }
            if is_left && self.opacity_drag.take().is_some() {
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && self.scroll_drag.take().is_some() {
                self.bump();
                return InspectorAction::Consumed;
            }
            if is_left && let Some(drag) = self.scrub.take() {
                if !drag.moved {
                    let cur_parent = match &drag.node {
                        Some(nid) => current_node_param_value(session, nid, &drag.name)
                            .unwrap_or_else(|| drag.start_value.clone()),
                        None => current_param_value(session, &drag.name)
                            .unwrap_or_else(|| drag.start_value.clone()),
                    };
                    let cur =
                        resolve_field_value(&cur_parent, drag.record_field).unwrap_or(cur_parent);
                    let text = format_edit_value(&cur, drag.component);
                    let cursor = text.chars().count();
                    self.param_edit = Some(ParamInlineEdit {
                        node: drag.node,
                        name: drag.name,
                        record_field: drag.record_field,
                        component: drag.component,
                        input: text,
                        cursor,
                    });
                    self.cmd_focused = false;
                } else if let Some(nid) = drag.node
                    && drag.current_value != drag.start_value
                {
                    let out = self.graph.set_node_literal_param(
                        session,
                        &nid,
                        &drag.name,
                        drag.current_value,
                    );
                    return self.finish_graph_edit(out);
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
                self.bump_canvas();
            }
            return InspectorAction::Consumed;
        }

        if is_right {
            if matches!(self.layout.hit_test(ux, uy), Some(HitTarget::GlassOpacity)) {
                self.set_glass_opacity(super::DEFAULT_GLASS_OPACITY);
                return InspectorAction::Consumed;
            }
            // Right-click on any editable parameter widget resets it cleanly to its authored default
            // (and on an expanded Record child field, resets only that single field).
            if let Some(hit) = self.layout.hit_test(ux, uy).cloned() {
                match hit {
                    HitTarget::RecordFieldToggleBool { node, name, field }
                    | HitTarget::RecordFieldStepInt {
                        node, name, field, ..
                    }
                    | HitTarget::RecordFieldScrub {
                        node, name, field, ..
                    } => {
                        let parent_cur = match node.as_deref() {
                            Some(nid) => current_node_param_value(session, nid, &name),
                            None => current_param_value(session, &name),
                        };
                        let parent_def = match node.as_deref() {
                            Some(nid) => session.graph().and_then(|g| {
                                let n = g.nodes.iter().find(|n| &*n.id.0 == nid)?;
                                session.runtime().kernel(&n.kernel).and_then(|kv| {
                                    kv.manifest()
                                        .params
                                        .iter()
                                        .find(|p| p.name == name)
                                        .map(|p| p.default.clone())
                                })
                            }),
                            None => session.graph().and_then(|g| {
                                g.params
                                    .iter()
                                    .find(|p| p.name == name)
                                    .map(|p| p.default.clone())
                            }),
                        };
                        if let (Some(cur), Some(def)) = (parent_cur, parent_def)
                            && let Some(def_child) = resolve_field_value(&def, Some(field))
                            && let Some(next_parent) = replace_record_field(&cur, field, def_child)
                            && value_differs_from_default(&next_parent, &cur)
                        {
                            return self.apply_popover_value(
                                node.as_deref(),
                                &name,
                                next_parent,
                                true,
                                session,
                            );
                        }
                        return InspectorAction::Consumed;
                    }
                    HitTarget::ParamScrub { name, .. }
                    | HitTarget::ParamToggleBool(name)
                    | HitTarget::ParamStepInt { name, .. }
                    | HitTarget::ParamSetInt { name, .. }
                    | HitTarget::ParamOpenDropdown {
                        node: None, name, ..
                    }
                    | HitTarget::ParamOpenColor {
                        node: None, name, ..
                    }
                    | HitTarget::ParamOpenXyPad {
                        node: None, name, ..
                    }
                    | HitTarget::ParamOpenDirSphere {
                        node: None, name, ..
                    }
                    | HitTarget::ParamOpenMatrix {
                        node: None, name, ..
                    }
                    | HitTarget::ParamToggleFlag {
                        node: None, name, ..
                    } => {
                        let default_val = session.graph().and_then(|g| {
                            g.params
                                .iter()
                                .find(|p| p.name == name)
                                .map(|p| p.default.clone())
                        });
                        if let Some(val) = default_val
                            && current_param_value(session, &name)
                                .is_some_and(|cur| value_differs_from_default(&cur, &val))
                            && session.set_param(&name, val.clone()).is_ok()
                        {
                            self.sync_popover_value(None, &name, &val);
                            self.bump();
                            return InspectorAction::ParamChanged { name, value: val };
                        }
                        return InspectorAction::Consumed;
                    }
                    HitTarget::NodeParamScrub { node, name, .. }
                    | HitTarget::NodeParamToggleBool { node, name }
                    | HitTarget::NodeParamStepInt { node, name, .. }
                    | HitTarget::NodeParamSetInt { node, name, .. }
                    | HitTarget::ParamOpenDropdown {
                        node: Some(node),
                        name,
                        ..
                    }
                    | HitTarget::ParamOpenColor {
                        node: Some(node),
                        name,
                        ..
                    }
                    | HitTarget::ParamOpenXyPad {
                        node: Some(node),
                        name,
                        ..
                    }
                    | HitTarget::ParamOpenDirSphere {
                        node: Some(node),
                        name,
                        ..
                    }
                    | HitTarget::ParamOpenMatrix {
                        node: Some(node),
                        name,
                        ..
                    }
                    | HitTarget::ParamToggleFlag {
                        node: Some(node),
                        name,
                        ..
                    } => {
                        let out = self.graph.reset_node_literal_param(session, &node, &name);
                        if let Some(val) = current_node_param_value(session, &node, &name) {
                            self.sync_popover_value(Some(&node), &name, &val);
                        }
                        return self.finish_graph_edit(out);
                    }
                    _ => {}
                }
            }
            if self.graph.cancel_wire_drag() || self.graph.cancel_box_select() {
                self.bump_canvas();
                return InspectorAction::Consumed;
            }
            if self.open
                && self.tab == InspectorTab::Graph
                && !self.graph_canvas_collapsed
                && matches!(self.layout.hit_test(ux, uy), Some(HitTarget::GraphCanvas))
                && let Some(bounds) = self.layout.bounds
            {
                let lx = ux.saturating_sub(bounds.x);
                let ly = uy.saturating_sub(bounds.y);
                if self.ctrl_held {
                    self.graph.begin_wire_cut(lx as f64, ly as f64);
                    self.bump_canvas();
                    return InspectorAction::Consumed;
                }
                self.graph.close_picker();
                self.graph.close_context_menu();
                let s = self.layout.scale.max(1);
                let world_pos = self.graph.screen_to_world(lx as f64, ly as f64, s);
                if let Some((cx, cy)) = self.graph.panel_to_canvas(lx, ly) {
                    if let Some(port) = self.graph.hit_test_port(lx, ly, s).cloned() {
                        let mut items = Vec::new();
                        match port.direction {
                            PortDirection::Input => {
                                if !port.is_state
                                    && let Some((from_port, to_port)) = self
                                        .graph
                                        .suggest_self_loop_ports(&port.node_id, Some(&port.port))
                                {
                                    items.push(ContextMenuItem {
                                        label: format!("loop <~ {from_port}"),
                                        accent: false,
                                        action: ContextMenuAction::LoopBack {
                                            node: port.node_id.clone(),
                                            from_port,
                                            to_port,
                                        },
                                    });
                                }
                                if port.bound {
                                    items.push(ContextMenuItem {
                                        label: format!("disconnect {}", port.port),
                                        accent: true,
                                        action: ContextMenuAction::DisconnectInput {
                                            node: port.node_id.clone(),
                                            port: port.port.clone(),
                                        },
                                    });
                                }
                            }
                            PortDirection::Output => {
                                if !port.is_draft && !port.node_id.starts_with("out:") {
                                    items.push(ContextMenuItem {
                                        label: "set as primary output".to_owned(),
                                        accent: false,
                                        action: ContextMenuAction::SetAsOutput {
                                            node: port.node_id.clone(),
                                            port: port.port.clone(),
                                        },
                                    });
                                }
                            }
                        }
                        if !port.is_draft
                            && !port.node_id.starts_with("in:")
                            && !port.node_id.starts_with("out:")
                        {
                            items.push(ContextMenuItem {
                                label: "inspect kernel".to_owned(),
                                accent: false,
                                action: ContextMenuAction::InspectKernel(port.node_id.clone()),
                            });
                        }
                        if items.is_empty() {
                            self.graph.open_picker(session, cx, cy, world_pos, None);
                        } else {
                            self.graph.open_context_menu(GraphContextMenu::new(
                                cx,
                                cy,
                                format!("{}.{} : {}", port.node_id, port.port, port.ty),
                                items,
                            ));
                        }
                        self.bump();
                        return InspectorAction::Consumed;
                    }
                    if let Some(node_hit) = self.graph.hit_test_node(lx, ly).cloned() {
                        if !self.graph.is_selected(&node_hit.id) {
                            self.graph.select(Some(node_hit.id.clone()));
                        }
                        let multi_count = self.graph.selected_set().len();
                        let mut items = Vec::new();
                        match node_hit.kind {
                            GraphNodeKind::Node => {
                                let is_pv =
                                    self.last_preview_node.as_deref() == Some(node_hit.id.as_str());
                                items.push(ContextMenuItem {
                                    label: if is_pv {
                                        "stop preview".to_owned()
                                    } else {
                                        "preview node output".to_owned()
                                    },
                                    accent: false,
                                    action: ContextMenuAction::PreviewNode(if is_pv {
                                        None
                                    } else {
                                        Some(node_hit.id.clone())
                                    }),
                                });
                                if let Some(out_port) = self.graph.primary_output_port(&node_hit.id)
                                {
                                    items.push(ContextMenuItem {
                                        label: "set as primary output".to_owned(),
                                        accent: false,
                                        action: ContextMenuAction::SetAsOutput {
                                            node: node_hit.id.clone(),
                                            port: out_port,
                                        },
                                    });
                                }
                                items.push(ContextMenuItem {
                                    label: "inspect kernel".to_owned(),
                                    accent: false,
                                    action: ContextMenuAction::InspectKernel(node_hit.id.clone()),
                                });
                                if let Some((from_port, to_port)) =
                                    self.graph.suggest_self_loop_ports(&node_hit.id, None)
                                {
                                    items.push(ContextMenuItem {
                                        label: format!("enable <~ ({to_port} <~ {from_port})"),
                                        accent: false,
                                        action: ContextMenuAction::LoopBack {
                                            node: node_hit.id.clone(),
                                            from_port,
                                            to_port,
                                        },
                                    });
                                }
                                if multi_count > 1 {
                                    items.push(ContextMenuItem {
                                        label: "align horizontal".to_owned(),
                                        accent: false,
                                        action: ContextMenuAction::AlignSelected {
                                            horizontal: true,
                                        },
                                    });
                                    items.push(ContextMenuItem {
                                        label: "align vertical".to_owned(),
                                        accent: false,
                                        action: ContextMenuAction::AlignSelected {
                                            horizontal: false,
                                        },
                                    });
                                }
                                items.push(ContextMenuItem {
                                    label: if multi_count > 1 {
                                        "focus selection (f)".to_owned()
                                    } else {
                                        "focus node (f)".to_owned()
                                    },
                                    accent: false,
                                    action: ContextMenuAction::FocusSelection,
                                });
                                if !node_hit.id.contains('.') {
                                    items.push(ContextMenuItem {
                                        label: if multi_count > 1 {
                                            format!("duplicate {multi_count} nodes (ctrl+d)")
                                        } else {
                                            "duplicate node (ctrl+d)".to_owned()
                                        },
                                        accent: false,
                                        action: ContextMenuAction::DuplicateSelected,
                                    });
                                    items.push(ContextMenuItem {
                                        label: if multi_count > 1 {
                                            format!("delete {multi_count} selected")
                                        } else {
                                            "delete node (bypass)".to_owned()
                                        },
                                        accent: true,
                                        action: if multi_count > 1 {
                                            ContextMenuAction::DeleteSelected
                                        } else {
                                            ContextMenuAction::DeleteNode(node_hit.id.clone())
                                        },
                                    });
                                }
                            }
                            GraphNodeKind::Draft => {
                                items.push(ContextMenuItem {
                                    label: "duplicate draft (ctrl+d)".to_owned(),
                                    accent: false,
                                    action: ContextMenuAction::DuplicateSelected,
                                });
                                items.push(ContextMenuItem {
                                    label: if multi_count > 1 {
                                        format!("delete {multi_count} selected")
                                    } else {
                                        "delete draft".to_owned()
                                    },
                                    accent: true,
                                    action: if multi_count > 1 {
                                        ContextMenuAction::DeleteSelected
                                    } else {
                                        ContextMenuAction::DeleteNode(node_hit.id.clone())
                                    },
                                });
                            }
                            GraphNodeKind::Subgraph => {
                                if let Some(pfx) = node_hit.id.strip_prefix("grp:") {
                                    items.push(ContextMenuItem {
                                        label: format!("expand {pfx}.*"),
                                        accent: false,
                                        action: ContextMenuAction::ExpandGroup(pfx.to_owned()),
                                    });
                                }
                            }
                            GraphNodeKind::Input => {
                                if let Some(out_port) = self.graph.primary_output_port(&node_hit.id)
                                {
                                    items.push(ContextMenuItem {
                                        label: "set as primary output".to_owned(),
                                        accent: false,
                                        action: ContextMenuAction::SetAsOutput {
                                            node: node_hit.id.clone(),
                                            port: out_port,
                                        },
                                    });
                                }
                            }
                            GraphNodeKind::Output => {
                                items.push(ContextMenuItem {
                                    label: "show final output".to_owned(),
                                    accent: false,
                                    action: ContextMenuAction::PreviewNode(None),
                                });
                            }
                        }
                        if !items.is_empty() {
                            self.graph.open_context_menu(GraphContextMenu::new(
                                cx,
                                cy,
                                node_hit.id,
                                items,
                            ));
                            self.bump();
                            return InspectorAction::Consumed;
                        }
                    }
                    if let Some(edge) = self.graph.hit_test_edge(lx, ly, s).cloned() {
                        let items = vec![ContextMenuItem {
                            label: format!("disconnect {}.{}", edge.to_node, edge.to_port),
                            accent: true,
                            action: ContextMenuAction::DisconnectInput {
                                node: edge.to_node.clone(),
                                port: edge.to_port.clone(),
                            },
                        }];
                        self.graph.open_context_menu(GraphContextMenu::new(
                            cx,
                            cy,
                            format!("{}.{} -> {}", edge.from_node, edge.from_port, edge.to_node),
                            items,
                        ));
                        self.bump();
                        return InspectorAction::Consumed;
                    }
                    self.graph.open_picker(session, cx, cy, world_pos, None);
                    self.bump();
                }
            }
            return InspectorAction::Consumed;
        }

        if !is_left {
            return InspectorAction::Consumed;
        }

        // Handle active Node Picker or Context Menu clicks before normal canvas hit-testing.
        if self.open && self.tab == InspectorTab::Graph && !self.graph_canvas_collapsed {
            if self.graph.picker().is_some() {
                if let Some(bounds) = self.layout.bounds
                    && let Some((cx, cy)) = self
                        .graph
                        .panel_to_canvas(ux.saturating_sub(bounds.x), uy.saturating_sub(bounds.y))
                    && let Some(picker) = self.graph.picker_mut()
                {
                    match picker.on_click(cx, cy) {
                        PickerClick::Pick {
                            spec,
                            world_pos,
                            wire_ctx,
                        } => {
                            self.graph.close_picker();
                            let out = self.graph.add_catalog_node(
                                session,
                                *spec,
                                world_pos,
                                wire_ctx.map(|w| *w),
                            );
                            return self.finish_graph_edit(out);
                        }
                        PickerClick::Inside => {
                            self.bump_canvas();
                            return InspectorAction::Consumed;
                        }
                        PickerClick::Outside => {}
                    }
                }
                self.graph.close_picker();
                self.bump();
                return InspectorAction::Consumed;
            }
            if self.graph.context_menu().is_some() {
                if let Some(bounds) = self.layout.bounds
                    && let Some((cx, cy)) = self
                        .graph
                        .panel_to_canvas(ux.saturating_sub(bounds.x), uy.saturating_sub(bounds.y))
                    && let Some(action) = self
                        .graph
                        .context_menu()
                        .and_then(|menu| menu.on_click(cx, cy))
                {
                    self.graph.close_context_menu();
                    return self.execute_context_menu_action(action, session);
                }
                self.graph.close_context_menu();
                self.bump();
                return InspectorAction::Consumed;
            }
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
                | HitTarget::ToggleSessionScope
                | HitTarget::SolveToggleCollapse
                | HitTarget::SolveDismiss
                | HitTarget::SolveApplyCandidate(_)
                | HitTarget::SolveCompareBranch(_)
                | HitTarget::StopAgent
                | HitTarget::SelectLiveAgent(_)
                | HitTarget::CmdLogArea
                | HitTarget::SelectProtocolEvent(_)
                | HitTarget::CopyProtocolEvent(_)
                | HitTarget::SelectMention(_)
                | HitTarget::CopyMention(_)
                | HitTarget::DetailCardArea
                | HitTarget::CopyMcp
                | HitTarget::StartServe
                | HitTarget::SetDock(_)
                | HitTarget::ToggleDockBlend
                | HitTarget::GlassOpacity
                | HitTarget::CycleTheme
                | HitTarget::ToggleMaximize
                | HitTarget::HeaderDrag
                | HitTarget::ResizeEdge(_)
                | HitTarget::PaneSplitter {
                    kind: SplitterKind::Session,
                    ..
                }
                | HitTarget::Scrollbar(
                    ScrollKind::SessionStream
                        | ScrollKind::SessionDetail
                        | ScrollKind::CmdSuggestions
                )
        ) && self.cmd_focused
        {
            self.cmd_focused = false;
            self.bump();
        }

        if !matches!(
            target,
            HitTarget::ToggleSearch
                | HitTarget::SearchInputBox
                | HitTarget::SearchPrev
                | HitTarget::SearchNext
                | HitTarget::CloseSearch
        ) && self.search_focused
        {
            self.search_focused = false;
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
            HitTarget::ToggleDockBlend => {
                self.toggle_dock_blend();
                InspectorAction::Consumed
            }
            HitTarget::CycleTheme => {
                self.cycle_theme();
                InspectorAction::Consumed
            }
            HitTarget::GlassOpacity => {
                if let Some((rect, _)) = self
                    .layout
                    .hits
                    .iter()
                    .find(|(_, t)| matches!(t, HitTarget::GlassOpacity))
                    .cloned()
                {
                    self.opacity_drag = Some((rect.x, rect.w));
                    let next = self.opacity_from_x(px, rect.x, rect.w);
                    self.set_glass_opacity(next);
                }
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
                let s_u32 = self.layout.scale.max(1);
                let s = s_u32 as f32;
                let (_, _, dw, dh) = self.drawer_rect(self.last_win.0, self.last_win.1, s_u32);
                let (cur_w, cur_h) = if dw > 0 && dh > 0 {
                    (dw as f32 / s, dh as f32 / s)
                } else {
                    (self.float_w_logical, self.float_h_logical)
                };
                self.panel_resize = Some(PanelResize {
                    edge,
                    start_px: px,
                    start_py: py,
                    start_w_logical: cur_w,
                    start_h_logical: cur_h,
                    collapse_imminent: false,
                });
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::Tab(tab) => {
                if tab == InspectorTab::Capsule && self.tab != InspectorTab::Capsule {
                    self.invalidate_disk_capsule_cache();
                }
                self.tab = tab;
                self.param_popover = None;
                self.search_match_idx = 0;
                self.cmd_focused = tab == InspectorTab::Session && !self.search_focused;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ToggleSearch => {
                self.toggle_search();
                InspectorAction::Consumed
            }
            HitTarget::SearchInputBox => {
                self.search_open = true;
                self.search_focused = true;
                self.cmd_focused = false;
                self.param_edit = None;
                self.search_cursor = self.search_query.chars().count();
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SearchPrev => {
                self.step_search(session, false, true);
                InspectorAction::Consumed
            }
            HitTarget::SearchNext => {
                self.step_search(session, true, true);
                InspectorAction::Consumed
            }
            HitTarget::CloseSearch => {
                self.close_search();
                InspectorAction::Consumed
            }
            HitTarget::ActionFork => InspectorAction::ForkCapsule,
            HitTarget::ToggleCapsuleTree => {
                self.toggle_capsule_tree();
                InspectorAction::Consumed
            }
            HitTarget::ToggleCapsuleGroup(group_id) => {
                self.toggle_capsule_group(group_id);
                InspectorAction::Consumed
            }
            HitTarget::SelectCapsuleItem(rel) => {
                let now = clock_now();
                let is_double = now.is_some_and(|t| {
                    self.last_tree_click.as_ref().is_some_and(|(at, prev)| {
                        prev == &rel && t.since(*at) <= Duration::from_millis(360)
                    })
                });
                if self.selected_capsule_item.as_deref() != Some(rel.as_str()) {
                    if self
                        .capsule_editor
                        .as_ref()
                        .is_some_and(|ed| ed.relative != rel)
                        && let Some(ed) = self.capsule_editor.take()
                    {
                        if ed.is_dirty() {
                            self.capsule_drafts.insert(ed.relative.clone(), ed);
                        }
                        self.capsule_editor_selecting = false;
                    }
                    self.selected_capsule_item = Some(rel.clone());
                    self.capsule_view_scroll = 0;
                    self.search_match_idx = 0;
                    if self.capsule_editor.is_none()
                        && let Some(draft) = self.capsule_drafts.remove(&rel)
                    {
                        self.capsule_editor = Some(draft);
                    }
                    if self.search_open && !self.search_query.trim().is_empty() {
                        self.step_capsule_search(true, false);
                    }
                    self.bump();
                } else if is_double && self.capsule_editor.is_none() {
                    self.last_tree_click = None;
                    let _ = self.start_capsule_edit(session);
                    return InspectorAction::Consumed;
                }
                self.last_tree_click = now.map(|t| (t, rel));
                InspectorAction::Consumed
            }
            HitTarget::CopyCapsuleItem => match self.selected_capsule_text() {
                Some(text) => InspectorAction::CopyText(text),
                None => InspectorAction::Consumed,
            },
            HitTarget::CapsuleStartEdit => {
                let _ = self.start_capsule_edit(session);
                InspectorAction::Consumed
            }
            HitTarget::CapsuleApplyEdit => self.apply_capsule_edits(session),
            HitTarget::CapsuleRevertEdit => {
                if let Some(ed) = &mut self.capsule_editor {
                    let rel = ed.relative.clone();
                    ed.revert();
                    self.capsule_drafts.remove(&rel);
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::CapsuleCloseEdit => {
                if let Some(mut ed) = self.capsule_editor.take() {
                    if ed.is_dirty() && !ed.warn_discard {
                        ed.warn_discard = true;
                        ed.status_warn = true;
                        ed.status_ok = Some(
                            "unsaved changes · Ctrl+S apply · click × or Esc again to discard"
                                .to_owned(),
                        );
                        self.capsule_editor = Some(ed);
                    } else {
                        self.capsule_drafts.remove(&ed.relative);
                        self.capsule_editor_selecting = false;
                    }
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::CapsuleEditorDiagnostic => {
                self.search_focused = false;
                self.cmd_focused = false;
                if let Some(ed) = &mut self.capsule_editor
                    && let Some(line) = ed.error_line
                {
                    let col = ed.error_col;
                    ed.jump_to_line_col(line, col);
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::CapsuleEditorArea => {
                self.search_focused = false;
                self.cmd_focused = false;
                let now = clock_now();
                let streak = match (now, self.last_editor_click) {
                    (Some(t), Some((at, lx, ly, prev_count)))
                        if t.since(at) <= Duration::from_millis(360)
                            && ux.abs_diff(lx) <= 6
                            && uy.abs_diff(ly) <= 6 =>
                    {
                        (prev_count % 3) + 1
                    }
                    _ => 1,
                };
                self.last_editor_click = now.map(|t| (t, ux, uy, streak));
                if let Some(ed) = &mut self.capsule_editor {
                    let handled = match streak {
                        2 => {
                            self.capsule_editor_selecting = false;
                            ed.select_word_at(ux, uy)
                        }
                        3 => {
                            self.capsule_editor_selecting = false;
                            ed.select_line_at(ux, uy)
                        }
                        _ => {
                            let ok = ed.click_at(ux, uy, self.shift_held);
                            self.capsule_editor_selecting = ok;
                            ok
                        }
                    };
                    if handled {
                        self.bump();
                    }
                }
                InspectorAction::Consumed
            }
            HitTarget::ToggleCodeFold {
                doc_hash,
                start_line,
            } => {
                self.toggle_code_fold(doc_hash, start_line);
                InspectorAction::Consumed
            }
            HitTarget::ToggleCodeFoldAll(doc_hash) => {
                self.toggle_code_fold_all(doc_hash);
                InspectorAction::Consumed
            }
            HitTarget::CapsuleTreeArea | HitTarget::GraphKernelArea => InspectorAction::Consumed,
            HitTarget::CapsuleContentArea => {
                let now = clock_now();
                let is_double = now.is_some_and(|t| {
                    self.last_code_view_click.is_some_and(|(at, lx, ly)| {
                        t.since(at) <= Duration::from_millis(360)
                            && ux.abs_diff(lx) <= 6
                            && uy.abs_diff(ly) <= 6
                    })
                });
                if is_double {
                    self.last_code_view_click = None;
                    let clicked_line = self
                        .layout
                        .hits
                        .iter()
                        .find_map(|(r, t)| matches!(t, HitTarget::CapsuleContentArea).then_some(*r))
                        .and_then(|area| {
                            let s = self.layout.scale.max(1);
                            let inner_y = area.y + 5 * s;
                            let line_h = 10 * s;
                            let rel = (uy.saturating_sub(inner_y) / line_h) as usize;
                            let v_idx = self.capsule_view_scroll + rel;
                            self.code_layout_cache
                                .as_ref()
                                .and_then(|c| c.visual_lines.get(v_idx))
                                .map(|vl| vl.src_line)
                        });
                    let _ = self.start_capsule_edit_at(session, clicked_line, None);
                } else {
                    self.last_code_view_click = now.map(|t| (t, ux, uy));
                }
                InspectorAction::Consumed
            }
            HitTarget::SetGraphPane(mode) => {
                self.set_graph_pane_mode(mode);
                InspectorAction::Consumed
            }
            HitTarget::CopySelectedKernel => match self.selected_kernel_text() {
                Some(text) => InspectorAction::CopyText(text),
                None => InspectorAction::Consumed,
            },
            HitTarget::OpenCapsuleItem(rel) => {
                self.open_capsule_item(&rel);
                InspectorAction::Consumed
            }
            HitTarget::EditKernelInCapsule { relative, node_id } => {
                self.edit_capsule_item(session, &relative, node_id.as_deref());
                InspectorAction::Consumed
            }
            HitTarget::GraphCanvas => {
                if self.space_held {
                    self.graph_drag = Some(GraphDrag {
                        node_id: None,
                        middle_pan: true,
                        start_px: px,
                        start_py: py,
                        last_px: px,
                        last_py: py,
                        moved: true,
                    });
                    self.bump_canvas();
                    return InspectorAction::Consumed;
                }
                if let Some(bounds) = self.layout.bounds {
                    let lx = ux.saturating_sub(bounds.x);
                    let ly = uy.saturating_sub(bounds.y);
                    let s = self.layout.scale.max(1);
                    if self.graph.hit_test_hud_fit(lx, ly) {
                        if self.motion.ticked_by_host {
                            self.graph.glide_fit();
                        } else {
                            self.graph.request_fit();
                        }
                        self.bump_canvas();
                        return InspectorAction::Consumed;
                    }
                    if let Some(port) = self.graph.hit_test_port(lx, ly, s).cloned() {
                        self.graph.begin_wire_drag(port);
                        self.bump_canvas();
                        return InspectorAction::Consumed;
                    }
                    if let Some(hit) = self.graph.hit_test_node(lx, ly) {
                        let id = hit.id.clone();
                        if !self.shift_held && !self.graph.is_selected(&id) {
                            self.graph.select(Some(id.clone()));
                        }
                        self.graph_drag = Some(GraphDrag {
                            node_id: Some(id),
                            middle_pan: false,
                            start_px: px,
                            start_py: py,
                            last_px: px,
                            last_py: py,
                            moved: false,
                        });
                        self.bump_canvas();
                        return InspectorAction::Consumed;
                    }
                    if self.touch_mode {
                        // On touch screens, single-finger drag on empty canvas pans cleanly
                        // (tap still deselects when `!moved`, two-finger pinch zooms/pans).
                        self.graph_drag = Some(GraphDrag {
                            node_id: None,
                            middle_pan: false,
                            start_px: px,
                            start_py: py,
                            last_px: px,
                            last_py: py,
                            moved: false,
                        });
                    } else {
                        // Desktop mouse: empty canvas left-drag starts marquee box selection
                        // (Blender / Pixel Composer standard).
                        self.graph
                            .begin_box_select(lx as f64, ly as f64, self.shift_held);
                    }
                    self.bump_canvas();
                    return InspectorAction::Consumed;
                }
                InspectorAction::Consumed
            }
            HitTarget::PaneSplitter { kind, wide } => {
                let start_ratio = match kind {
                    SplitterKind::Capsule => self.capsule_split_ratio,
                    SplitterKind::Graph => self.graph_split_ratio,
                    SplitterKind::Debug => self.debug_split_ratio,
                    SplitterKind::Session => self.session_split_ratio,
                };
                self.splitter_drag = Some(SplitterDrag {
                    kind,
                    wide,
                    start_px: px,
                    start_py: py,
                    start_ratio,
                    span_px: self.layout.split_span.max(120) as f64,
                    moved: false,
                });
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SplitterFold { kind, side } => {
                self.splitter_drag = None;
                self.set_splitter_collapse(kind, side);
                InspectorAction::Consumed
            }
            HitTarget::ToggleGraphParams => {
                self.toggle_graph_params();
                InspectorAction::Consumed
            }
            HitTarget::ToggleGraphCanvasSolo => {
                self.toggle_graph_canvas_solo();
                InspectorAction::Consumed
            }
            HitTarget::GraphLayout(mode) => {
                self.graph.set_mode(mode);
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphFit => {
                if self.motion.ticked_by_host {
                    self.graph.glide_fit();
                } else {
                    self.graph.request_fit();
                }
                self.bump_canvas();
                InspectorAction::Consumed
            }
            HitTarget::BackdropReset => InspectorAction::BackdropReset,
            HitTarget::GraphToggleGroups => {
                self.param_popover = None;
                self.graph.toggle_all_groups();
                self.param_scroll = 0;
                self.kernel_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphToggleLabels => {
                self.graph.toggle_labels();
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphAddNode => {
                if self.graph.picker().is_some() {
                    self.graph.close_picker();
                } else {
                    self.graph.open_picker_centered(session);
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphUndo => {
                let out = self.graph.undo(session);
                self.finish_graph_edit(out)
            }
            HitTarget::GraphRedo => {
                let out = self.graph.redo(session);
                self.finish_graph_edit(out)
            }
            HitTarget::GraphDeleteSelected => {
                let out = self.graph.delete_selected(session);
                self.finish_graph_edit(out)
            }
            HitTarget::GraphSelectNode(node_opt) => {
                self.param_popover = None;
                if let Some(ref nid) = node_opt {
                    self.auto_focus_tool_for_node(session, nid);
                }
                self.graph.select(node_opt);
                self.param_scroll = 0;
                self.kernel_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphExpandGroup(pfx) => {
                self.param_popover = None;
                self.graph.expand_group(&pfx);
                self.param_scroll = 0;
                self.kernel_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ProveNode(id) => match self.prove_nodes(session, Some(&id)) {
                Ok(summary) => InspectorAction::GraphEdited {
                    summary,
                    committed: false,
                },
                Err(err) => InspectorAction::GraphEditRejected(err),
            },
            HitTarget::OptimizeNode(id) => match self.optimize_node_egraph(session, Some(&id)) {
                Ok(summary) => InspectorAction::GraphEdited {
                    summary,
                    committed: true,
                },
                Err(err) => InspectorAction::GraphEditRejected(err),
            },
            HitTarget::TogglePreviewFilter => {
                self.debug_preview_images_only = !self.debug_preview_images_only;
                self.debug_preview_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ToggleProbe => InspectorAction::ToggleProbe,
            HitTarget::UnlockProbe => InspectorAction::UnlockProbe,
            HitTarget::CopyProbeHex(hex) => InspectorAction::CopyText(hex),
            HitTarget::CopyProbeVec4(v4) => InspectorAction::CopyText(v4),
            HitTarget::FieldScopeSlice(delta) => InspectorAction::StepFieldScopeSlice(delta),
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
                    self.selected_mention = None;
                    self.detail_scroll = 0;
                    self.cmd_catalog_forced = false;
                    self.cmd_popup_dismissed = true;
                    self.cmd_navigated = false;
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SelectMention(id) => {
                if self.selected_mention == Some(id) {
                    self.selected_mention = None;
                } else {
                    self.selected_mention = Some(id);
                    self.selected_event = None;
                    self.detail_scroll = 0;
                    self.cmd_catalog_forced = false;
                    self.cmd_popup_dismissed = true;
                    self.cmd_navigated = false;
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::CopyMention(id) => {
                use entelechy_stage::attention::{MentionRole, MentionStatus};
                if let Some(m) = self.mention_cache.iter().find(|rec| rec.id == id) {
                    let text = if m.role == MentionRole::Human
                        && matches!(m.status, MentionStatus::Pending | MentionStatus::Working)
                        && let Some(prog) = &m.progress
                    {
                        prog.strip_prefix("working: replying\n")
                            .unwrap_or(prog.as_str())
                            .to_owned()
                    } else {
                        m.text.clone()
                    };
                    InspectorAction::CopyText(text)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::DetailCardArea => InspectorAction::Consumed,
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
            HitTarget::ToggleParamGroup(group_key) => {
                self.param_popover = None;
                if !self.folded_param_groups.remove(&group_key) {
                    self.folded_param_groups.insert(group_key);
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ToggleRecordParam(rec_key) => {
                self.param_popover = None;
                if !self.expanded_records.remove(&rec_key) {
                    self.expanded_records.insert(rec_key);
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ParamOpenDropdown {
                node,
                name,
                options,
                anchor,
            } => {
                self.open_dropdown_popover(node, name, options, anchor, session);
                InspectorAction::Consumed
            }
            HitTarget::ParamOpenColor { node, name, anchor } => {
                self.open_color_popover(node, name, anchor, session);
                InspectorAction::Consumed
            }
            HitTarget::ParamOpenXyPad { node, name, anchor } => {
                self.open_xy_popover(node, name, anchor, session);
                InspectorAction::Consumed
            }
            HitTarget::ParamOpenDirSphere { node, name, anchor } => {
                self.open_dir_popover(node, name, anchor, session);
                InspectorAction::Consumed
            }
            HitTarget::ParamOpenMatrix { node, name, anchor } => {
                self.open_matrix_popover(node, name, anchor, session);
                InspectorAction::Consumed
            }
            HitTarget::ParamToggleFlag {
                node, name, mask, ..
            } => {
                let cur = match node.as_deref() {
                    Some(nid) => current_node_param_value(session, nid, &name),
                    None => current_param_value(session, &name),
                };
                let next = match cur {
                    Some(Value::Int(i)) => Some(Value::Int(i ^ (mask as i32))),
                    Some(Value::Long(l)) => Some(Value::Long(l ^ mask)),
                    _ => None,
                };
                if let Some(val) = next {
                    self.apply_popover_value(node.as_deref(), &name, val, true, session)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::RecordFieldToggleBool { node, name, field } => {
                let parent = match node.as_deref() {
                    Some(nid) => current_node_param_value(session, nid, &name),
                    None => current_param_value(session, &name),
                };
                if let Some(parent) = parent
                    && let Some(Value::Bool(b)) = resolve_field_value(&parent, Some(field))
                    && let Some(next) = replace_record_field(&parent, field, Value::Bool(!b))
                {
                    self.apply_popover_value(node.as_deref(), &name, next, true, session)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::RecordFieldStepInt {
                node,
                name,
                field,
                delta,
            } => {
                let parent = match node.as_deref() {
                    Some(nid) => current_node_param_value(session, nid, &name),
                    None => current_param_value(session, &name),
                };
                if let Some(parent) = parent
                    && let Some(child) = resolve_field_value(&parent, Some(field))
                {
                    let next_child = match child {
                        Value::Int(i) => Some(Value::Int(i.saturating_add(delta))),
                        Value::Long(l) => Some(Value::Long(l.saturating_add(i64::from(delta)))),
                        _ => None,
                    };
                    if let Some(nc) = next_child
                        && let Some(next) = replace_record_field(&parent, field, nc)
                    {
                        return self.apply_popover_value(
                            node.as_deref(),
                            &name,
                            next,
                            true,
                            session,
                        );
                    }
                }
                InspectorAction::Consumed
            }
            HitTarget::RecordFieldScrub {
                node,
                name,
                field,
                component,
            } => {
                let cur = match node.as_deref() {
                    Some(nid) => current_node_param_value(session, nid, &name),
                    None => current_param_value(session, &name),
                };
                if let Some(cur) = cur {
                    self.scrub = Some(ScrubDrag {
                        node,
                        name,
                        record_field: Some(field),
                        component,
                        start_x: px,
                        start_value: cur.clone(),
                        current_value: cur,
                        ui_meta: None,
                        moved: false,
                    });
                    self.bump();
                }
                InspectorAction::Consumed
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
                    self.sync_popover_value(None, &name, &val);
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
                            .filter(|p| {
                                overrides
                                    .get(&p.name)
                                    .is_some_and(|v| value_differs_from_default(v, &p.default))
                            })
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
                    self.param_popover = None;
                    self.bump();
                    InspectorAction::ParamsReset(count)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamScrub { name, component } => {
                if let Some(cur) = current_param_value(session, &name) {
                    let ui_meta = self.lookup_param_ui_meta(session, None, &name);
                    self.scrub = Some(ScrubDrag {
                        node: None,
                        name,
                        record_field: None,
                        component,
                        start_x: px,
                        start_value: cur.clone(),
                        current_value: cur,
                        ui_meta,
                        moved: false,
                    });
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::ParamStepInt {
                name,
                delta,
                min,
                max,
            } => {
                let clamp_i32 = |v: i32| {
                    let lo = min.unwrap_or(i32::MIN);
                    let hi = max.unwrap_or(i32::MAX);
                    v.clamp(lo, hi)
                };
                let next = match current_param_value(session, &name) {
                    Some(Value::Int(i)) => Some(Value::Int(clamp_i32(i.saturating_add(delta)))),
                    Some(Value::Long(l)) => {
                        let lo = min.map(i64::from).unwrap_or(i64::MIN);
                        let hi = max.map(i64::from).unwrap_or(i64::MAX);
                        Some(Value::Long(
                            l.saturating_add(i64::from(delta)).clamp(lo, hi),
                        ))
                    }
                    _ => None,
                };
                if let Some(val) = next
                    && session.set_param(&name, val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: val }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamSetInt { name, value, .. } => {
                let next = match current_param_value(session, &name) {
                    Some(Value::Long(_)) => Value::Long(i64::from(value)),
                    _ => Value::Int(value),
                };
                if session.set_param(&name, next.clone()).is_ok() {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: next }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamSetColor { name, rgb } => {
                let r = (f32::from(rgb[0]) / 255.0 * 1000.0).round() / 1000.0;
                let g = (f32::from(rgb[1]) / 255.0 * 1000.0).round() / 1000.0;
                let b = (f32::from(rgb[2]) / 255.0 * 1000.0).round() / 1000.0;
                let next = match current_param_value(session, &name) {
                    Some(Value::Vec4(v)) => Some(Value::Vec4([r, g, b, v[3]])),
                    Some(Value::Vec3(_)) => Some(Value::Vec3([r, g, b])),
                    _ => None,
                };
                if let Some(val) = next
                    && session.set_param(&name, val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: val }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::NodeResetState { node, ports } => {
                #[cfg(feature = "documents")]
                let reset_ok = {
                    let mut ok = 0usize;
                    for (src_node, src_port) in &ports {
                        if session
                            .reset_port(&entelechy_graph::NodeId::from(src_node.as_str()), src_port)
                            .is_ok()
                        {
                            ok += 1;
                        }
                    }
                    ok
                };
                #[cfg(not(feature = "documents"))]
                let reset_ok = {
                    let _ = &ports;
                    0usize
                };
                if reset_ok == 0 {
                    session.reset_state();
                }
                self.bump();
                InspectorAction::GraphEdited {
                    summary: format!("reset state of `{node}`"),
                    committed: false,
                }
            }
            HitTarget::NodeEnableStateLoop {
                node,
                from_port,
                to_port,
            } => {
                let out = self
                    .graph
                    .connect_ports(session, &node, &from_port, &node, &to_port);
                self.finish_graph_edit(out)
            }
            HitTarget::NodeParamToggleBool { node, name } => {
                let next = match current_node_param_value(session, &node, &name) {
                    Some(Value::Bool(b)) => Value::Bool(!b),
                    _ => Value::Bool(true),
                };
                let out = self
                    .graph
                    .set_node_literal_param(session, &node, &name, next);
                self.finish_graph_edit(out)
            }
            HitTarget::NodeParamStepInt {
                node,
                name,
                delta,
                min,
                max,
            } => {
                let clamp_i32 = |v: i32| {
                    let lo = min.unwrap_or(i32::MIN);
                    let hi = max.unwrap_or(i32::MAX);
                    v.clamp(lo, hi)
                };
                let next = match current_node_param_value(session, &node, &name) {
                    Some(Value::Int(i)) => Some(Value::Int(clamp_i32(i.saturating_add(delta)))),
                    Some(Value::Long(l)) => {
                        let lo = min.map(i64::from).unwrap_or(i64::MIN);
                        let hi = max.map(i64::from).unwrap_or(i64::MAX);
                        Some(Value::Long(
                            l.saturating_add(i64::from(delta)).clamp(lo, hi),
                        ))
                    }
                    _ => None,
                };
                if let Some(val) = next {
                    let out = self
                        .graph
                        .set_node_literal_param(session, &node, &name, val);
                    self.finish_graph_edit(out)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::NodeParamSetInt {
                node, name, value, ..
            } => {
                let next = match current_node_param_value(session, &node, &name) {
                    Some(Value::Long(_)) => Value::Long(i64::from(value)),
                    _ => Value::Int(value),
                };
                let out = self
                    .graph
                    .set_node_literal_param(session, &node, &name, next);
                self.finish_graph_edit(out)
            }
            HitTarget::NodeParamSetColor { node, name, rgb } => {
                let r = (f32::from(rgb[0]) / 255.0 * 1000.0).round() / 1000.0;
                let g = (f32::from(rgb[1]) / 255.0 * 1000.0).round() / 1000.0;
                let b = (f32::from(rgb[2]) / 255.0 * 1000.0).round() / 1000.0;
                let next = match current_node_param_value(session, &node, &name) {
                    Some(Value::Vec4(v)) => Some(Value::Vec4([r, g, b, v[3]])),
                    Some(Value::Vec3(_)) => Some(Value::Vec3([r, g, b])),
                    _ => None,
                };
                if let Some(val) = next {
                    let out = self
                        .graph
                        .set_node_literal_param(session, &node, &name, val);
                    self.finish_graph_edit(out)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::NodeParamReset { node, name } => {
                let out = self.graph.reset_node_literal_param(session, &node, &name);
                if let Some(val) = current_node_param_value(session, &node, &name) {
                    self.sync_popover_value(Some(&node), &name, &val);
                } else {
                    self.param_popover = None;
                }
                self.finish_graph_edit(out)
            }
            HitTarget::NodeParamPromote { node, name, ty } => {
                if let Some(cur) = current_node_param_value(session, &node, &name) {
                    let out = self
                        .graph
                        .promote_node_param(session, &node, &name, &ty, cur);
                    self.finish_graph_edit(out)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::NodeParamScrub {
                node,
                name,
                component,
            } => {
                if let Some(cur) = current_node_param_value(session, &node, &name) {
                    let ui_meta = self.lookup_param_ui_meta(session, Some(&node), &name);
                    self.scrub = Some(ScrubDrag {
                        node: Some(node),
                        name,
                        record_field: None,
                        component,
                        start_x: px,
                        start_value: cur.clone(),
                        current_value: cur,
                        ui_meta,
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
                self.selected_mention = None;
                self.detail_scroll = 0;
                self.cmd_scroll_from_bottom = 0;
                self.cmd_focused = true;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ToggleSessionScope => {
                self.session_scope_all = !self.session_scope_all;
                self.cmd_scroll_from_bottom = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SessionFocusBranch(branch) => {
                InspectorAction::SubmitCommand(format!("focus {branch}"))
            }
            HitTarget::SessionToggleCompare(pair) => match pair {
                Some((a, b)) => InspectorAction::SubmitCommand(format!("compare {a} {b}")),
                None => InspectorAction::SubmitCommand("compare off".to_owned()),
            },
            HitTarget::SessionSwapCompare => {
                InspectorAction::SubmitCommand("compare swap".to_owned())
            }
            HitTarget::SolveToggleCollapse => {
                self.solve_card_collapsed = !self.solve_card_collapsed;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SolveDismiss => {
                self.solve_snapshot = None;
                self.solve_card_collapsed = false;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::SolveApplyCandidate(rank) => {
                if let Some(snap) = self.solve_snapshot.clone() {
                    let cand_vals = snap
                        .candidates
                        .iter()
                        .find(|c| c.rank == rank)
                        .map(|c| c.values.as_slice())
                        .unwrap_or(snap.values.as_slice());
                    match crate::solve_ui::apply_solved_values_to_session(session, cand_vals) {
                        Ok(applied) => {
                            let label = applied.join(", ");
                            if let Some(live) = self.solve_snapshot.as_mut() {
                                live.applied_params = applied;
                            }
                            self.push_console_line(
                                super::ConsoleLineKind::Ok,
                                format!("solve #{}: applied {label}", rank + 1),
                            );
                            self.bump();
                            InspectorAction::GraphEdited {
                                summary: format!("solve #{}: applied {label}", rank + 1),
                                committed: false,
                            }
                        }
                        Err(_) => {
                            let text = cand_vals
                                .iter()
                                .map(|(k, v)| format!("{k}={}", crate::solve_ui::fmt_scalar(*v)))
                                .collect::<Vec<_>>()
                                .join("  ");
                            if text.is_empty() {
                                InspectorAction::Consumed
                            } else {
                                InspectorAction::CopyText(text)
                            }
                        }
                    }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::SolveCompareBranch(branch) => {
                InspectorAction::SubmitCommand(format!("compare {branch}"))
            }
            HitTarget::StopAgent => {
                self.cmd_focused = true;
                self.bump();
                InspectorAction::CancelAgent
            }
            HitTarget::SelectLiveAgent(id) => {
                self.selected_mention = Some(id);
                self.selected_event = None;
                self.detail_scroll = 0;
                self.cmd_catalog_forced = false;
                self.cmd_popup_dismissed = true;
                self.cmd_navigated = false;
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
        if drag.kind == ScrollKind::CapsuleContent
            && let Some(ed) = &mut self.capsule_editor
        {
            if ed.set_scroll_y(next, self.layout.capsule_content_visible.max(1)) {
                self.bump();
            }
            return;
        }
        let slot = match drag.kind {
            ScrollKind::CapsuleTree => &mut self.capsule_tree_scroll,
            ScrollKind::CapsuleContent => &mut self.capsule_view_scroll,
            ScrollKind::Params => &mut self.param_scroll,
            ScrollKind::GraphKernel => &mut self.kernel_scroll,
            ScrollKind::DebugNodes => &mut self.debug_preview_scroll,
            ScrollKind::SessionStream => &mut self.cmd_scroll_from_bottom,
            ScrollKind::SessionDetail => &mut self.detail_scroll,
            ScrollKind::CmdSuggestions => &mut self.cmd_suggest_scroll,
        };
        if *slot != next {
            *slot = next;
            if drag.kind == ScrollKind::Params {
                self.param_popover = None;
            }
            self.bump();
        }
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
        self.shift_held = shift;
        let steps = if delta_y > 0.0 {
            1i32
        } else if delta_y < 0.0 {
            -1i32
        } else {
            return InspectorAction::Consumed;
        };

        if let Some(act) = self.popover_on_wheel(px, py, steps, shift, session) {
            return act;
        }

        if matches!(self.layout.hit_test(ux, uy), Some(HitTarget::GlassOpacity)) {
            let next = self.glass_opacity + (steps as f32) * 0.05;
            self.set_glass_opacity(next);
            return InspectorAction::Consumed;
        }

        if self.tab == InspectorTab::Graph {
            if !self.graph_canvas_collapsed {
                if let Some(bounds) = self.layout.bounds
                    && let Some((cx, cy)) = self
                        .graph
                        .panel_to_canvas(ux.saturating_sub(bounds.x), uy.saturating_sub(bounds.y))
                    && let Some(picker) = self.graph.picker_mut()
                    && picker.contains(cx, cy)
                {
                    picker.scroll_by(steps);
                    self.bump_canvas();
                    return InspectorAction::Consumed;
                }
                if matches!(self.layout.hit_test(ux, uy), Some(HitTarget::GraphCanvas))
                    && let Some(bounds) = self.layout.bounds
                {
                    let lx = (px - bounds.x as f64).max(0.0);
                    let ly = (py - bounds.y as f64).max(0.0);
                    self.last_graph_wheel = clock_now();
                    self.graph.zoom_at(lx, ly, steps as f32, self.layout.scale);
                    self.bump_canvas();
                    return InspectorAction::Consumed;
                }
            }
            // Scroll-first ergonomics: plain mouse wheel always scrolls the Params list
            // smoothly without accidentally mutating controls passing beneath the cursor;
            // hold `Alt` (plus optional `Shift` for fine precision) to wheel-nudge a hovered control.
            if self.alt_held {
                if let Some(HitTarget::ParamOpenDropdown {
                    node,
                    name,
                    options,
                    ..
                }) = self.layout.hit_test(ux, uy).cloned()
                    && !options.is_empty()
                {
                    let cur = match node.as_deref() {
                        Some(nid) => current_node_param_value(session, nid, &name),
                        None => current_param_value(session, &name),
                    };
                    if let Some(cur_val) = cur {
                        let cur_i = match cur_val {
                            Value::Int(i) => i,
                            Value::Long(l) => {
                                l.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
                            }
                            _ => options[0].1,
                        };
                        let idx =
                            options.iter().position(|(_, v)| *v == cur_i).unwrap_or(0) as isize;
                        let next_idx =
                            (idx + steps as isize).clamp(0, (options.len() - 1) as isize) as usize;
                        let next_i = options[next_idx].1;
                        let next_val = match cur_val {
                            Value::Long(_) => Value::Long(i64::from(next_i)),
                            _ => Value::Int(next_i),
                        };
                        if let Some(nid) = node {
                            let out = self
                                .graph
                                .set_node_literal_param(session, &nid, &name, next_val);
                            return self.finish_graph_edit(out);
                        }
                        if session.set_param(&name, next_val.clone()).is_ok() {
                            self.bump();
                            return InspectorAction::ParamChanged {
                                name,
                                value: next_val,
                            };
                        }
                    }
                    return InspectorAction::Consumed;
                }
                if let Some(HitTarget::ParamSetInt { name, .. }) =
                    self.layout.hit_test(ux, uy).cloned()
                    && let Some(cur) = current_param_value(session, &name)
                {
                    let ui_meta = self.lookup_param_ui_meta(session, None, &name);
                    if let Some(next_val) = nudge_value(&cur, None, steps, shift, ui_meta.as_ref())
                        && session.set_param(&name, next_val.clone()).is_ok()
                    {
                        self.bump();
                        return InspectorAction::ParamChanged {
                            name,
                            value: next_val,
                        };
                    }
                    return InspectorAction::Consumed;
                }
                if let Some(HitTarget::NodeParamSetInt { node, name, .. }) =
                    self.layout.hit_test(ux, uy).cloned()
                    && let Some(cur) = current_node_param_value(session, &node, &name)
                {
                    let ui_meta = self.lookup_param_ui_meta(session, Some(&node), &name);
                    if let Some(next_val) = nudge_value(&cur, None, steps, shift, ui_meta.as_ref())
                    {
                        let out = self
                            .graph
                            .set_node_literal_param(session, &node, &name, next_val);
                        return self.finish_graph_edit(out);
                    }
                    return InspectorAction::Consumed;
                }
                if let Some(HitTarget::ParamScrub { name, component }) =
                    self.layout.hit_test(ux, uy).cloned()
                    && let Some(cur) = current_param_value(session, &name)
                {
                    let ui_meta = self.lookup_param_ui_meta(session, None, &name);
                    if let Some(next_val) =
                        nudge_value(&cur, component, steps, shift, ui_meta.as_ref())
                        && session.set_param(&name, next_val.clone()).is_ok()
                    {
                        self.bump();
                        return InspectorAction::ParamChanged {
                            name,
                            value: next_val,
                        };
                    }
                }
                if let Some(HitTarget::RecordFieldScrub {
                    node,
                    name,
                    field,
                    component,
                }) = self.layout.hit_test(ux, uy).cloned()
                {
                    let parent = match node.as_deref() {
                        Some(nid) => current_node_param_value(session, nid, &name),
                        None => current_param_value(session, &name),
                    };
                    if let Some(parent) = parent
                        && let Some(child) = resolve_field_value(&parent, Some(field))
                        && let Some(next_child) = nudge_value(&child, component, steps, shift, None)
                        && let Some(next) = replace_record_field(&parent, field, next_child)
                    {
                        return self.apply_popover_value(
                            node.as_deref(),
                            &name,
                            next,
                            true,
                            session,
                        );
                    }
                }
                if let Some(HitTarget::NodeParamScrub {
                    node,
                    name,
                    component,
                }) = self.layout.hit_test(ux, uy).cloned()
                    && let Some(cur) = current_node_param_value(session, &node, &name)
                {
                    let ui_meta = self.lookup_param_ui_meta(session, Some(&node), &name);
                    if let Some(next_val) =
                        nudge_value(&cur, component, steps, shift, ui_meta.as_ref())
                    {
                        let out = self
                            .graph
                            .set_node_literal_param(session, &node, &name, next_val);
                        return self.finish_graph_edit(out);
                    }
                }
            }
        }

        match self.tab {
            InspectorTab::Capsule => {
                let hit = self.layout.hit_test(ux, uy);
                let on_tree = matches!(
                    hit,
                    Some(
                        HitTarget::SelectCapsuleItem(_)
                            | HitTarget::ToggleCapsuleGroup(_)
                            | HitTarget::CapsuleTreeArea
                            | HitTarget::Scrollbar(ScrollKind::CapsuleTree)
                    )
                );
                let changed = if on_tree {
                    let prev = self.capsule_tree_scroll;
                    let max_scroll = self
                        .layout
                        .capsule_tree_total
                        .saturating_sub(self.layout.capsule_tree_visible.max(1));
                    let next = if steps > 0 {
                        prev.saturating_sub(1)
                    } else {
                        (prev + 1).min(max_scroll)
                    };
                    self.capsule_tree_scroll = next;
                    next != prev
                } else if let Some(ed) = &mut self.capsule_editor {
                    if shift {
                        ed.scroll_cols(if steps > 0 { -4 } else { 4 })
                    } else {
                        let vis = self.layout.capsule_content_visible.max(1);
                        ed.scroll_lines(if steps > 0 { -3 } else { 3 }, vis)
                    }
                } else {
                    let prev = self.capsule_view_scroll;
                    let max_scroll = self
                        .layout
                        .capsule_content_total
                        .saturating_sub(self.layout.capsule_content_visible.max(1));
                    let next = if steps > 0 {
                        prev.saturating_sub(3)
                    } else {
                        (prev + 3).min(max_scroll)
                    };
                    self.capsule_view_scroll = next;
                    next != prev
                };
                if changed {
                    self.motion.poke_scroll();
                    self.bump();
                }
            }
            InspectorTab::Graph => {
                let changed = if self.graph_pane_mode == GraphPaneMode::Kernel {
                    let prev = self.kernel_scroll;
                    let max_scroll = self
                        .layout
                        .graph_kernel_total
                        .saturating_sub(self.layout.graph_kernel_visible.max(1));
                    let next = if steps > 0 {
                        prev.saturating_sub(3)
                    } else {
                        (prev + 3).min(max_scroll)
                    };
                    self.kernel_scroll = next;
                    next != prev
                } else {
                    let prev = self.param_scroll;
                    let total = if self.layout.param_total_count > 0 {
                        self.layout.param_total_count
                    } else {
                        session.graph().map(|g| g.params.len()).unwrap_or(0)
                    };
                    let max_scroll = total.saturating_sub(self.layout.visible_param_rows.max(1));
                    let next = if steps > 0 {
                        prev.saturating_sub(1)
                    } else {
                        (prev + 1).min(max_scroll)
                    };
                    self.param_scroll = next;
                    if next != prev {
                        self.param_popover = None;
                    }
                    next != prev
                };
                if changed {
                    self.motion.poke_scroll();
                    self.bump();
                }
            }
            InspectorTab::Debug => {
                let prev = self.debug_preview_scroll;
                let total = if self.layout.debug_preview_count > 0 {
                    self.layout.debug_preview_count
                } else {
                    session.graph().map(|g| g.nodes.len() + 1).unwrap_or(1)
                };
                let max_scroll = total.saturating_sub(self.layout.visible_debug_nodes.max(1));
                let next = if steps > 0 {
                    prev.saturating_sub(1)
                } else {
                    (prev + 1).min(max_scroll)
                };
                if next != prev {
                    self.debug_preview_scroll = next;
                    self.motion.poke_scroll();
                    self.bump();
                }
            }
            InspectorTab::Session => {
                let hit = self.layout.hit_test(ux, uy);
                let on_suggestions = self.cmd_popup_visible()
                    && matches!(
                        hit,
                        Some(
                            HitTarget::CmdSuggestionRow(_)
                                | HitTarget::Scrollbar(ScrollKind::CmdSuggestions)
                        )
                    );
                let on_detail = matches!(
                    hit,
                    Some(
                        HitTarget::DetailCardArea
                            | HitTarget::CopyProtocolEvent(_)
                            | HitTarget::CopyMention(_)
                            | HitTarget::Scrollbar(ScrollKind::SessionDetail)
                    )
                );
                let changed = if on_suggestions {
                    let prev = self.cmd_suggest_scroll;
                    let total = self.cmd_suggestions.len();
                    let max_scroll =
                        total.saturating_sub(self.layout.visible_cmd_suggestions.max(1));
                    let next = if steps > 0 {
                        prev.saturating_sub(1)
                    } else {
                        (prev + 1).min(max_scroll)
                    };
                    self.cmd_suggest_scroll = next;
                    next != prev
                } else if on_detail {
                    let prev = self.detail_scroll;
                    let max_scroll = self
                        .layout
                        .total_detail_lines
                        .saturating_sub(self.layout.visible_detail_lines.max(1));
                    let next = if steps > 0 {
                        prev.saturating_sub(2)
                    } else {
                        (prev + 2).min(max_scroll)
                    };
                    self.detail_scroll = next;
                    next != prev
                } else {
                    let prev = self.cmd_scroll_from_bottom;
                    let total = self.layout.total_cmd_visual_lines.max(self.stream.len());
                    let max_scroll = total.saturating_sub(self.layout.visible_cmd_lines.max(1));
                    let next = if steps > 0 {
                        (prev + 2).min(max_scroll)
                    } else {
                        prev.saturating_sub(2)
                    };
                    self.cmd_scroll_from_bottom = next;
                    next != prev
                };
                if changed {
                    self.motion.poke_scroll();
                    self.bump();
                }
            }
        }
        InspectorAction::Consumed
    }

    pub(super) fn finish_graph_edit(&mut self, outcome: GraphEditOutcome) -> InspectorAction {
        match outcome {
            GraphEditOutcome::Committed { summary, select } => {
                if select.is_some() {
                    self.param_scroll = 0;
                    self.kernel_scroll = 0;
                }
                self.bump();
                InspectorAction::GraphEdited {
                    summary,
                    committed: true,
                }
            }
            GraphEditOutcome::DraftUpdated { summary, select } => {
                if select.is_some() {
                    self.param_scroll = 0;
                    self.kernel_scroll = 0;
                }
                self.bump();
                InspectorAction::GraphEdited {
                    summary,
                    committed: false,
                }
            }
            GraphEditOutcome::Rejected(err) => {
                self.bump();
                InspectorAction::GraphEditRejected(err)
            }
        }
    }

    fn execute_context_menu_action(
        &mut self,
        action: ContextMenuAction,
        session: &mut Session,
    ) -> InspectorAction {
        match action {
            ContextMenuAction::OpenPicker { cx, cy, world_pos } => {
                self.graph.open_picker(session, cx, cy, world_pos, None);
                self.bump();
                InspectorAction::Consumed
            }
            ContextMenuAction::PreviewNode(node) => {
                self.bump();
                InspectorAction::SelectPreviewNode(node)
            }
            ContextMenuAction::SetAsOutput { node, port } => {
                let out = self.graph.set_as_primary_output(session, &node, &port);
                self.finish_graph_edit(out)
            }
            ContextMenuAction::InspectKernel(node) => {
                self.graph.select(Some(node));
                self.set_graph_pane_mode(GraphPaneMode::Kernel);
                InspectorAction::Consumed
            }
            ContextMenuAction::DuplicateSelected => {
                let out = self.graph.duplicate_selected(session);
                self.finish_graph_edit(out)
            }
            ContextMenuAction::DisconnectInput { node, port } => {
                let out = self.graph.disconnect_input(session, &node, &port);
                self.finish_graph_edit(out)
            }
            ContextMenuAction::LoopBack {
                node,
                from_port,
                to_port,
            } => {
                let out = self
                    .graph
                    .connect_ports(session, &node, &from_port, &node, &to_port);
                self.finish_graph_edit(out)
            }
            ContextMenuAction::DeleteNode(node) => {
                let out = self.graph.delete_node(session, &node);
                self.finish_graph_edit(out)
            }
            ContextMenuAction::DeleteSelected => {
                let out = self.graph.delete_selected(session);
                self.finish_graph_edit(out)
            }
            ContextMenuAction::ExpandGroup(pfx) => {
                self.graph.expand_group(&pfx);
                self.param_scroll = 0;
                self.kernel_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            ContextMenuAction::AlignSelected { horizontal } => {
                if self.graph.align_selected(horizontal) {
                    self.bump_canvas();
                }
                InspectorAction::Consumed
            }
            ContextMenuAction::FocusSelection => {
                if self.motion.ticked_by_host {
                    self.graph.glide_focus_selection();
                } else {
                    self.graph.focus_selection();
                }
                self.bump_canvas();
                InspectorAction::Consumed
            }
            ContextMenuAction::ResetLayout => {
                self.graph.reset_layout();
                self.bump();
                InspectorAction::Consumed
            }
        }
    }
}
