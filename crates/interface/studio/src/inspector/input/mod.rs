//! Pointer, middle-mouse pan, wheel zoom, scrollbar drag, parameter scrub,
//! and dock/resize/splitter drag handling for the Studio Inspector.

mod click_chrome;
mod click_graph;
mod click_params;
mod click_session;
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
    InspectorMouseButton, InspectorTab, PaneCollapse, ParamInlineEdit, ProtocolStatus, ResizeEdge,
    ScrollKind, ScrollbarDrag, SplitterKind,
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
                        SplitterKind::Capsule => {
                            self.dock_geom.capsule_split_ratio = next.clamp(0.16, 0.65)
                        }
                        SplitterKind::Graph => {
                            self.dock_geom.graph_split_ratio = next.clamp(0.22, 0.80)
                        }
                        SplitterKind::Debug => {
                            self.dock_geom.debug_split_ratio = next.clamp(0.30, 0.72)
                        }
                        SplitterKind::Session => {
                            self.dock_geom.session_split_ratio = next.clamp(0.28, 0.75)
                        }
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
                        self.dock_geom.side_w_logical = resize.start_w_logical.clamp(200.0, max_w);
                        self.panel_resize = None;
                        self.close();
                        return InspectorAction::Consumed;
                    }
                    resize.collapse_imminent = raw_w < 200.0;
                    self.dock_geom.side_w_logical = if raw_w < 200.0 {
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
                        self.dock_geom.side_w_logical = resize.start_w_logical.clamp(200.0, max_w);
                        self.panel_resize = None;
                        self.close();
                        return InspectorAction::Consumed;
                    }
                    resize.collapse_imminent = raw_w < 200.0;
                    self.dock_geom.side_w_logical = if raw_w < 200.0 {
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
                        self.dock_geom.bottom_h_logical =
                            Some(resize.start_h_logical.clamp(120.0, max_h));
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
                    self.dock_geom.bottom_h_logical = Some(eff_h);
                }
                ResizeEdge::BottomRight => {
                    let max_w = win_w_l.max(280.0);
                    let max_h = win_h_l.max(200.0);
                    self.dock_geom.float_w_logical =
                        (resize.start_w_logical + dx).clamp(280.0, max_w);
                    self.dock_geom.float_h_logical =
                        (resize.start_h_logical + dy).clamp(200.0, max_h);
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
                let fw_px = (self.dock_geom.float_w_logical as f64 * s)
                    .min((win_w as f64 - 16.0 * s).max(200.0));
                let fh_px = (self.dock_geom.float_h_logical as f64 * s)
                    .min((win_h as f64 - 16.0 * s).max(160.0));
                let max_x = (win_w as f64 - fw_px).max(0.0);
                let max_y = (win_h as f64 - fh_px).max(0.0);
                let nx = (px - drag.grab_offset_x).clamp(0.0, max_x);
                let ny = (py - drag.grab_offset_y).clamp(0.0, max_y);
                self.dock_geom.float_pos_logical = Some(((nx / s) as f32, (ny / s) as f32));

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

        if let Some(mut drag) = self.graph_ui.drag.take() {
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
            self.graph_ui.drag = Some(drag);
            return InspectorAction::Consumed;
        }

        if let Some(drag) = self.scroll_drag {
            self.hover_pos = live_hover;
            self.apply_scrollbar_drag(drag, py);
            return InspectorAction::Consumed;
        }

        if self.capsule_ui.editor_selecting {
            self.hover_pos = live_hover;
            if let Some(ed) = &mut self.capsule_ui.editor
                && ed.drag_select_to(ux, uy)
            {
                self.bump();
            }
            return InspectorAction::Consumed;
        }

        if let Some(mut drag) = self.graph_ui.scrub.take() {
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
            self.graph_ui.scrub = Some(drag);
            return action;
        }

        let inside = self.contains_point(px, py);
        let next_hover = inside.then_some((ux, uy));
        let mut graph_hover_changed = false;
        if self.open && self.tab == InspectorTab::Graph && !self.graph_ui.canvas_collapsed {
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
            if is_left && self.capsule_ui.editor_selecting {
                self.capsule_ui.editor_selecting = false;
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
                self.graph_ui.param_scroll = 0;
                self.graph_ui.kernel_scroll = 0;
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
                        self.graph_ui.param_scroll = 0;
                        self.graph_ui.kernel_scroll = 0;
                    }
                } else {
                    self.graph.finish_box_select();
                    self.graph_ui.param_scroll = 0;
                    self.graph_ui.kernel_scroll = 0;
                }
                self.bump();
                return InspectorAction::Consumed;
            }
            // Release of Middle-Mouse or Space+Left canvas pan: end pan cleanly with no selection side effect.
            if (is_middle || is_left) && self.graph_ui.drag.as_ref().is_some_and(|d| d.middle_pan) {
                self.graph_ui.drag = None;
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
                                self.dock_geom.capsule_split_ratio = 0.31;
                                self.bump();
                            }
                            SplitterKind::Debug => {
                                self.dock_geom.debug_split_ratio = 0.52;
                                self.bump();
                            }
                            SplitterKind::Session => {
                                self.dock_geom.session_split_ratio = 0.52;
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
                            self.dock_geom.bottom_h_logical = Some(120.0);
                        }
                        ResizeEdge::Left | ResizeEdge::Right => {
                            self.dock_geom.side_w_logical = 200.0;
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
                && self.graph_ui.drag.as_ref().is_some_and(|d| !d.middle_pan)
                && let Some(drag) = self.graph_ui.drag.take()
            {
                self.graph.set_node_dragging(false);
                let splice_edge = self.graph.take_splice_target();
                if !drag.moved {
                    match drag.node_id {
                        Some(id) => {
                            if self.shift_held {
                                self.graph.toggle_select(id);
                                self.graph_ui.param_scroll = 0;
                                self.graph_ui.kernel_scroll = 0;
                            } else {
                                let is_double = self.graph.record_click(&id);
                                if let Some(pfx) = id.strip_prefix("grp:") {
                                    if is_double {
                                        self.graph.expand_group(pfx);
                                    } else {
                                        self.auto_focus_tool_for_node(session, &id);
                                        self.graph.select(Some(id));
                                    }
                                    self.graph_ui.param_scroll = 0;
                                    self.graph_ui.kernel_scroll = 0;
                                } else if id.starts_with("out:") {
                                    self.graph.select(Some(id));
                                    self.graph_ui.param_scroll = 0;
                                    self.graph_ui.kernel_scroll = 0;
                                    if is_double {
                                        self.bump();
                                        return InspectorAction::SelectPreviewNode(None);
                                    }
                                } else if id.starts_with("in:") {
                                    self.graph.select(Some(id));
                                    self.graph_ui.param_scroll = 0;
                                    self.graph_ui.kernel_scroll = 0;
                                } else {
                                    self.graph.select(Some(id.clone()));
                                    self.auto_focus_tool_for_node(session, &id);
                                    self.graph_ui.param_scroll = 0;
                                    self.graph_ui.kernel_scroll = 0;
                                    if is_double {
                                        let next_pv = if self.graph_ui.last_preview_node.as_deref()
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
                            self.graph_ui.param_scroll = 0;
                            self.graph_ui.kernel_scroll = 0;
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
            if is_left && let Some(drag) = self.graph_ui.scrub.take() {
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
                    self.graph_ui.param_edit = Some(ParamInlineEdit {
                        node: drag.node,
                        name: drag.name,
                        record_field: drag.record_field,
                        component: drag.component,
                        input: text,
                        cursor,
                    });
                    self.session_ui.cmd_focused = false;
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
                let _ = self.stash_graph_kernel_edit();
                self.graph_ui.drag = Some(GraphDrag {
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
                && !self.graph_ui.canvas_collapsed
                && matches!(self.layout.hit_test(ux, uy), Some(HitTarget::GraphCanvas))
                && let Some(bounds) = self.layout.bounds
            {
                let _ = self.stash_graph_kernel_edit();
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
                                let is_pv = self.graph_ui.last_preview_node.as_deref()
                                    == Some(node_hit.id.as_str());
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
        if self.open && self.tab == InspectorTab::Graph && !self.graph_ui.canvas_collapsed {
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

        if !matches!(target, HitTarget::ParamEditBox) && self.graph_ui.param_edit.is_some() {
            self.graph_ui.param_edit = None;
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
        ) && self.session_ui.cmd_focused
        {
            self.session_ui.cmd_focused = false;
            self.bump();
        }

        if !matches!(
            target,
            HitTarget::ToggleSearch
                | HitTarget::SearchInputBox
                | HitTarget::SearchPrev
                | HitTarget::SearchNext
                | HitTarget::CloseSearch
        ) && self.search.focused
        {
            self.search.focused = false;
            self.bump();
        }

        match hit_target_bucket(&target) {
            HitBucket::ChromeOrCapsule => self
                .try_handle_chrome_or_capsule_hit(target, px, py, session)
                .unwrap_or(InspectorAction::Consumed),
            HitBucket::Graph => self
                .try_handle_graph_hit(target, px, py, session)
                .unwrap_or(InspectorAction::Consumed),
            HitBucket::Params => self
                .try_handle_param_hit(target, px, session)
                .unwrap_or(InspectorAction::Consumed),
            HitBucket::DebugOrSession => {
                self.handle_debug_or_session_hit(target, session, protocol)
            }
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
        if ((drag.kind == ScrollKind::CapsuleContent && self.tab == InspectorTab::Capsule)
            || (drag.kind == ScrollKind::GraphKernel && self.graph_ui.kernel_editing))
            && let Some(ed) = &mut self.capsule_ui.editor
        {
            let vis = if drag.kind == ScrollKind::GraphKernel {
                self.layout.graph_kernel_visible.max(1)
            } else {
                self.layout.capsule_content_visible.max(1)
            };
            if ed.set_scroll_y(next, vis) {
                self.bump();
            }
            return;
        }
        let slot = match drag.kind {
            ScrollKind::CapsuleTree => &mut self.capsule_ui.tree_scroll,
            ScrollKind::CapsuleContent => &mut self.capsule_ui.view_scroll,
            ScrollKind::Params => &mut self.graph_ui.param_scroll,
            ScrollKind::GraphKernel => &mut self.graph_ui.kernel_scroll,
            ScrollKind::DebugNodes => &mut self.debug_ui.preview_scroll,
            ScrollKind::SessionStream => &mut self.session_ui.cmd_scroll_from_bottom,
            ScrollKind::SessionDetail => &mut self.session_ui.detail_scroll,
            ScrollKind::CmdSuggestions => &mut self.session_ui.cmd_suggest_scroll,
        };
        if *slot != next {
            *slot = next;
            if drag.kind == ScrollKind::Params {
                self.graph_ui.param_popover = None;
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
            if !self.graph_ui.canvas_collapsed {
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
                    self.graph_ui.last_wheel = clock_now();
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
                    let prev = self.capsule_ui.tree_scroll;
                    let max_scroll = self
                        .layout
                        .capsule_tree_total
                        .saturating_sub(self.layout.capsule_tree_visible.max(1));
                    let next = if steps > 0 {
                        prev.saturating_sub(1)
                    } else {
                        (prev + 1).min(max_scroll)
                    };
                    self.capsule_ui.tree_scroll = next;
                    next != prev
                } else if let Some(ed) = &mut self.capsule_ui.editor {
                    if shift {
                        ed.scroll_cols(if steps > 0 { -4 } else { 4 })
                    } else {
                        let vis = self.layout.capsule_content_visible.max(1);
                        ed.scroll_lines(if steps > 0 { -3 } else { 3 }, vis)
                    }
                } else {
                    let prev = self.capsule_ui.view_scroll;
                    let max_scroll = self
                        .layout
                        .capsule_content_total
                        .saturating_sub(self.layout.capsule_content_visible.max(1));
                    let next = if steps > 0 {
                        prev.saturating_sub(3)
                    } else {
                        (prev + 3).min(max_scroll)
                    };
                    self.capsule_ui.view_scroll = next;
                    next != prev
                };
                if changed {
                    self.motion.poke_scroll();
                    self.bump();
                }
            }
            InspectorTab::Graph => {
                let changed = if self.graph_ui.pane_mode == GraphPaneMode::Kernel {
                    if self.is_code_editor_active()
                        && let Some(ed) = &mut self.capsule_ui.editor
                    {
                        if shift {
                            ed.scroll_cols(if steps > 0 { -4 } else { 4 })
                        } else {
                            let vis = self.layout.graph_kernel_visible.max(1);
                            ed.scroll_lines(if steps > 0 { -3 } else { 3 }, vis)
                        }
                    } else {
                        let prev = self.graph_ui.kernel_scroll;
                        let max_scroll = self
                            .layout
                            .graph_kernel_total
                            .saturating_sub(self.layout.graph_kernel_visible.max(1));
                        let next = if steps > 0 {
                            prev.saturating_sub(3)
                        } else {
                            (prev + 3).min(max_scroll)
                        };
                        self.graph_ui.kernel_scroll = next;
                        next != prev
                    }
                } else {
                    let prev = self.graph_ui.param_scroll;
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
                    self.graph_ui.param_scroll = next;
                    if next != prev {
                        self.graph_ui.param_popover = None;
                    }
                    next != prev
                };
                if changed {
                    self.motion.poke_scroll();
                    self.bump();
                }
            }
            InspectorTab::Debug => {
                let prev = self.debug_ui.preview_scroll;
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
                    self.debug_ui.preview_scroll = next;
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
                    let prev = self.session_ui.cmd_suggest_scroll;
                    let total = self.session_ui.cmd_suggestions.len();
                    let max_scroll =
                        total.saturating_sub(self.layout.visible_cmd_suggestions.max(1));
                    let next = if steps > 0 {
                        prev.saturating_sub(1)
                    } else {
                        (prev + 1).min(max_scroll)
                    };
                    self.session_ui.cmd_suggest_scroll = next;
                    next != prev
                } else if on_detail {
                    let prev = self.session_ui.detail_scroll;
                    let max_scroll = self
                        .layout
                        .total_detail_lines
                        .saturating_sub(self.layout.visible_detail_lines.max(1));
                    let next = if steps > 0 {
                        prev.saturating_sub(2)
                    } else {
                        (prev + 2).min(max_scroll)
                    };
                    self.session_ui.detail_scroll = next;
                    next != prev
                } else {
                    let prev = self.session_ui.cmd_scroll_from_bottom;
                    let total = self
                        .layout
                        .total_cmd_visual_lines
                        .max(self.session_ui.stream.len());
                    let max_scroll = total.saturating_sub(self.layout.visible_cmd_lines.max(1));
                    let next = if steps > 0 {
                        (prev + 2).min(max_scroll)
                    } else {
                        prev.saturating_sub(2)
                    };
                    self.session_ui.cmd_scroll_from_bottom = next;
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
                    self.graph_ui.param_scroll = 0;
                    self.graph_ui.kernel_scroll = 0;
                }
                self.bump();
                InspectorAction::GraphEdited {
                    summary,
                    committed: true,
                }
            }
            GraphEditOutcome::DraftUpdated { summary, select } => {
                if select.is_some() {
                    self.graph_ui.param_scroll = 0;
                    self.graph_ui.kernel_scroll = 0;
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
                self.graph_ui.param_scroll = 0;
                self.graph_ui.kernel_scroll = 0;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HitBucket {
    ChromeOrCapsule,
    Graph,
    Params,
    DebugOrSession,
}

/// Compile-time exhaustive O(1) router partitioning every [`HitTarget`] variant
/// into its owning click handler module. Adding any new `HitTarget` variant
/// fails to compile here until explicitly routed.
const fn hit_target_bucket(target: &HitTarget) -> HitBucket {
    match target {
        HitTarget::ActionFork
        | HitTarget::CapsuleApplyEdit
        | HitTarget::CapsuleCloseEdit
        | HitTarget::CapsuleContentArea
        | HitTarget::CapsuleEditorArea
        | HitTarget::CapsuleEditorDiagnostic
        | HitTarget::CapsuleRevertEdit
        | HitTarget::CapsuleStartEdit
        | HitTarget::CapsuleTreeArea
        | HitTarget::CloseSearch
        | HitTarget::CopyCapsuleItem
        | HitTarget::CycleTheme
        | HitTarget::DrawerBody
        | HitTarget::GlassOpacity
        | HitTarget::GraphKernelArea
        | HitTarget::HeaderDrag
        | HitTarget::PaneSplitter { .. }
        | HitTarget::ResizeEdge(_)
        | HitTarget::Scrollbar(_)
        | HitTarget::SearchInputBox
        | HitTarget::SearchNext
        | HitTarget::SearchPrev
        | HitTarget::SelectCapsuleItem(_)
        | HitTarget::SetDock(_)
        | HitTarget::SplitterFold { .. }
        | HitTarget::Tab(_)
        | HitTarget::ToggleCapsuleGroup(_)
        | HitTarget::ToggleCapsuleTree
        | HitTarget::ToggleCodeFold { .. }
        | HitTarget::ToggleCodeFoldAll(_)
        | HitTarget::ToggleCollapsed
        | HitTarget::ToggleDockBlend
        | HitTarget::ToggleMaximize
        | HitTarget::ToggleSearch => HitBucket::ChromeOrCapsule,

        HitTarget::BackdropReset
        | HitTarget::CopySelectedKernel
        | HitTarget::GraphAddNode
        | HitTarget::GraphCanvas
        | HitTarget::GraphDeleteSelected
        | HitTarget::GraphExpandGroup(_)
        | HitTarget::GraphFit
        | HitTarget::GraphLayout(_)
        | HitTarget::GraphRedo
        | HitTarget::GraphSelectNode(_)
        | HitTarget::GraphStartKernelEdit
        | HitTarget::GraphToggleGroups
        | HitTarget::GraphToggleLabels
        | HitTarget::GraphUndo
        | HitTarget::OpenCapsuleItem(_)
        | HitTarget::OptimizeNode(_)
        | HitTarget::ProveNode(_)
        | HitTarget::SetGraphPane(_)
        | HitTarget::ToggleGraphCanvasSolo
        | HitTarget::ToggleGraphParams => HitBucket::Graph,

        HitTarget::NodeEnableStateLoop { .. }
        | HitTarget::NodeParamPromote { .. }
        | HitTarget::NodeParamReset { .. }
        | HitTarget::NodeParamScrub { .. }
        | HitTarget::NodeParamSetColor { .. }
        | HitTarget::NodeParamSetInt { .. }
        | HitTarget::NodeParamStepInt { .. }
        | HitTarget::NodeParamToggleBool { .. }
        | HitTarget::NodeResetState { .. }
        | HitTarget::ParamEditBox
        | HitTarget::ParamOpenColor { .. }
        | HitTarget::ParamOpenDirSphere { .. }
        | HitTarget::ParamOpenDropdown { .. }
        | HitTarget::ParamOpenMatrix { .. }
        | HitTarget::ParamOpenXyPad { .. }
        | HitTarget::ParamReset(_)
        | HitTarget::ParamResetAll
        | HitTarget::ParamScrub { .. }
        | HitTarget::ParamSetColor { .. }
        | HitTarget::ParamSetInt { .. }
        | HitTarget::ParamStepInt { .. }
        | HitTarget::ParamToggleBool(_)
        | HitTarget::ParamToggleFlag { .. }
        | HitTarget::RecordFieldScrub { .. }
        | HitTarget::RecordFieldStepInt { .. }
        | HitTarget::RecordFieldToggleBool { .. }
        | HitTarget::ToggleParamGroup(_)
        | HitTarget::ToggleRecordParam(_) => HitBucket::Params,

        HitTarget::CmdClear
        | HitTarget::CmdHelp
        | HitTarget::CmdInputBox
        | HitTarget::CmdLogArea
        | HitTarget::CmdSuggestionRow(_)
        | HitTarget::CopyMcp
        | HitTarget::CopyMention(_)
        | HitTarget::CopyProbeHex(_)
        | HitTarget::CopyProbeVec4(_)
        | HitTarget::CopyProtocolEvent(_)
        | HitTarget::DetailCardArea
        | HitTarget::FieldScopeSlice(_)
        | HitTarget::SelectLiveAgent(_)
        | HitTarget::SelectMention(_)
        | HitTarget::SelectPreviewNode(_)
        | HitTarget::SelectProtocolEvent(_)
        | HitTarget::SessionFocusBranch(_)
        | HitTarget::SessionSwapCompare
        | HitTarget::SessionToggleCompare(_)
        | HitTarget::SolveApplyCandidate(_)
        | HitTarget::SolveCompareBranch(_)
        | HitTarget::SolveDismiss
        | HitTarget::SolveToggleCollapse
        | HitTarget::StartServe
        | HitTarget::StopAgent
        | HitTarget::TogglePreviewFilter
        | HitTarget::ToggleProbe
        | HitTarget::ToggleSessionScope
        | HitTarget::UnlockProbe => HitBucket::DebugOrSession,
    }
}
