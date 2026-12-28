//! Chrome, dock, search, pane-splitter, scrollbar, and `CAPSULE` click handlers.

use std::time::Duration;

use entelechy_kernel::clock::now as clock_now;
use entelechy_session::Session;

use super::super::{
    HitTarget, Inspector, InspectorAction, InspectorDock, InspectorTab, PanelDrag, PanelResize,
    Rect, ScrollbarDrag, SplitterDrag, SplitterKind,
};

impl Inspector {
    pub(super) fn try_handle_chrome_or_capsule_hit(
        &mut self,
        target: HitTarget,
        px: f64,
        py: f64,
        session: &mut Session,
    ) -> Result<InspectorAction, HitTarget> {
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;
        let action = match target {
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
                    w: (self.dock_geom.float_w_logical as f64 * s) as u32,
                    h: (self.dock_geom.float_h_logical as f64 * s) as u32,
                });
                let fw_px = (self.dock_geom.float_w_logical as f64 * s)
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
                    (
                        self.dock_geom.float_w_logical,
                        self.dock_geom.float_h_logical,
                    )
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
                if self.graph_ui.kernel_editing && tab != InspectorTab::Graph {
                    if tab == InspectorTab::Capsule {
                        self.graph_ui.kernel_editing = false;
                        self.graph_ui.kernel_edit_target = None;
                        self.graph_ui.kernel_focus_cache = None;
                        self.capsule_ui.editor_selecting = false;
                        if let Some(ed) = &self.capsule_ui.editor {
                            self.capsule_ui.selected_item = Some(ed.relative.clone());
                        }
                    } else {
                        let _ = self.stash_graph_kernel_edit();
                    }
                }
                self.tab = tab;
                self.graph_ui.param_popover = None;
                self.search.match_idx = 0;
                self.session_ui.cmd_focused = tab == InspectorTab::Session && !self.search.focused;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ToggleSearch => {
                self.toggle_search();
                InspectorAction::Consumed
            }
            HitTarget::SearchInputBox => {
                self.search.open = true;
                self.search.focused = true;
                self.session_ui.cmd_focused = false;
                self.graph_ui.param_edit = None;
                self.search.cursor = self.search.query.chars().count();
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
                    self.capsule_ui
                        .last_tree_click
                        .as_ref()
                        .is_some_and(|(at, prev)| {
                            prev == &rel && t.since(*at) <= Duration::from_millis(360)
                        })
                });
                if self.capsule_ui.selected_item.as_deref() != Some(rel.as_str()) {
                    if self
                        .capsule_ui
                        .editor
                        .as_ref()
                        .is_some_and(|ed| ed.relative != rel)
                        && let Some(ed) = self.capsule_ui.editor.take()
                    {
                        if ed.is_dirty() {
                            self.capsule_ui.drafts.insert(ed.relative.clone(), ed);
                        }
                        self.capsule_ui.editor_selecting = false;
                    }
                    self.capsule_ui.selected_item = Some(rel.clone());
                    self.capsule_ui.view_scroll = 0;
                    self.search.match_idx = 0;
                    if self.capsule_ui.editor.is_none()
                        && let Some(draft) = self.capsule_ui.drafts.remove(&rel)
                    {
                        self.capsule_ui.editor = Some(draft);
                    }
                    if self.search.open && !self.search.query.trim().is_empty() {
                        self.step_capsule_search(true, false);
                    }
                    self.bump();
                } else if is_double && self.capsule_ui.editor.is_none() {
                    self.capsule_ui.last_tree_click = None;
                    let _ = self.start_capsule_edit(session);
                    return Ok(InspectorAction::Consumed);
                }
                self.capsule_ui.last_tree_click = now.map(|t| (t, rel));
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
                if let Some(ed) = &mut self.capsule_ui.editor {
                    let rel = ed.relative.clone();
                    ed.revert();
                    self.capsule_ui.drafts.remove(&rel);
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::CapsuleCloseEdit => {
                if let Some(mut ed) = self.capsule_ui.editor.take() {
                    if ed.is_dirty() && !ed.warn_discard {
                        ed.warn_discard = true;
                        ed.status_warn = true;
                        ed.status_ok = Some(
                            "unsaved changes · Ctrl+S apply · click × or Esc again to discard"
                                .to_owned(),
                        );
                        self.capsule_ui.editor = Some(ed);
                    } else {
                        self.capsule_ui.drafts.remove(&ed.relative);
                        self.capsule_ui.editor_selecting = false;
                        self.graph_ui.kernel_editing = false;
                        self.graph_ui.kernel_edit_target = None;
                        self.graph_ui.kernel_focus_cache = None;
                    }
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::CapsuleEditorDiagnostic => {
                self.search.focused = false;
                self.session_ui.cmd_focused = false;
                if let Some(ed) = &mut self.capsule_ui.editor
                    && let Some(line) = ed.error_line
                {
                    let col = ed.error_col;
                    ed.jump_to_line_col(line, col);
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::CapsuleEditorArea => {
                self.search.focused = false;
                self.session_ui.cmd_focused = false;
                let now = clock_now();
                let streak = match (now, self.capsule_ui.last_editor_click) {
                    (Some(t), Some((at, lx, ly, prev_count)))
                        if t.since(at) <= Duration::from_millis(360)
                            && ux.abs_diff(lx) <= 6
                            && uy.abs_diff(ly) <= 6 =>
                    {
                        (prev_count % 3) + 1
                    }
                    _ => 1,
                };
                self.capsule_ui.last_editor_click = now.map(|t| (t, ux, uy, streak));
                if let Some(ed) = &mut self.capsule_ui.editor {
                    let handled = match streak {
                        2 => {
                            self.capsule_ui.editor_selecting = false;
                            ed.select_word_at(ux, uy)
                        }
                        3 => {
                            self.capsule_ui.editor_selecting = false;
                            ed.select_line_at(ux, uy)
                        }
                        _ => {
                            let ok = ed.click_at(ux, uy, self.shift_held);
                            self.capsule_ui.editor_selecting = ok;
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
            HitTarget::CapsuleTreeArea => InspectorAction::Consumed,
            HitTarget::GraphKernelArea => {
                let now = clock_now();
                let is_double = now.is_some_and(|t| {
                    self.graph_ui
                        .last_kernel_view_click
                        .is_some_and(|(at, lx, ly)| {
                            t.since(at) <= Duration::from_millis(360)
                                && ux.abs_diff(lx) <= 6
                                && uy.abs_diff(ly) <= 6
                        })
                });
                if is_double {
                    self.graph_ui.last_kernel_view_click = None;
                    let clicked_line = self
                        .layout
                        .hits
                        .iter()
                        .find_map(|(r, t)| matches!(t, HitTarget::GraphKernelArea).then_some(*r))
                        .and_then(|area| {
                            let s = self.layout.scale.max(1);
                            let inner_y = area.y + 5 * s;
                            let line_h = 10 * s;
                            let rel = (uy.saturating_sub(inner_y) / line_h) as usize;
                            let v_idx = self.graph_ui.kernel_scroll + rel;
                            self.capsule_ui
                                .code_layout_cache
                                .as_ref()
                                .and_then(|c| c.visual_lines.get(v_idx))
                                .map(|vl| vl.src_line)
                        });
                    let _ = self.start_graph_kernel_edit(session, clicked_line);
                } else {
                    self.graph_ui.last_kernel_view_click = now.map(|t| (t, ux, uy));
                }
                InspectorAction::Consumed
            }
            HitTarget::CapsuleContentArea => {
                let now = clock_now();
                let is_double = now.is_some_and(|t| {
                    self.capsule_ui
                        .last_code_view_click
                        .is_some_and(|(at, lx, ly)| {
                            t.since(at) <= Duration::from_millis(360)
                                && ux.abs_diff(lx) <= 6
                                && uy.abs_diff(ly) <= 6
                        })
                });
                if is_double {
                    self.capsule_ui.last_code_view_click = None;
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
                            let v_idx = self.capsule_ui.view_scroll + rel;
                            self.capsule_ui
                                .code_layout_cache
                                .as_ref()
                                .and_then(|c| c.visual_lines.get(v_idx))
                                .map(|vl| vl.src_line)
                        });
                    let _ = self.start_capsule_edit_at(session, clicked_line, None);
                } else {
                    self.capsule_ui.last_code_view_click = now.map(|t| (t, ux, uy));
                }
                InspectorAction::Consumed
            }
            HitTarget::PaneSplitter { kind, wide } => {
                let start_ratio = match kind {
                    SplitterKind::Capsule => self.dock_geom.capsule_split_ratio,
                    SplitterKind::Graph => self.dock_geom.graph_split_ratio,
                    SplitterKind::Debug => self.dock_geom.debug_split_ratio,
                    SplitterKind::Session => self.dock_geom.session_split_ratio,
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
            other => return Err(other),
        };
        Ok(action)
    }
}
