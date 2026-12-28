//! `GRAPH` canvas, kernel-view toolbar, layout, and proof/optimize click handlers.

use entelechy_session::Session;

use super::super::{GraphDrag, HitTarget, Inspector, InspectorAction};

impl Inspector {
    pub(super) fn try_handle_graph_hit(
        &mut self,
        target: HitTarget,
        px: f64,
        py: f64,
        session: &mut Session,
    ) -> Result<InspectorAction, HitTarget> {
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;
        let action = match target {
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
            HitTarget::GraphStartKernelEdit => {
                let _ = self.start_graph_kernel_edit(session, None);
                InspectorAction::Consumed
            }
            HitTarget::GraphCanvas => {
                let _ = self.stash_graph_kernel_edit();
                if self.space_held {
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
                    return Ok(InspectorAction::Consumed);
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
                        return Ok(InspectorAction::Consumed);
                    }
                    if let Some(port) = self.graph.hit_test_port(lx, ly, s).cloned() {
                        self.graph.begin_wire_drag(port);
                        self.bump_canvas();
                        return Ok(InspectorAction::Consumed);
                    }
                    if let Some(hit) = self.graph.hit_test_node(lx, ly) {
                        let id = hit.id.clone();
                        if !self.shift_held && !self.graph.is_selected(&id) {
                            self.graph.select(Some(id.clone()));
                        }
                        self.graph_ui.drag = Some(GraphDrag {
                            node_id: Some(id),
                            middle_pan: false,
                            start_px: px,
                            start_py: py,
                            last_px: px,
                            last_py: py,
                            moved: false,
                        });
                        self.bump_canvas();
                        return Ok(InspectorAction::Consumed);
                    }
                    if self.touch_mode {
                        // On touch screens, single-finger drag on empty canvas pans cleanly
                        // (tap still deselects when `!moved`, two-finger pinch zooms/pans).
                        self.graph_ui.drag = Some(GraphDrag {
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
                    return Ok(InspectorAction::Consumed);
                }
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
                self.graph_ui.param_popover = None;
                self.graph.toggle_all_groups();
                self.graph_ui.param_scroll = 0;
                self.graph_ui.kernel_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphToggleLabels => {
                self.graph.toggle_labels();
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphAddNode => {
                let _ = self.stash_graph_kernel_edit();
                if self.graph.picker().is_some() {
                    self.graph.close_picker();
                } else {
                    self.graph.open_picker_centered(session);
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphUndo => {
                let _ = self.stash_graph_kernel_edit();
                let out = self.graph.undo(session);
                self.finish_graph_edit(out)
            }
            HitTarget::GraphRedo => {
                let _ = self.stash_graph_kernel_edit();
                let out = self.graph.redo(session);
                self.finish_graph_edit(out)
            }
            HitTarget::GraphDeleteSelected => {
                let _ = self.stash_graph_kernel_edit();
                let out = self.graph.delete_selected(session);
                self.finish_graph_edit(out)
            }
            HitTarget::GraphSelectNode(node_opt) => {
                let _ = self.stash_graph_kernel_edit();
                self.graph_ui.param_popover = None;
                if let Some(ref nid) = node_opt {
                    self.auto_focus_tool_for_node(session, nid);
                }
                self.graph.select(node_opt);
                self.graph_ui.param_scroll = 0;
                self.graph_ui.kernel_scroll = 0;
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::GraphExpandGroup(pfx) => {
                self.graph_ui.param_popover = None;
                self.graph.expand_group(&pfx);
                self.graph_ui.param_scroll = 0;
                self.graph_ui.kernel_scroll = 0;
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
            other => return Err(other),
        };
        Ok(action)
    }
}
