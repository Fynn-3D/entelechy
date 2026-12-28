//! `GRAPH` tab rendering: 4-mode interactive Node Graph canvas (`nebula`,
//! `ring`, `flow`, `seed`) paired with the Houdini-style contextual parameter
//! pane (live scrubbers, vector chips, color swatches, inline numeric edit).

mod kernel_view;
mod param_pane;
mod records;
mod widgets;

pub(in crate::inspector) use kernel_view::{
    KernelViewCache, find_kernel_line_range, find_scene_decl_line_range,
};

use entelechy_session::Session;
use entelechy_stage::hud;

use crate::graph_canvas::GraphLayoutMode;

use super::helpers::value_differs_from_default;
use super::icons::StudioIcon;
use super::render::{blend_rect_argb, draw_tapered_h, feather_rect_edges};
use super::{
    CollapsedEdgeSide, GraphPaneMode, HitTarget, Inspector, InspectorFrameInfo, PaneCollapse, Rect,
    SplitterKind,
};
impl Inspector {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_graph_tab(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        body_y: u32,
        body_h: u32,
        width: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let pad_x = 8 * s;
        let full_w = width.saturating_sub(pad_x * 2);
        let wide = width >= 560 * s;

        if self.graph_ui.canvas_collapsed {
            self.graph.clear_viewport();
            self.graph.sync_layout(session);
            let edge_t = 8 * s;
            let edge_gap = 2 * s;
            let body_top = body_y + 4 * s;
            let avail_h = body_h.saturating_sub(8 * s);
            let has_graph_status = self.graph.selected().is_some() || info.preview_node.is_some();
            if wide || self.graph_ui.tool_solo {
                self.draw_collapsed_pane_edge(
                    panel,
                    ox,
                    oy,
                    pad_x,
                    body_top,
                    edge_t,
                    avail_h,
                    CollapsedEdgeSide::Left,
                    has_graph_status,
                    HitTarget::SplitterFold {
                        kind: SplitterKind::Graph,
                        side: PaneCollapse::None,
                    },
                    s,
                );
                let px = pad_x + edge_t + edge_gap;
                let pw = full_w.saturating_sub(edge_t + edge_gap);
                self.render_houdini_param_pane(
                    panel, session, info, ox, oy, px, body_top, pw, avail_h, wide, s,
                );
            } else {
                self.draw_collapsed_pane_edge(
                    panel,
                    ox,
                    oy,
                    pad_x,
                    body_top,
                    full_w,
                    edge_t,
                    CollapsedEdgeSide::Top,
                    has_graph_status,
                    HitTarget::SplitterFold {
                        kind: SplitterKind::Graph,
                        side: PaneCollapse::None,
                    },
                    s,
                );
                let py = body_top + edge_t + edge_gap;
                let ph = avail_h.saturating_sub(edge_t + edge_gap);
                self.render_houdini_param_pane(
                    panel, session, info, ox, oy, pad_x, py, full_w, ph, wide, s,
                );
            }
            return;
        }

        let (gx, gy, gw, gh, param_pane) = if self.graph_ui.params_collapsed {
            let overrides = session.params();
            let mod_count = session
                .graph()
                .map(|g| {
                    g.params
                        .iter()
                        .filter(|p| {
                            overrides
                                .get(&p.name)
                                .is_some_and(|v| value_differs_from_default(v, &p.default))
                        })
                        .count()
                })
                .unwrap_or(0);
            let has_status =
                self.graph.selected().is_some() || mod_count > 0 || info.preview_node.is_some();
            let edge_t = 8 * s;
            let edge_gap = 2 * s;
            if wide {
                let gw = full_w.saturating_sub(edge_t + edge_gap).max(48 * s);
                let rail_x = pad_x + gw + edge_gap;
                let rail_y = body_y + 4 * s;
                let rail_h = body_h.saturating_sub(8 * s);
                self.draw_collapsed_pane_edge(
                    panel,
                    ox,
                    oy,
                    rail_x,
                    rail_y,
                    edge_t,
                    rail_h,
                    CollapsedEdgeSide::Right,
                    has_status,
                    HitTarget::ToggleGraphParams,
                    s,
                );
                (pad_x, rail_y, gw, rail_h, None)
            } else {
                let gy = body_y + 4 * s;
                let gh = body_h.saturating_sub(edge_t + edge_gap + 8 * s).max(48 * s);
                let rail_y = gy + gh + edge_gap;
                self.draw_collapsed_pane_edge(
                    panel,
                    ox,
                    oy,
                    pad_x,
                    rail_y,
                    full_w,
                    edge_t,
                    CollapsedEdgeSide::Bottom,
                    has_status,
                    HitTarget::ToggleGraphParams,
                    s,
                );
                (pad_x, gy, full_w, gh, None)
            }
        } else if wide {
            let split_gap = 10 * s;
            let usable_w = full_w.saturating_sub(split_gap);
            self.layout.split_span = usable_w;
            let gw = ((usable_w as f32 * self.dock_geom.graph_split_ratio).round() as u32)
                .clamp(160 * s, usable_w.saturating_sub(150 * s).max(160 * s));
            let pw = usable_w.saturating_sub(gw);
            let gx = pad_x;
            let px = gx + gw + split_gap;
            self.draw_pane_splitter(
                panel,
                ox,
                oy,
                gx + gw,
                body_y + 4 * s,
                split_gap,
                body_h.saturating_sub(8 * s),
                true,
                SplitterKind::Graph,
                s,
            );
            (
                gx,
                body_y + 4 * s,
                gw,
                body_h.saturating_sub(8 * s),
                Some((px, body_y + 4 * s, pw, body_h.saturating_sub(8 * s))),
            )
        } else {
            let split_gap = 9 * s;
            let total_h = body_h.saturating_sub(8 * s + split_gap);
            self.layout.split_span = total_h;
            let min_g = 96 * s;
            let min_p = 76 * s;
            let gh = ((total_h as f32 * self.dock_geom.graph_split_ratio).round() as u32)
                .clamp(min_g, total_h.saturating_sub(min_p).max(min_g));
            let gy = body_y + 4 * s;
            self.draw_pane_splitter(
                panel,
                ox,
                oy,
                pad_x,
                gy + gh,
                full_w,
                split_gap,
                false,
                SplitterKind::Graph,
                s,
            );
            let py = gy + gh + split_gap;
            let ph = body_y.saturating_add(body_h).saturating_sub(py + 2 * s);
            (pad_x, gy, full_w, gh, Some((pad_x, py, full_w, ph)))
        };

        // ---- 1. Graph Canvas Toolbar: [nebula | ring | flow | seed] ... [+][undo][redo][lbl][grp][fit] ----
        // Adaptive layout buttons show icon + short label when wide and gracefully
        // degrade to crisp icon-only buttons on narrow docked panels.
        self.graph.sync_layout(session);
        let bar_h = 13 * s;
        let icon_btn_w = 14 * s;
        let has_groups = self.graph.foldable_count() > 0;
        let has_undo = self.graph.can_undo();
        let has_redo = self.graph.can_redo();
        let right_count = 3 + u32::from(has_groups) + u32::from(has_undo) + u32::from(has_redo);
        let right_tools_w = icon_btn_w * right_count + (3 * s) * right_count.saturating_sub(1);
        let full_modes_w: u32 = GraphLayoutMode::ALL
            .iter()
            .map(|m| (m.label().len() as u32 * cell_w + 17) * s)
            .sum::<u32>()
            + 9 * s;
        let show_mode_text = gw >= full_modes_w + right_tools_w + 8 * s;

        let mut bx = gx;
        for mode in GraphLayoutMode::ALL {
            let lbl = mode.label();
            let bw = if show_mode_text {
                (lbl.len() as u32 * cell_w + 17) * s
            } else {
                icon_btn_w
            };
            self.draw_icon_label_button(
                panel,
                ox,
                oy,
                bx,
                gy,
                bw,
                bar_h,
                StudioIcon::for_layout(mode),
                show_mode_text.then_some(lbl),
                s,
                self.graph.mode() == mode,
                HitTarget::GraphLayout(mode),
            );
            bx += bw + 3 * s;
        }
        let mut right_x = gx + gw.saturating_sub(icon_btn_w);
        self.draw_icon_button(
            panel,
            ox,
            oy,
            right_x,
            gy,
            icon_btn_w,
            bar_h,
            StudioIcon::Fit,
            s,
            false,
            HitTarget::GraphFit,
        );
        if has_groups {
            let grp_x = right_x.saturating_sub(icon_btn_w + 3 * s);
            if grp_x > bx + 2 * s {
                self.draw_icon_button(
                    panel,
                    ox,
                    oy,
                    grp_x,
                    gy,
                    icon_btn_w,
                    bar_h,
                    StudioIcon::Groups,
                    s,
                    self.graph.has_collapsed_groups(),
                    HitTarget::GraphToggleGroups,
                );
                right_x = grp_x;
            }
        }
        let lbl_x = right_x.saturating_sub(icon_btn_w + 3 * s);
        if lbl_x > bx + 2 * s {
            self.draw_icon_button(
                panel,
                ox,
                oy,
                lbl_x,
                gy,
                icon_btn_w,
                bar_h,
                StudioIcon::Labels,
                s,
                self.graph.show_labels(),
                HitTarget::GraphToggleLabels,
            );
            right_x = lbl_x;
        }
        if has_redo {
            let redo_x = right_x.saturating_sub(icon_btn_w + 3 * s);
            if redo_x > bx + 2 * s {
                self.draw_icon_button(
                    panel,
                    ox,
                    oy,
                    redo_x,
                    gy,
                    icon_btn_w,
                    bar_h,
                    StudioIcon::Redo,
                    s,
                    false,
                    HitTarget::GraphRedo,
                );
                right_x = redo_x;
            }
        }
        if has_undo {
            let undo_x = right_x.saturating_sub(icon_btn_w + 3 * s);
            if undo_x > bx + 2 * s {
                self.draw_icon_button(
                    panel,
                    ox,
                    oy,
                    undo_x,
                    gy,
                    icon_btn_w,
                    bar_h,
                    StudioIcon::Undo,
                    s,
                    false,
                    HitTarget::GraphUndo,
                );
                right_x = undo_x;
            }
        }
        let add_x = right_x.saturating_sub(icon_btn_w + 3 * s);
        if add_x > bx + 2 * s {
            self.draw_icon_button(
                panel,
                ox,
                oy,
                add_x,
                gy,
                icon_btn_w,
                bar_h,
                StudioIcon::Plus,
                s,
                self.graph.picker().is_some(),
                HitTarget::GraphAddNode,
            );
            right_x = add_x;
        }
        if let Some(pv_node) = info.preview_node.as_deref() {
            let pv_lbl = format!("pv:{pv_node} x");
            let pv_w = (pv_lbl.chars().count() as u32) * cell_w * s + 10 * s;
            let gap_avail = right_x.saturating_sub(bx + 4 * s);
            if pv_w <= gap_avail {
                let pv_x = bx + 2 * s;
                let pv_rect = Rect {
                    x: ox + pv_x,
                    y: oy + gy,
                    w: pv_w,
                    h: bar_h,
                };
                let pv_hov = self.hover_pos.is_some_and(|(hx, hy)| {
                    hx >= pv_rect.x
                        && hx < pv_rect.x + pv_rect.w
                        && hy >= pv_rect.y
                        && hy < pv_rect.y + pv_rect.h
                });
                blend_rect_argb(
                    panel,
                    pv_x,
                    gy,
                    pv_w,
                    bar_h,
                    if pv_hov {
                        pal.accent
                    } else {
                        crate::theme::scale_alpha_f32(pal.ok_bg, self.mist_alpha(0.30, 0.72))
                    },
                );
                draw_tapered_h(
                    panel,
                    pv_x,
                    gy + bar_h.saturating_sub(s),
                    pv_w,
                    s,
                    crate::theme::scale_alpha(pal.ok, 3, 4),
                );
                hud::draw_text_argb(
                    panel,
                    &pv_lbl,
                    pv_x + 5 * s,
                    gy + bar_h.saturating_sub(7 * s) / 2,
                    s,
                    pv_lbl.chars().count(),
                    if pv_hov { pal.glass_bg } else { pal.ok },
                );
                self.layout
                    .hits
                    .push((pv_rect, HitTarget::SelectPreviewNode(None)));
            }
        }

        // Sync live search filter onto the Node Graph canvas.
        let graph_q = if self.search.open {
            self.search.query.trim()
        } else {
            ""
        };
        self.graph.set_search_query(graph_q);
        if self.search.open
            && !graph_q.is_empty()
            && self.graph_ui.pane_mode == GraphPaneMode::Params
        {
            let matches = self.graph.search_matches(session, graph_q);
            self.layout.search_total = matches.len();
            self.layout.search_current = if matches.is_empty() {
                0
            } else {
                (self.search.match_idx % matches.len()) + 1
            };
        }

        // ---- 2. Interactive 4-Mode Graph Canvas ----
        let cv_y = gy + bar_h + 3 * s;
        let cv_h = gh.saturating_sub(bar_h + 3 * s);
        if cv_h >= 24 * s && gw >= 24 * s {
            let live_resizing = self.splitter_drag.is_some() || self.panel_resize.is_some();
            if !(live_resizing
                && self
                    .graph
                    .render_live_resize(panel, gx, cv_y, gw, cv_h, s, self.theme))
            {
                self.graph.render_into(
                    panel,
                    session,
                    gx,
                    cv_y,
                    gw,
                    cv_h,
                    s,
                    info.preview_node.as_deref(),
                    &info.stats.busiest_nodes,
                    info.anim_time,
                    self.theme,
                );
            }
            let outer_glass = if !self.maximized {
                crate::theme::scale_alpha_f32(pal.glass_bg, self.glass_opacity)
            } else {
                pal.glass_bg
            };
            feather_rect_edges(panel, gx, cv_y, gw, cv_h, 5 * s, outer_glass);
            if let Some(err) = session.failing()
                && cv_h >= 20 * s
                && gw >= 40 * s
            {
                let rib_h = 15 * s;
                let msg = format!("! {}", err.lines().next().unwrap_or(err));
                hud::fill_rect_argb(panel, gx + s, cv_y + s, gw - 2 * s, rib_h, 0xE63A_0E16);
                hud::fill_rect_argb(panel, gx + s, cv_y + s + rib_h, gw - 2 * s, s, pal.err);
                let max_c = ((gw.saturating_sub(12 * s)) / (cell_w * s).max(1)).max(6) as usize;
                hud::draw_text_argb(panel, &msg, gx + 6 * s, cv_y + 4 * s, s, max_c, pal.err);
            }
            self.layout.hits.push((
                Rect {
                    x: ox + gx,
                    y: oy + cv_y,
                    w: gw,
                    h: cv_h,
                },
                HitTarget::GraphCanvas,
            ));
        }

        // ---- 3. Houdini Contextual Parameter Pane (when unfolded) ----
        if let Some((px, py, pw, ph)) = param_pane {
            self.render_houdini_param_pane(panel, session, info, ox, oy, px, py, pw, ph, wide, s);
        } else {
            self.layout.param_total_count = 0;
            self.layout.visible_param_rows = 0;
        }
    }
}
