//! `GRAPH` tab rendering: 4-mode interactive Node Graph canvas (`nebula`,
//! `ring`, `flow`, `seed`) paired with the Houdini-style contextual parameter
//! pane (live scrubbers, vector chips, color swatches, inline numeric edit).

use entelechy_kernel::clock::now as clock_now;
use std::sync::Arc;

use entelechy_kernel::Value;
use entelechy_session::Session;
use entelechy_stage::hud;

use crate::graph_canvas::{GraphLayoutMode, GraphNodeKind};

use super::code_view::{contains_ci, fnv_str, render_code_viewport};
use super::helpers::{
    component_label, flag_option_mask, format_f64, format_float, matrix_summary, scalar_fill_ratio,
    value_differs_from_default, value_to_dir3, value_to_xy, vec_color_swatch,
};
use super::icons::StudioIcon;
use super::render::{
    blend_rect_argb, blend_word_argb, draw_micro_triangle, draw_tapered_h, draw_tapered_v,
    feather_rect_edges,
};
use super::{
    AI_TOUCH_FLASH, CollapsedEdgeSide, GraphPaneMode, HitTarget, Inspector, InspectorFrameInfo,
    PaneCollapse, Rect, ScrollKind, SplitterKind,
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct KernelViewKey {
    selected_id: Option<String>,
    runtime_rev: u64,
    history_rev: u64,
    graph_ptr: usize,
    capsule_sig: u64,
}

#[derive(Debug)]
pub(super) struct KernelViewCache {
    key: KernelViewKey,
    meta_line: String,
    source: String,
    content_hash: u64,
    raw_lines: usize,
    owner_item: Option<String>,
}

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

        if self.graph_canvas_collapsed {
            self.graph.clear_viewport();
            self.graph.sync_layout(session);
            let edge_t = 8 * s;
            let edge_gap = 2 * s;
            let body_top = body_y + 4 * s;
            let avail_h = body_h.saturating_sub(8 * s);
            let has_graph_status = self.graph.selected().is_some() || info.preview_node.is_some();
            if wide || self.graph_tool_solo {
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

        let (gx, gy, gw, gh, param_pane) = if self.graph_params_collapsed {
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
            let gw = ((usable_w as f32 * self.graph_split_ratio).round() as u32)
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
            let gh = ((total_h as f32 * self.graph_split_ratio).round() as u32)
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
        let graph_q = if self.search_open {
            self.search_query.trim()
        } else {
            ""
        };
        self.graph.set_search_query(graph_q);
        if self.search_open && !graph_q.is_empty() && self.graph_pane_mode == GraphPaneMode::Params
        {
            let matches = self.graph.search_matches(session, graph_q);
            self.layout.search_total = matches.len();
            self.layout.search_current = if matches.is_empty() {
                0
            } else {
                (self.search_match_idx % matches.len()) + 1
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

    #[allow(clippy::too_many_arguments)]
    fn render_houdini_param_pane(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        pane_x: u32,
        pane_y: u32,
        pane_w: u32,
        pane_h: u32,
        wide: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let max_cols = (pane_w / char_w).max(10) as usize;
        let pane_bottom = pane_y.saturating_add(pane_h);
        let fold_icon = if wide {
            StudioIcon::ChevronRight
        } else {
            StudioIcon::ChevronDown
        };
        let fold_w = 14 * s;
        let hdr_h = 13 * s;
        let fold_x = pane_x + pane_w.saturating_sub(fold_w);
        self.draw_icon_button(
            panel,
            ox,
            oy,
            fold_x,
            pane_y,
            fold_w,
            hdr_h,
            fold_icon,
            s,
            false,
            HitTarget::ToggleGraphParams,
        );

        let Some(graph) = session.graph() else {
            self.layout.param_total_count = 0;
            hud::draw_text_argb(
                panel,
                "no scene loaded",
                pane_x,
                pane_y + 3 * s,
                s,
                (fold_x.saturating_sub(pane_x + 4 * s) / char_w).max(6) as usize,
                pal.muted,
            );
            return;
        };

        let selected_detail = self.graph.selected().and_then(|id| {
            self.graph
                .inspect_node(session, id, &info.stats.busiest_nodes)
        });

        let mut list_y = pane_y;
        let overrides = session.params();

        // Contextual Header Strip (Node Identity + [pv]/[expand]/[all]/[>] OR Scene Params + [reset all]/[>])
        let scoped_params: Vec<&entelechy_graph::GraphParam> = if let Some(ref detail) =
            selected_detail
        {
            let mut right_edge = fold_x.saturating_sub(3 * s);

            let all_w = (3 * cell_w + 8) * s;
            let all_x = right_edge.saturating_sub(all_w);
            self.draw_button(
                panel,
                ox,
                oy,
                all_x,
                list_y,
                all_w,
                hdr_h,
                "all",
                s,
                false,
                HitTarget::GraphSelectNode(None),
            );
            right_edge = all_x.saturating_sub(3 * s);

            match detail.kind {
                GraphNodeKind::Node => {
                    if session.scene_is_writable() && !detail.id.contains('.') {
                        let del_w = 14 * s;
                        let del_x = right_edge.saturating_sub(del_w);
                        self.draw_icon_button(
                            panel,
                            ox,
                            oy,
                            del_x,
                            list_y,
                            del_w,
                            hdr_h,
                            StudioIcon::Clear,
                            s,
                            false,
                            HitTarget::GraphDeleteSelected,
                        );
                        right_edge = del_x.saturating_sub(3 * s);
                    }
                    let is_pv = info.preview_node.as_deref() == Some(detail.id.as_str());
                    let pv_w = 14 * s;
                    let pv_x = right_edge.saturating_sub(pv_w);
                    let target = if is_pv { None } else { Some(detail.id.clone()) };
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        pv_x,
                        list_y,
                        pv_w,
                        hdr_h,
                        StudioIcon::Preview,
                        s,
                        is_pv,
                        HitTarget::SelectPreviewNode(target),
                    );
                    right_edge = pv_x.saturating_sub(4 * s);
                }
                GraphNodeKind::Draft => {
                    let del_w = 14 * s;
                    let del_x = right_edge.saturating_sub(del_w);
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        del_x,
                        list_y,
                        del_w,
                        hdr_h,
                        StudioIcon::Clear,
                        s,
                        true,
                        HitTarget::GraphDeleteSelected,
                    );
                    right_edge = del_x.saturating_sub(4 * s);
                }
                GraphNodeKind::Subgraph => {
                    if let Some(pfx) = detail.id.strip_prefix("grp:") {
                        let exp_w = (6 * cell_w + 17) * s;
                        let exp_x = right_edge.saturating_sub(exp_w);
                        self.draw_icon_label_button(
                            panel,
                            ox,
                            oy,
                            exp_x,
                            list_y,
                            exp_w,
                            hdr_h,
                            StudioIcon::UnfoldAll,
                            Some("expand"),
                            s,
                            true,
                            HitTarget::GraphExpandGroup(pfx.to_owned()),
                        );
                        right_edge = exp_x.saturating_sub(4 * s);
                    }
                }
                GraphNodeKind::Output => {
                    let is_final = info.preview_node.is_none();
                    let pv_w = 14 * s;
                    let pv_x = right_edge.saturating_sub(pv_w);
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        pv_x,
                        list_y,
                        pv_w,
                        hdr_h,
                        StudioIcon::Preview,
                        s,
                        is_final,
                        HitTarget::SelectPreviewNode(None),
                    );
                    right_edge = pv_x.saturating_sub(4 * s);
                }
                GraphNodeKind::Input => {}
            }

            let title = match detail.kind {
                GraphNodeKind::Node => {
                    let k_tag = match (&detail.kernel, detail.generation) {
                        (Some(k), Some(g)) => format!(" · {k} g{g}"),
                        (Some(k), None) => format!(" · {k}"),
                        _ => String::new(),
                    };
                    let ms_tag = detail
                        .gpu_ms
                        .map(|ms| format!(" · {ms:.2}ms"))
                        .unwrap_or_default();
                    format!("{}{k_tag}{ms_tag}", detail.id)
                }
                GraphNodeKind::Subgraph => {
                    let clean = detail.id.trim_start_matches("grp:");
                    if detail.tool_annotated {
                        let ms_tag = detail
                            .gpu_ms
                            .map(|ms| format!(" · {ms:.2}ms"))
                            .unwrap_or_default();
                        format!("{clean} · @tool{ms_tag}")
                    } else {
                        format!("{clean} ({} nodes)", detail.child_nodes.len())
                    }
                }
                GraphNodeKind::Draft => {
                    let k = detail.kernel.as_deref().unwrap_or("draft");
                    format!("draft · {} · {k}", detail.id)
                }
                GraphNodeKind::Input => format!("input · {}", detail.id.trim_start_matches("in:")),
                GraphNodeKind::Output => {
                    format!("output · {}", detail.id.trim_start_matches("out:"))
                }
            };
            let title_cols = (right_edge.saturating_sub(pane_x + 2 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(
                panel,
                &title,
                pane_x,
                list_y + 3 * s,
                s,
                title_cols,
                pal.accent,
            );
            list_y += hdr_h + 2 * s;
            if let Some(doc) = detail.doc.as_deref()
                && list_y + 10 * s < pane_bottom
            {
                hud::draw_text_argb(panel, doc, pane_x, list_y, s, max_cols, pal.text);
                list_y += 10 * s;
            }

            graph
                .params
                .iter()
                .filter(|p| detail.graph_params.iter().any(|gp| gp == &p.name))
                .collect()
        } else {
            let overridden_count = graph
                .params
                .iter()
                .filter(|p| {
                    overrides
                        .get(&p.name)
                        .is_some_and(|v| value_differs_from_default(v, &p.default))
                })
                .count();
            let mut right_edge = fold_x.saturating_sub(3 * s);
            if overridden_count > 0 {
                let rst_w = (3 * cell_w + 17) * s;
                let rst_x = right_edge.saturating_sub(rst_w);
                self.draw_icon_label_button(
                    panel,
                    ox,
                    oy,
                    rst_x,
                    list_y,
                    rst_w,
                    hdr_h,
                    StudioIcon::Reset,
                    Some("all"),
                    s,
                    false,
                    HitTarget::ParamResetAll,
                );
                right_edge = rst_x.saturating_sub(4 * s);
            }
            let lbl_base = "scene params";
            let cnt_tag = format!(" ({})", graph.params.len());
            let mod_tag = if overridden_count > 0 {
                format!(" · {overridden_count} mod")
            } else {
                String::new()
            };
            let hdr_y = list_y + 2 * s;
            let mut hx = pane_x;
            let base_cols = (right_edge.saturating_sub(hx) / char_w).max(4) as usize;
            hud::draw_text_argb(panel, lbl_base, hx, hdr_y, s, base_cols, pal.ivory);
            hx += (lbl_base.chars().count().min(base_cols) as u32) * char_w;
            if hx + char_w <= right_edge {
                let cnt_cols = (right_edge.saturating_sub(hx) / char_w) as usize;
                hud::draw_text_argb(panel, &cnt_tag, hx, hdr_y, s, cnt_cols, pal.muted);
                hx += (cnt_tag.chars().count().min(cnt_cols) as u32) * char_w;
            }
            if !mod_tag.is_empty() && hx + char_w <= right_edge {
                let mod_cols = (right_edge.saturating_sub(hx) / char_w) as usize;
                hud::draw_text_argb(panel, &mod_tag, hx, hdr_y, s, mod_cols, pal.accent);
            }
            list_y += hdr_h + 3 * s;

            graph.params.iter().collect()
        };

        // Contextual mode toggle strip: [sliders params] ([bolt tool]) [kernel] ...
        let is_tool_node = selected_detail
            .as_ref()
            .is_some_and(crate::graph_canvas::GraphNodeDetail::is_tool_node);
        let effective_mode = if self.graph_pane_mode == GraphPaneMode::Tool && !is_tool_node {
            GraphPaneMode::Params
        } else {
            self.graph_pane_mode
        };
        let mode_h = 13 * s;
        let params_w = (6 * cell_w + 17) * s;
        let tool_w = (4 * cell_w + 17) * s;
        let kernel_w = (6 * cell_w + 17) * s;
        let mut tab_x = pane_x;
        self.draw_icon_label_button(
            panel,
            ox,
            oy,
            tab_x,
            list_y,
            params_w,
            mode_h,
            StudioIcon::Sliders,
            Some("params"),
            s,
            effective_mode == GraphPaneMode::Params,
            HitTarget::SetGraphPane(GraphPaneMode::Params),
        );
        tab_x += params_w + 3 * s;
        if is_tool_node {
            self.draw_icon_label_button(
                panel,
                ox,
                oy,
                tab_x,
                list_y,
                tool_w,
                mode_h,
                StudioIcon::Bolt,
                Some("tool"),
                s,
                effective_mode == GraphPaneMode::Tool,
                HitTarget::SetGraphPane(GraphPaneMode::Tool),
            );
            tab_x += tool_w + 3 * s;
        }
        self.draw_icon_label_button(
            panel,
            ox,
            oy,
            tab_x,
            list_y,
            kernel_w,
            mode_h,
            StudioIcon::DocKernel,
            Some("kernel"),
            s,
            effective_mode == GraphPaneMode::Kernel,
            HitTarget::SetGraphPane(GraphPaneMode::Kernel),
        );
        let mode_strip_end = tab_x + kernel_w;

        // Compact Tool-Solo toggle ([solo] hides Graph Canvas for an unobstructed
        // right-edge tool dock; [graph] restores the full node graph). Skip `[solo]`
        // on `Kernel` mode so the kernel toolbar icons never collide with it, and
        // reserve `mode_strip_right` whenever `[graph]` is shown.
        let mut mode_strip_right = pane_x + pane_w;
        if (is_tool_node && effective_mode != GraphPaneMode::Kernel) || self.graph_canvas_collapsed
        {
            let (s_icon, s_lbl, s_accent) = if self.graph_canvas_collapsed {
                (StudioIcon::TabGraph, "graph", true)
            } else {
                (StudioIcon::Fit, "solo", false)
            };
            let sw = (s_lbl.len() as u32 * cell_w + 17) * s;
            let sx = pane_x + pane_w.saturating_sub(sw);
            if sx >= mode_strip_end + 4 * s {
                self.draw_icon_label_button(
                    panel,
                    ox,
                    oy,
                    sx,
                    list_y,
                    sw,
                    mode_h,
                    s_icon,
                    Some(s_lbl),
                    s,
                    s_accent,
                    HitTarget::ToggleGraphCanvasSolo,
                );
                mode_strip_right = sx.saturating_sub(4 * s);
            }
        }
        draw_tapered_h(
            panel,
            pane_x,
            list_y + mode_h + 2 * s,
            pane_w,
            s,
            crate::theme::scale_alpha(pal.muted, 1, 7),
        );

        if effective_mode == GraphPaneMode::Tool
            && let Some(ref detail) = selected_detail
        {
            list_y += mode_h + 6 * s;
            self.render_tool_pane(
                panel,
                session,
                info,
                detail,
                &scoped_params,
                ox,
                oy,
                pane_x,
                list_y,
                pane_w,
                pane_bottom,
                s,
            );
            return;
        }

        if effective_mode == GraphPaneMode::Kernel {
            let kview = self.ensure_kernel_view(session, selected_detail.as_ref());
            self.layout.param_total_count = 0;
            self.layout.visible_param_rows = 0;

            let btn_y = list_y;
            let mut body_top = list_y + mode_h + 5 * s;
            if !kview.meta_line.is_empty() && body_top + 10 * s < pane_bottom {
                hud::draw_text_argb(
                    panel,
                    &kview.meta_line,
                    pane_x,
                    body_top,
                    s,
                    max_cols,
                    pal.secondary,
                );
                body_top += 11 * s;
            }
            // Frosted Proof-Carrying Certificate card when this Kernel has been proved.
            if let Some(ref detail) = selected_detail
                && let (Some(kid), Some(generation)) = (&detail.kernel, detail.generation)
                && let Some(proof) = self.proof_cache.get(kid, generation).cloned()
            {
                let has_eg = proof.egraph_line.is_some();
                let card_h = if has_eg { 34 * s } else { 24 * s };
                if body_top + card_h + 16 * s < pane_bottom {
                    let is_ok = proof.badge == crate::graph_canvas::ProofBadge::Proved;
                    let accent_col = if is_ok { pal.ok } else { pal.node_output };
                    blend_rect_argb(
                        panel,
                        pane_x,
                        body_top,
                        pane_w,
                        card_h,
                        crate::theme::scale_alpha(pal.card_bg, 2, 5),
                    );
                    draw_tapered_v(panel, pane_x, body_top, 2 * s, card_h, accent_col);
                    super::icons::draw_icon(
                        panel,
                        pane_x + 6 * s,
                        body_top + 3 * s,
                        s,
                        accent_col,
                        StudioIcon::Shield,
                    );
                    let p_cols = max_cols.saturating_sub(3);
                    hud::draw_text_argb(
                        panel,
                        &proof.detail_line,
                        pane_x + 16 * s,
                        body_top + 3 * s,
                        s,
                        p_cols,
                        accent_col,
                    );
                    hud::draw_text_argb(
                        panel,
                        &proof.bounds_line,
                        pane_x + 6 * s,
                        body_top + 13 * s,
                        s,
                        max_cols.saturating_sub(1),
                        pal.ivory,
                    );
                    if let Some(eg) = &proof.egraph_line {
                        hud::draw_text_argb(
                            panel,
                            eg,
                            pane_x + 6 * s,
                            body_top + 23 * s,
                            s,
                            max_cols.saturating_sub(1),
                            pal.secondary,
                        );
                    }
                    body_top += card_h + 4 * s;
                }
            }
            let code_h = pane_bottom.saturating_sub(body_top);
            let stats = render_code_viewport(
                self,
                panel,
                ox,
                oy,
                pane_x,
                body_top,
                pane_w,
                code_h,
                &kview.source,
                kview.content_hash,
                kview.raw_lines,
                self.kernel_scroll,
                super::syntax::SyntaxMode::Code,
                ScrollKind::GraphKernel,
                HitTarget::GraphKernelArea,
                s,
            );
            self.layout.graph_kernel_visible = stats.visible;
            self.layout.graph_kernel_total = stats.total;
            let max_k_scroll = stats.total.saturating_sub(stats.visible.max(1));
            if self.kernel_scroll > max_k_scroll {
                self.kernel_scroll = max_k_scroll;
            }

            let mut k_right = mode_strip_right;
            let k_btn_w = 14 * s;
            let copy_x = k_right.saturating_sub(k_btn_w);
            self.draw_icon_button(
                panel,
                ox,
                oy,
                copy_x,
                btn_y,
                k_btn_w,
                mode_h,
                StudioIcon::Copy,
                s,
                false,
                HitTarget::CopySelectedKernel,
            );
            k_right = copy_x.saturating_sub(3 * s);
            if stats.foldable_blocks > 0 {
                let fold_x = k_right.saturating_sub(k_btn_w);
                if fold_x > mode_strip_end + 3 * s {
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        fold_x,
                        btn_y,
                        k_btn_w,
                        mode_h,
                        if stats.all_folded {
                            StudioIcon::UnfoldAll
                        } else {
                            StudioIcon::FoldAll
                        },
                        s,
                        stats.all_folded,
                        HitTarget::ToggleCodeFoldAll(kview.content_hash),
                    );
                    k_right = fold_x.saturating_sub(3 * s);
                }
            }
            if let Some(rel) = &kview.owner_item {
                let open_x = k_right.saturating_sub(k_btn_w);
                if open_x > mode_strip_end + 3 * s {
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        open_x,
                        btn_y,
                        k_btn_w,
                        mode_h,
                        StudioIcon::OpenCapsule,
                        s,
                        false,
                        HitTarget::OpenCapsuleItem(rel.clone()),
                    );
                    k_right = open_x.saturating_sub(3 * s);
                }
                #[cfg(feature = "documents")]
                if session.scene_is_writable()
                    && (rel.ends_with(".ent")
                        || rel.ends_with(".esn")
                        || rel.ends_with(".replay")
                        || rel.ends_with(".csv")
                        || rel.ends_with(".json")
                        || rel.ends_with(".txt"))
                {
                    let edit_x = k_right.saturating_sub(k_btn_w);
                    if edit_x > mode_strip_end + 3 * s {
                        self.draw_icon_button(
                            panel,
                            ox,
                            oy,
                            edit_x,
                            btn_y,
                            k_btn_w,
                            mode_h,
                            StudioIcon::ToolBrush,
                            s,
                            false,
                            HitTarget::EditKernelInCapsule {
                                relative: rel.clone(),
                                node_id: selected_detail.as_ref().map(|d| d.id.clone()),
                            },
                        );
                        k_right = edit_x.saturating_sub(3 * s);
                    }
                }
            }
            if let Some(ref detail) = selected_detail
                && detail.kind == GraphNodeKind::Node
                && detail.kernel.is_some()
            {
                let opt_x = k_right.saturating_sub(k_btn_w);
                if opt_x > mode_strip_end + 3 * s {
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        opt_x,
                        btn_y,
                        k_btn_w,
                        mode_h,
                        StudioIcon::Bolt,
                        s,
                        false,
                        HitTarget::OptimizeNode(detail.id.clone()),
                    );
                    k_right = opt_x.saturating_sub(3 * s);
                }
                let prove_x = k_right.saturating_sub(k_btn_w);
                if prove_x > mode_strip_end + 3 * s {
                    let proved = detail
                        .kernel
                        .as_deref()
                        .zip(detail.generation)
                        .and_then(|(k, g)| self.proof_cache.get(k, g))
                        .is_some_and(|p| p.badge == crate::graph_canvas::ProofBadge::Proved);
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        prove_x,
                        btn_y,
                        k_btn_w,
                        mode_h,
                        StudioIcon::Shield,
                        s,
                        proved,
                        HitTarget::ProveNode(detail.id.clone()),
                    );
                }
            }
            return;
        }

        list_y += mode_h + 5 * s;

        let scoped_params: Vec<&entelechy_graph::GraphParam> =
            if self.search_open && !self.search_query.trim().is_empty() {
                let q = self.search_query.trim().to_lowercase();
                let filtered: Vec<&entelechy_graph::GraphParam> = scoped_params
                    .iter()
                    .copied()
                    .filter(|p| contains_ci(&p.name, &q) || contains_ci(&p.ty, &q))
                    .collect();
                // If a node was matched by node name and none of its param names contain `q`,
                // keep the selected node's params visible for immediate tweaking.
                if filtered.is_empty() && selected_detail.is_some() {
                    scoped_params
                } else {
                    filtered
                }
            } else {
                scoped_params
            };

        let node_params_filtered: Vec<&crate::graph_canvas::NodeParamEntry> =
            if let Some(ref detail) = selected_detail
                && detail.kind == GraphNodeKind::Node
            {
                if self.search_open && !self.search_query.trim().is_empty() {
                    let q = self.search_query.trim().to_lowercase();
                    let filtered: Vec<&crate::graph_canvas::NodeParamEntry> = detail
                        .node_params
                        .iter()
                        .filter(|p| contains_ci(&p.name, &q) || contains_ci(&p.ty, &q))
                        .collect();
                    if filtered.is_empty() {
                        detail.node_params.iter().collect()
                    } else {
                        filtered
                    }
                } else {
                    detail.node_params.iter().collect()
                }
            } else {
                Vec::new()
            };

        enum ParamRow<'a> {
            Scene(&'a entelechy_graph::GraphParam),
            Node {
                node_id: &'a str,
                entry: &'a crate::graph_canvas::NodeParamEntry,
                can_edit: bool,
            },
        }
        impl<'a> ParamRow<'a> {
            fn name(&self) -> &'a str {
                match self {
                    Self::Scene(p) => p.name.as_str(),
                    Self::Node { entry, .. } => entry.name.as_str(),
                }
            }
        }

        let mut rows: Vec<ParamRow<'_>> =
            Vec::with_capacity(scoped_params.len() + node_params_filtered.len());
        for p in &scoped_params {
            rows.push(ParamRow::Scene(p));
        }
        if let Some(ref detail) = selected_detail
            && detail.kind == GraphNodeKind::Node
        {
            let can_edit = !detail.id.contains('.');
            for entry in &node_params_filtered {
                rows.push(ParamRow::Node {
                    node_id: detail.id.as_str(),
                    entry,
                    can_edit,
                });
            }
        }

        let scene_ui_meta = self.ensure_scene_param_ui_meta(session);
        let search_active = self.search_open && !self.search_query.trim().is_empty();

        // Group parameters cleanly:
        // 1. Honor explicit `@group("...")` / `@param(group = "...")` declarations first.
        // 2. For ungrouped params, automatically cluster contiguous runs of 2+ params
        //    sharing an underscore prefix (`start_*`, `force_*`, `eye_*`, ...) and
        //    strip the redundant prefix on child labels.
        // Every group header is clickable to fold/unfold (search temporarily shows matches).
        enum DisplayItem<'a> {
            GroupHeader {
                key: String,
                title: String,
                count: usize,
                folded: bool,
            },
            Param {
                row: ParamRow<'a>,
                display_name: &'a str,
            },
            RecordField {
                node_opt: Option<String>,
                parent_name: String,
                field_idx: usize,
                field_name: Option<String>,
                value: Value,
                default: Value,
                can_edit: bool,
            },
        }
        let expanded_records = &self.expanded_records;
        let scrub_ref = &self.scrub;
        let collect_record_children = |row: &ParamRow<'_>| match row {
            ParamRow::Scene(p) => {
                let key = format!("rec:scene:{}", p.name);
                let val = overrides.get(&p.name).unwrap_or(&p.default);
                if expanded_records.contains(&key)
                    && let Value::Record(fields) = val
                {
                    let def_fields = match &p.default {
                        Value::Record(df) => Some(df.as_slice()),
                        _ => None,
                    };
                    let field_names = selected_detail
                        .as_ref()
                        .and_then(|d| d.param_ui_meta.get(&p.name))
                        .or_else(|| scene_ui_meta.get(&p.name))
                        .map(|m| m.struct_fields.as_slice());
                    Some((
                        None::<String>,
                        p.name.clone(),
                        true,
                        fields
                            .iter()
                            .enumerate()
                            .map(|(i, v)| {
                                let d = def_fields
                                    .and_then(|df| df.get(i))
                                    .cloned()
                                    .unwrap_or_else(|| v.clone());
                                let fname = field_names.and_then(|ns| ns.get(i)).cloned();
                                (i, fname, v.clone(), d)
                            })
                            .collect::<Vec<_>>(),
                    ))
                } else {
                    None
                }
            }
            ParamRow::Node {
                node_id,
                entry,
                can_edit,
            } => {
                let key = format!("rec:node:{node_id}:{}", entry.name);
                let live_val = scrub_ref
                    .as_ref()
                    .filter(|d| d.node.as_deref() == Some(*node_id) && d.name == entry.name)
                    .map(|d| &d.current_value)
                    .unwrap_or(&entry.value);
                if expanded_records.contains(&key)
                    && let Value::Record(fields) = live_val
                {
                    let def_fields = match &entry.default {
                        Value::Record(df) => Some(df.as_slice()),
                        _ => None,
                    };
                    let field_names = entry.ui_meta.struct_fields.as_slice();
                    Some((
                        Some((*node_id).to_owned()),
                        entry.name.clone(),
                        *can_edit,
                        fields
                            .iter()
                            .enumerate()
                            .map(|(i, v)| {
                                let d = def_fields
                                    .and_then(|df| df.get(i))
                                    .cloned()
                                    .unwrap_or_else(|| v.clone());
                                let fname = field_names.get(i).cloned();
                                (i, fname, v.clone(), d)
                            })
                            .collect::<Vec<_>>(),
                    ))
                } else {
                    None
                }
            }
        };
        let row_explicit_group = |row: &ParamRow<'_>| -> Option<String> {
            let meta = match row {
                ParamRow::Scene(p) => selected_detail
                    .as_ref()
                    .and_then(|d| d.param_ui_meta.get(&p.name))
                    .or_else(|| scene_ui_meta.get(&p.name)),
                ParamRow::Node { entry, .. } => Some(&entry.ui_meta),
            };
            meta.and_then(|m| m.group.as_deref())
                .map(str::trim)
                .filter(|g| !g.is_empty())
                .map(str::to_owned)
        };
        let mut display_items: Vec<DisplayItem<'_>> = Vec::with_capacity(rows.len() + 6);
        let mut queue = std::collections::VecDeque::from(rows);
        while let Some(first) = queue.pop_front() {
            if let Some(exp_group) = row_explicit_group(&first) {
                let key = format!("g:{}", exp_group.to_ascii_lowercase());
                let mut group_rows = vec![first];
                while queue
                    .front()
                    .and_then(row_explicit_group)
                    .is_some_and(|g| g.eq_ignore_ascii_case(&exp_group))
                {
                    group_rows.push(queue.pop_front().expect("checked front"));
                }
                let folded = !search_active && self.folded_param_groups.contains(&key);
                display_items.push(DisplayItem::GroupHeader {
                    key,
                    title: exp_group.to_ascii_uppercase(),
                    count: group_rows.len(),
                    folded,
                });
                if !folded {
                    for row in group_rows {
                        let display_name = row.name();
                        let expanded_children = collect_record_children(&row);
                        display_items.push(DisplayItem::Param { row, display_name });
                        if let Some((node_opt, parent_name, can_edit, children)) = expanded_children
                        {
                            for (field_idx, field_name, value, default) in children {
                                display_items.push(DisplayItem::RecordField {
                                    node_opt: node_opt.clone(),
                                    parent_name: parent_name.clone(),
                                    field_idx,
                                    field_name,
                                    value,
                                    default,
                                    can_edit,
                                });
                            }
                        }
                    }
                }
                continue;
            }
            if let Some((pfx, first_rest)) = split_param_prefix(first.name())
                && queue.front().is_some_and(|next| {
                    row_explicit_group(next).is_none()
                        && split_param_prefix(next.name())
                            .is_some_and(|(next_pfx, _)| next_pfx == pfx)
                })
            {
                let key = format!("p:{}", pfx.to_ascii_lowercase());
                let mut group_rows = vec![(first, first_rest)];
                while queue.front().is_some_and(|next| {
                    row_explicit_group(next).is_none()
                        && split_param_prefix(next.name())
                            .is_some_and(|(next_pfx, _)| next_pfx == pfx)
                }) {
                    let next = queue.pop_front().expect("checked front");
                    let rest = split_param_prefix(next.name())
                        .map(|(_, r)| r)
                        .unwrap_or_else(|| next.name());
                    group_rows.push((next, rest));
                }
                let folded = !search_active && self.folded_param_groups.contains(&key);
                display_items.push(DisplayItem::GroupHeader {
                    key,
                    title: pfx.to_ascii_uppercase(),
                    count: group_rows.len(),
                    folded,
                });
                if !folded {
                    for (row, display_name) in group_rows {
                        let expanded_children = collect_record_children(&row);
                        display_items.push(DisplayItem::Param { row, display_name });
                        if let Some((node_opt, parent_name, can_edit, children)) = expanded_children
                        {
                            for (field_idx, field_name, value, default) in children {
                                display_items.push(DisplayItem::RecordField {
                                    node_opt: node_opt.clone(),
                                    parent_name: parent_name.clone(),
                                    field_idx,
                                    field_name,
                                    value,
                                    default,
                                    can_edit,
                                });
                            }
                        }
                    }
                }
                continue;
            }
            let display_name = first.name();
            let expanded_children = collect_record_children(&first);
            display_items.push(DisplayItem::Param {
                row: first,
                display_name,
            });
            if let Some((node_opt, parent_name, can_edit, children)) = expanded_children {
                for (field_idx, field_name, value, default) in children {
                    display_items.push(DisplayItem::RecordField {
                        node_opt: node_opt.clone(),
                        parent_name: parent_name.clone(),
                        field_idx,
                        field_name,
                        value,
                        default,
                        can_edit,
                    });
                }
            }
        }

        let total = display_items.len();
        self.layout.param_total_count = total;

        // Reserve space at the bottom for compact node wiring / draft params when inspecting a node.
        let mut info_lines: Vec<(String, u32)> = Vec::new();
        if let Some(ref detail) = selected_detail {
            if detail.node_params.is_empty() && !detail.literal_params.is_empty() {
                let joined: Vec<String> = detail
                    .literal_params
                    .iter()
                    .take(4)
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect();
                info_lines.push((format!("law: {}", joined.join("  ")), pal.text));
            }
            if !detail.inputs.is_empty() {
                let joined: Vec<String> = detail
                    .inputs
                    .iter()
                    .take(4)
                    .map(|(port, src, is_st)| {
                        let arrow = if *is_st { "<~" } else { "<-" };
                        format!("{port} {arrow} {src}")
                    })
                    .collect();
                info_lines.push((
                    format!("in: {}", joined.join(", ")),
                    if detail.is_state_holder {
                        pal.accent
                    } else {
                        pal.secondary
                    },
                ));
            }
            if !detail.outputs.is_empty() {
                info_lines.push((format!("out: {}", detail.outputs.join(", ")), pal.ok));
            }
            if !detail.child_nodes.is_empty() {
                let preview: Vec<&str> = detail
                    .child_nodes
                    .iter()
                    .take(5)
                    .map(String::as_str)
                    .collect();
                let more = if detail.child_nodes.len() > 5 {
                    format!(" +{}", detail.child_nodes.len() - 5)
                } else {
                    String::new()
                };
                info_lines.push((format!("nodes: {}{more}", preview.join(", ")), pal.muted));
            }
        }
        let info_h = if info_lines.is_empty() {
            0
        } else {
            (info_lines.len().min(3) as u32 * 10 + 4) * s
        };

        if total == 0 {
            self.layout.visible_param_rows = 1;
            let mut y = list_y;
            if selected_detail.is_none() {
                hud::draw_text_argb(
                    panel,
                    "no scene params · click a node to inspect",
                    pane_x,
                    y + 2 * s,
                    s,
                    max_cols,
                    pal.muted,
                );
            } else if info_lines.is_empty() {
                hud::draw_text_argb(
                    panel,
                    "no bound params on this node",
                    pane_x,
                    y + 2 * s,
                    s,
                    max_cols,
                    pal.muted,
                );
            } else {
                for (line, col) in &info_lines {
                    if y + 10 * s > pane_bottom {
                        break;
                    }
                    hud::draw_text_argb(panel, line, pane_x, y + s, s, max_cols, *col);
                    y += 10 * s;
                }
            }
            return;
        }

        let list_h = pane_bottom.saturating_sub(list_y + info_h + 2 * s);
        let has_sb_guess = total * (19 * s) as usize > list_h as usize;
        let card_w_est = if has_sb_guess {
            pane_w.saturating_sub(7 * s)
        } else {
            pane_w
        };
        let single_line = card_w_est >= 176 * s;
        let row_h = if single_line { 19 * s } else { 25 * s };
        let visible = (list_h / row_h).max(1) as usize;
        self.layout.visible_param_rows = visible;
        let start = self.param_scroll.min(total.saturating_sub(visible));
        let end = (start + visible).min(total);
        let has_sb = total > visible;
        let card_w = if has_sb {
            pane_w.saturating_sub(7 * s)
        } else {
            pane_w
        };
        if has_sb {
            self.draw_scrollbar(
                panel,
                ox,
                oy,
                pane_x + pane_w.saturating_sub(4 * s),
                list_y,
                list_h,
                total,
                visible,
                start,
                false,
                ScrollKind::Params,
                s,
            );
        }

        let has_promote_gutter = selected_detail.as_ref().is_some_and(|d| {
            d.kind == GraphNodeKind::Node && !d.id.contains('.') && !d.node_params.is_empty()
        });
        let gutter_w = if has_promote_gutter { 24 * s } else { 13 * s };

        let now = clock_now();
        let mut y = list_y;
        for item in &display_items[start..end] {
            match item {
                DisplayItem::GroupHeader {
                    key,
                    title,
                    count,
                    folded,
                } => {
                    let hdr_rect = Rect {
                        x: ox + pane_x,
                        y: oy + y,
                        w: card_w,
                        h: row_h.saturating_sub(s),
                    };
                    let hdr_hov = self
                        .hover_pos
                        .is_some_and(|(hx, hy)| hdr_rect.contains(hx, hy));
                    if hdr_hov {
                        blend_rect_argb(
                            panel,
                            pane_x,
                            y + s,
                            card_w,
                            row_h.saturating_sub(2 * s),
                            crate::theme::scale_alpha_f32(
                                pal.row_hover_bg,
                                self.mist_alpha(0.18, 0.42),
                            ),
                        );
                    }
                    let hdr_y = y + row_h.saturating_sub(11 * s);
                    let tri_cx = pane_x + 6 * s;
                    let tri_cy = hdr_y + 3 * s;
                    let tri_col = if hdr_hov {
                        pal.ivory
                    } else if *folded {
                        pal.accent
                    } else {
                        crate::theme::scale_alpha(pal.accent, 3, 4)
                    };
                    draw_micro_triangle(
                        panel,
                        tri_cx,
                        tri_cy,
                        2 * s,
                        if *folded {
                            CollapsedEdgeSide::Left
                        } else {
                            CollapsedEdgeSide::Top
                        },
                        tri_col,
                    );
                    let gx = pane_x + 12 * s;
                    let title_w = (title.len() as u32) * char_w;
                    let cnt_txt = format!(" {count}");
                    let cnt_w = (cnt_txt.len() as u32) * char_w;
                    let max_hdr = card_w.saturating_sub(18 * s);
                    if title_w < max_hdr {
                        hud::draw_text_argb(
                            panel,
                            title,
                            gx,
                            hdr_y,
                            s,
                            title.len(),
                            if hdr_hov {
                                pal.ivory
                            } else {
                                crate::theme::scale_alpha(pal.accent, 4, 5)
                            },
                        );
                        let after_title = gx + title_w;
                        let line_start = if title_w + cnt_w + 8 * s < max_hdr {
                            hud::draw_text_argb(
                                panel,
                                &cnt_txt,
                                after_title,
                                hdr_y,
                                s,
                                cnt_txt.len(),
                                crate::theme::scale_alpha(pal.muted, 2, 3),
                            );
                            after_title + cnt_w + 5 * s
                        } else {
                            after_title + 5 * s
                        };
                        let line_end = pane_x + card_w.saturating_sub(4 * s);
                        if line_end > line_start + 8 * s {
                            draw_tapered_h(
                                panel,
                                line_start,
                                hdr_y + 3 * s,
                                line_end - line_start,
                                s,
                                if hdr_hov {
                                    crate::theme::scale_alpha(pal.accent, 2, 4)
                                } else {
                                    crate::theme::scale_alpha(pal.accent, 1, 4)
                                },
                            );
                        }
                    }
                    self.layout
                        .hits
                        .push((hdr_rect, HitTarget::ToggleParamGroup(key.clone())));
                    y += row_h;
                    continue;
                }
                DisplayItem::Param { row, display_name } => {
                    let (
                        node_opt,
                        name,
                        ty_str,
                        default_val,
                        val_owned,
                        is_overridden,
                        is_ai_flash,
                        can_edit,
                        ui_meta_opt,
                    ) = match row {
                        ParamRow::Scene(param) => {
                            let val = overrides.get(&param.name).unwrap_or(&param.default).clone();
                            let is_ov = value_differs_from_default(&val, &param.default);
                            let is_ai = now.is_some_and(|now| {
                                self.param_ai_touch
                                    .get(&param.name)
                                    .is_some_and(|at| now.since(*at) < AI_TOUCH_FLASH)
                            });
                            let meta = selected_detail
                                .as_ref()
                                .and_then(|d| d.param_ui_meta.get(&param.name))
                                .or_else(|| scene_ui_meta.get(&param.name));
                            (
                                None,
                                param.name.as_str(),
                                param.ty.as_str(),
                                &param.default,
                                val,
                                is_ov,
                                is_ai,
                                true,
                                meta,
                            )
                        }
                        ParamRow::Node {
                            node_id,
                            entry,
                            can_edit,
                        } => {
                            let live_val = self
                                .scrub
                                .as_ref()
                                .filter(|d| {
                                    d.node.as_deref() == Some(*node_id) && d.name == entry.name
                                })
                                .map(|d| d.current_value.clone())
                                .or_else(|| self.active_popover_node_preview(node_id, &entry.name))
                                .unwrap_or_else(|| entry.value.clone());
                            (
                                Some(*node_id),
                                entry.name.as_str(),
                                entry.ty.as_str(),
                                &entry.default,
                                live_val,
                                entry.is_overridden,
                                false,
                                *can_edit,
                                Some(&entry.ui_meta),
                            )
                        }
                    };
                    let val = &val_owned;
                    let empty_meta = entelechy_session::ParamUiMeta::default();
                    let ui_meta = ui_meta_opt.unwrap_or(&empty_meta);
                    let is_readonly = ui_meta.widget.as_deref().is_some_and(|w| {
                        w.eq_ignore_ascii_case("readonly")
                            || w.eq_ignore_ascii_case("meter")
                            || w.eq_ignore_ascii_case("gauge")
                    });
                    let can_edit = can_edit && !is_readonly;

                    let row_body_h = row_h.saturating_sub(s);
                    let row_rect = Rect {
                        x: ox + pane_x,
                        y: oy + y,
                        w: card_w,
                        h: row_body_h,
                    };
                    let is_editing = self.param_edit.as_ref().is_some_and(|e| {
                        e.node.as_deref() == node_opt && e.name == name && e.record_field.is_none()
                    });
                    let is_scrubbing = self.scrub.as_ref().is_some_and(|d| {
                        d.node.as_deref() == node_opt && d.name == name && d.record_field.is_none()
                    });
                    let row_hovered = self
                        .hover_pos
                        .is_some_and(|(hx, hy)| row_rect.contains(hx, hy));

                    // Seamless Swiss-grid row: zero outer card or zebra border at rest;
                    // soft translucent mist illuminates only on hover, active drag, or AI pulse.
                    if is_scrubbing || is_editing {
                        blend_rect_argb(
                            panel,
                            pane_x,
                            y,
                            card_w,
                            row_body_h,
                            crate::theme::scale_alpha_f32(
                                pal.row_sel_bg,
                                self.mist_alpha(0.28, 0.58),
                            ),
                        );
                    } else if is_ai_flash {
                        blend_rect_argb(
                            panel,
                            pane_x,
                            y,
                            card_w,
                            row_body_h,
                            crate::theme::scale_alpha_f32(pal.ok_bg, self.mist_alpha(0.22, 0.48)),
                        );
                    } else if row_hovered {
                        blend_rect_argb(
                            panel,
                            pane_x,
                            y,
                            card_w,
                            row_body_h,
                            crate::theme::scale_alpha_f32(
                                pal.row_hover_bg,
                                self.mist_alpha(0.16, 0.38),
                            ),
                        );
                    }

                    // Far-left semantic resonance filament (modified / AI / active hover).
                    if is_ai_flash {
                        draw_tapered_v(
                            panel,
                            pane_x,
                            y + s,
                            2 * s,
                            row_body_h.saturating_sub(2 * s),
                            pal.ok,
                        );
                    } else if is_overridden {
                        draw_tapered_v(
                            panel,
                            pane_x,
                            y + s,
                            2 * s,
                            row_body_h.saturating_sub(2 * s),
                            pal.accent,
                        );
                    } else if is_scrubbing || is_editing || row_hovered {
                        draw_tapered_v(
                            panel,
                            pane_x,
                            y + 2 * s,
                            s,
                            row_body_h.saturating_sub(4 * s),
                            crate::theme::scale_alpha(pal.accent, 2, 3),
                        );
                    } else if node_opt.is_some() {
                        draw_tapered_v(
                            panel,
                            pane_x,
                            y + 3 * s,
                            s,
                            row_body_h.saturating_sub(6 * s),
                            crate::theme::scale_alpha(pal.muted, 1, 4),
                        );
                    }

                    // Fixed right-hand action gutter so every numeric value column aligns cleanly.
                    let icon_h = 11 * s;
                    let icon_y = if single_line {
                        y + row_body_h.saturating_sub(icon_h) / 2
                    } else {
                        y + s
                    };
                    let mut action_right = pane_x + card_w - s;
                    if let Some(nid) = node_opt {
                        if can_edit {
                            let pw = 11 * s;
                            let px = action_right.saturating_sub(pw);
                            self.draw_icon_button(
                                panel,
                                ox,
                                oy,
                                px,
                                icon_y,
                                pw,
                                icon_h,
                                StudioIcon::Promote,
                                s,
                                false,
                                HitTarget::NodeParamPromote {
                                    node: nid.to_owned(),
                                    name: name.to_owned(),
                                    ty: ty_str.to_owned(),
                                },
                            );
                            action_right = px.saturating_sub(2 * s);
                            if is_overridden {
                                let rw = 11 * s;
                                let rx = action_right.saturating_sub(rw);
                                self.draw_icon_button(
                                    panel,
                                    ox,
                                    oy,
                                    rx,
                                    icon_y,
                                    rw,
                                    icon_h,
                                    StudioIcon::Reset,
                                    s,
                                    false,
                                    HitTarget::NodeParamReset {
                                        node: nid.to_owned(),
                                        name: name.to_owned(),
                                    },
                                );
                            }
                        }
                    } else if is_overridden && can_edit {
                        let rw = 11 * s;
                        let rx = action_right.saturating_sub(rw);
                        self.draw_icon_button(
                            panel,
                            ox,
                            oy,
                            rx,
                            icon_y,
                            rw,
                            icon_h,
                            StudioIcon::Reset,
                            s,
                            false,
                            HitTarget::ParamReset(name.to_owned()),
                        );
                    }

                    // Interactive left-hand visual badge for semantic params:
                    // color swatch, 2D XY pad glyph, or 3D direction normal orb.
                    let true_color_swatch = if super::tool_tab::is_color_param(name, ui_meta) {
                        vec_color_swatch(val)
                    } else {
                        None
                    };
                    let xy_badge = if true_color_swatch.is_none()
                        && ui_meta.widget.as_deref().is_some_and(|w| {
                            w.eq_ignore_ascii_case("xy")
                                || w.eq_ignore_ascii_case("pad")
                                || w.eq_ignore_ascii_case("vec2")
                        }) {
                        value_to_xy(val)
                    } else {
                        None
                    };
                    let dir_badge = if true_color_swatch.is_none()
                        && xy_badge.is_none()
                        && ui_meta.widget.as_deref().is_some_and(|w| {
                            w.eq_ignore_ascii_case("dir")
                                || w.eq_ignore_ascii_case("normal")
                                || w.eq_ignore_ascii_case("sun")
                        }) {
                        value_to_dir3(val).map(|(d, _)| d)
                    } else {
                        None
                    };

                    let name_x = pane_x + 5 * s;
                    let name_ink = if is_ai_flash {
                        pal.ok
                    } else if is_overridden || is_scrubbing {
                        pal.accent
                    } else if row_hovered || is_editing {
                        pal.ivory
                    } else {
                        pal.text
                    };

                    let (ctrl_x, ctrl_y, ctrl_w, ctrl_h) = if single_line {
                        let avail_w = card_w.saturating_sub(5 * s + gutter_w);
                        let label_w = ((avail_w as f32) * 0.36).round().clamp(
                            (54 * s).min(avail_w / 2) as f32,
                            (124 * s).min((avail_w * 45) / 100) as f32,
                        ) as u32;
                        let label_y = y + row_body_h.saturating_sub(7 * s) / 2;
                        let label_hit = Rect {
                            x: ox + name_x,
                            y: oy + y,
                            w: label_w,
                            h: row_body_h,
                        };
                        let label_hov = self
                            .hover_pos
                            .is_some_and(|(hx, hy)| label_hit.contains(hx, hy));
                        let mut text_x = name_x;
                        let mut badge_pop_open = false;
                        if let Some(swatch_rgb) = true_color_swatch {
                            let sw = 12 * s;
                            let sy = y + row_body_h.saturating_sub(sw) / 2;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + sy,
                                w: sw,
                                h: sw,
                            };
                            let sw_open = self.is_color_popover_open_for(node_opt, name);
                            badge_pop_open = sw_open;
                            let sw_hov = sw_open || label_hov;
                            hud::fill_rect_argb(
                                panel,
                                text_x,
                                sy,
                                sw,
                                sw,
                                0xFF00_0000 | swatch_rgb,
                            );
                            hud::stroke_rect_argb(
                                panel,
                                text_x,
                                sy,
                                sw,
                                sw,
                                s,
                                if sw_open {
                                    pal.accent
                                } else if sw_hov {
                                    pal.ivory
                                } else {
                                    0x68FF_FFFF
                                },
                            );
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenColor {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        } else if let Some((vx, vy)) = xy_badge {
                            let sw = 12 * s;
                            let sy = y + row_body_h.saturating_sub(sw) / 2;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + sy,
                                w: sw,
                                h: sw,
                            };
                            let open = self.is_xy_popover_open_for(node_opt, name);
                            badge_pop_open = open;
                            let hov = open || label_hov;
                            self.draw_xy_mini_badge(
                                panel, text_x, sy, sw, vx, vy, ui_meta, open, hov, s,
                            );
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenXyPad {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        } else if let Some(dir) = dir_badge {
                            let sw = 12 * s;
                            let sy = y + row_body_h.saturating_sub(sw) / 2;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + sy,
                                w: sw,
                                h: sw,
                            };
                            let open = self.is_dir_popover_open_for(node_opt, name);
                            badge_pop_open = open;
                            let hov = open || label_hov;
                            self.draw_dir_mini_badge(panel, text_x, sy, sw, dir, open, hov, s);
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenDirSphere {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        }
                        let lbl_cols =
                            ((name_x + label_w).saturating_sub(text_x) / char_w).max(3) as usize;
                        let effective_name_ink = if badge_pop_open {
                            pal.accent
                        } else if label_hov
                            && can_edit
                            && (true_color_swatch.is_some()
                                || xy_badge.is_some()
                                || dir_badge.is_some())
                        {
                            pal.ivory
                        } else {
                            name_ink
                        };
                        hud::draw_text_argb(
                            panel,
                            display_name,
                            text_x,
                            label_y,
                            s,
                            lbl_cols,
                            effective_name_ink,
                        );
                        let cx = name_x + label_w + 5 * s;
                        let cw = (pane_x + card_w)
                            .saturating_sub(gutter_w + 2 * s + cx)
                            .max(36 * s);
                        let ch = 14 * s;
                        let cy = y + row_body_h.saturating_sub(ch) / 2;
                        (cx, cy, cw, ch)
                    } else {
                        let line1_y = y + 2 * s;
                        let right_lim = (pane_x + card_w).saturating_sub(gutter_w + 2 * s);
                        let label_hit = Rect {
                            x: ox + name_x,
                            y: oy + y,
                            w: right_lim.saturating_sub(name_x),
                            h: 10 * s,
                        };
                        let label_hov = self
                            .hover_pos
                            .is_some_and(|(hx, hy)| label_hit.contains(hx, hy));
                        let mut text_x = name_x;
                        let mut badge_pop_open = false;
                        if let Some(swatch_rgb) = true_color_swatch {
                            let sw = 10 * s;
                            let sh = 8 * s;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + line1_y,
                                w: sw,
                                h: sh,
                            };
                            let sw_open = self.is_color_popover_open_for(node_opt, name);
                            badge_pop_open = sw_open;
                            let sw_hov = sw_open || label_hov;
                            hud::fill_rect_argb(
                                panel,
                                text_x,
                                line1_y,
                                sw,
                                sh,
                                0xFF00_0000 | swatch_rgb,
                            );
                            hud::stroke_rect_argb(
                                panel,
                                text_x,
                                line1_y,
                                sw,
                                sh,
                                s,
                                if sw_open {
                                    pal.accent
                                } else if sw_hov {
                                    pal.ivory
                                } else {
                                    0x68FF_FFFF
                                },
                            );
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenColor {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        } else if let Some((vx, vy)) = xy_badge {
                            let sw = 9 * s;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + line1_y,
                                w: sw,
                                h: sw,
                            };
                            let open = self.is_xy_popover_open_for(node_opt, name);
                            badge_pop_open = open;
                            let hov = open || label_hov;
                            self.draw_xy_mini_badge(
                                panel, text_x, line1_y, sw, vx, vy, ui_meta, open, hov, s,
                            );
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenXyPad {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        } else if let Some(dir) = dir_badge {
                            let sw = 9 * s;
                            let sw_rect = Rect {
                                x: ox + text_x,
                                y: oy + line1_y,
                                w: sw,
                                h: sw,
                            };
                            let open = self.is_dir_popover_open_for(node_opt, name);
                            badge_pop_open = open;
                            let hov = open || label_hov;
                            self.draw_dir_mini_badge(panel, text_x, line1_y, sw, dir, open, hov, s);
                            if can_edit {
                                self.layout.hits.push((
                                    label_hit,
                                    HitTarget::ParamOpenDirSphere {
                                        node: node_opt.map(str::to_owned),
                                        name: name.to_owned(),
                                        anchor: sw_rect,
                                    },
                                ));
                            }
                            text_x += sw + 4 * s;
                        }
                        let lbl_cols = (right_lim.saturating_sub(text_x) / char_w).max(3) as usize;
                        hud::draw_text_argb(
                            panel,
                            display_name,
                            text_x,
                            line1_y,
                            s,
                            lbl_cols,
                            if badge_pop_open { pal.accent } else { name_ink },
                        );
                        (name_x, y + 11 * s, card_w.saturating_sub(7 * s), 12 * s)
                    };

                    if let Some(edit) = &self.param_edit
                        && edit.node.as_deref() == node_opt
                        && edit.name == name
                        && edit.record_field.is_none()
                    {
                        let edit_rect = Rect {
                            x: ox + ctrl_x,
                            y: oy + ctrl_y,
                            w: ctrl_w,
                            h: ctrl_h,
                        };
                        blend_rect_argb(
                            panel,
                            ctrl_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            crate::theme::scale_alpha_f32(
                                pal.input_bg,
                                self.mist_alpha(0.50, 0.88),
                            ),
                        );
                        draw_tapered_h(
                            panel,
                            ctrl_x,
                            ctrl_y + ctrl_h.saturating_sub(s),
                            ctrl_w,
                            s,
                            pal.accent,
                        );
                        let label_prefix = edit
                            .component
                            .map(|c| format!("{}: ", component_label(c)))
                            .unwrap_or_default();
                        let shown = format!("{label_prefix}{}", edit.input);
                        let cols = (ctrl_w.saturating_sub(8 * s) / char_w).max(4) as usize;
                        let ty = ctrl_y + ctrl_h.saturating_sub(7 * s) / 2;
                        hud::draw_text_argb(panel, &shown, ctrl_x + 4 * s, ty, s, cols, pal.ivory);
                        let caret_col = (label_prefix.len() + edit.cursor).min(cols);
                        let caret_x = ctrl_x + 4 * s + caret_col as u32 * char_w;
                        if caret_x + 2 * s < ctrl_x + ctrl_w {
                            hud::fill_rect_argb(
                                panel,
                                caret_x,
                                ctrl_y + 2 * s,
                                2 * s,
                                ctrl_h.saturating_sub(4 * s).max(7 * s),
                                pal.accent,
                            );
                        }
                        self.layout.hits.push((edit_rect, HitTarget::ParamEditBox));
                    } else {
                        match val {
                            Value::Bool(b) => {
                                let pill_w = 54 * s;
                                let rect = Rect {
                                    x: ox + ctrl_x,
                                    y: oy + ctrl_y,
                                    w: pill_w.min(ctrl_w),
                                    h: ctrl_h,
                                };
                                let hovered =
                                    self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                                let sw_w = 20 * s;
                                let sw_h = 10 * s;
                                let sw_y = ctrl_y + ctrl_h.saturating_sub(sw_h) / 2;
                                let track_col = if *b {
                                    crate::theme::scale_alpha(
                                        pal.ok,
                                        if hovered { 2 } else { 1 },
                                        3,
                                    )
                                } else {
                                    crate::theme::scale_alpha_f32(
                                        pal.track_bg,
                                        self.mist_alpha(
                                            if hovered { 0.34 } else { 0.20 },
                                            if hovered { 0.66 } else { 0.50 },
                                        ),
                                    )
                                };
                                blend_rect_argb(panel, ctrl_x, sw_y, sw_w, sw_h, track_col);
                                draw_tapered_h(
                                    panel,
                                    ctrl_x,
                                    sw_y + sw_h.saturating_sub(s),
                                    sw_w,
                                    s,
                                    if *b {
                                        crate::theme::scale_alpha(pal.ok, 3, 4)
                                    } else if hovered {
                                        crate::theme::scale_alpha(pal.accent, 1, 2)
                                    } else {
                                        0x26FF_FFFF
                                    },
                                );
                                let knob = 6 * s;
                                let kx = if *b {
                                    ctrl_x + sw_w.saturating_sub(knob + 2 * s)
                                } else {
                                    ctrl_x + 2 * s
                                };
                                let knob_col = if *b {
                                    pal.ok
                                } else if hovered {
                                    pal.ivory
                                } else {
                                    pal.muted
                                };
                                blend_rect_argb(panel, kx, sw_y + 2 * s, knob, knob, knob_col);

                                let ink = if *b {
                                    pal.ok
                                } else if hovered {
                                    pal.ivory
                                } else {
                                    pal.muted
                                };
                                let lbl = if *b { "true" } else { "false" };
                                let ty = ctrl_y + ctrl_h.saturating_sub(7 * s) / 2;
                                hud::draw_text_argb(
                                    panel,
                                    lbl,
                                    ctrl_x + sw_w + 5 * s,
                                    ty,
                                    s,
                                    5,
                                    ink,
                                );
                                if can_edit {
                                    let target = match node_opt {
                                        Some(nid) => HitTarget::NodeParamToggleBool {
                                            node: nid.to_owned(),
                                            name: name.to_owned(),
                                        },
                                        None => HitTarget::ParamToggleBool(name.to_owned()),
                                    };
                                    self.layout.hits.push((rect, target));
                                }
                            }
                            Value::Float(f) => {
                                let (txt, ratio, dial_rad) = format_float_semantic(
                                    f64::from(*f),
                                    false,
                                    default_val,
                                    ui_meta_opt,
                                );
                                self.render_float_capsule(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    None,
                                    txt,
                                    ratio,
                                    dial_rad,
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Double(d) => {
                                let (txt, ratio, dial_rad) =
                                    format_float_semantic(*d, true, default_val, ui_meta_opt);
                                self.render_float_capsule(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    None,
                                    txt,
                                    ratio,
                                    dial_rad,
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Int(i) => {
                                self.render_discrete_int_control(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    display_name,
                                    i64::from(*i),
                                    ui_meta,
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Long(l) => {
                                self.render_discrete_int_control(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    display_name,
                                    *l,
                                    ui_meta,
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Vec2(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Vec3(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Vec4(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::DVec2(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_f64(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::DVec3(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_f64(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::DVec4(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| format_f64(*x)).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::IVec2(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::IVec3(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::IVec4(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::LVec2(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::LVec3(v) => {
                                self.render_vec_chips(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                                    is_ai_flash,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Mat2(_)
                            | Value::Mat3(_)
                            | Value::Mat4(_)
                            | Value::DMat2(_)
                            | Value::DMat3(_)
                            | Value::DMat4(_) => {
                                let summary =
                                    matrix_summary(val).unwrap_or_else(|| format!("{val}"));
                                self.render_matrix_capsule(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    node_opt,
                                    name,
                                    &summary,
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    can_edit,
                                    s,
                                );
                            }
                            Value::Record(fields) => {
                                let rec_key = match node_opt {
                                    Some(nid) => format!("rec:node:{nid}:{name}"),
                                    None => format!("rec:scene:{name}"),
                                };
                                self.render_record_capsule(
                                    panel,
                                    ox,
                                    oy,
                                    ctrl_x,
                                    ctrl_y,
                                    ctrl_w,
                                    ctrl_h,
                                    &rec_key,
                                    ui_meta.struct_name.as_deref(),
                                    fields.len(),
                                    is_ai_flash,
                                    is_overridden,
                                    row_hovered,
                                    s,
                                );
                            }
                        }
                    }
                    y += row_h;
                }
                DisplayItem::RecordField {
                    node_opt,
                    parent_name,
                    field_idx,
                    field_name,
                    value,
                    default,
                    can_edit,
                } => {
                    self.render_record_field_row(
                        panel,
                        ox,
                        oy,
                        pane_x,
                        y,
                        card_w,
                        row_h,
                        gutter_w,
                        single_line,
                        node_opt.as_deref(),
                        parent_name.as_str(),
                        *field_idx,
                        field_name.as_deref(),
                        value,
                        default,
                        *can_edit,
                        s,
                    );
                    y += row_h;
                }
            }
        }

        // Compact node law / wiring summary lines below the bound param sliders.
        if !info_lines.is_empty() {
            let mut iy = pane_bottom.saturating_sub(info_h);
            for (line, col) in info_lines.iter().take(3) {
                if iy + 9 * s > pane_bottom {
                    break;
                }
                hud::draw_text_argb(panel, line, pane_x, iy + s, s, max_cols, *col);
                iy += 10 * s;
            }
        }
    }

    fn ensure_scene_param_ui_meta(
        &mut self,
        session: &Session,
    ) -> Arc<std::collections::HashMap<String, entelechy_session::ParamUiMeta>> {
        let graph_ptr = session
            .graph()
            .map_or(0, |g| std::ptr::from_ref(g) as usize);
        let runtime_rev = session.runtime().revision();
        if let Some((gp, rev, ref cached)) = self.scene_param_ui_cache
            && gp == graph_ptr
            && rev == runtime_rev
        {
            return Arc::clone(cached);
        }
        let mut map = std::collections::HashMap::new();
        if let Some(graph) = session.graph() {
            let mut kernel_cache: std::collections::HashMap<
                &entelechy_kernel::KernelId,
                entelechy_session::KernelUiMeta,
            > = std::collections::HashMap::new();
            for node in &graph.nodes {
                let has_graph_param = node
                    .params
                    .values()
                    .any(|v| matches!(v, entelechy_graph::ParamValue::Graph(_)));
                if !has_graph_param {
                    continue;
                }
                let kui = kernel_cache
                    .entry(&node.kernel)
                    .or_insert_with(|| session.kernel_ui_meta(&node.kernel));
                if kui.params.is_empty() {
                    continue;
                }
                for (kname, pval) in &node.params {
                    if let entelechy_graph::ParamValue::Graph(gname) = pval
                        && let Some(pmeta) = kui.params.get(kname)
                    {
                        map.entry(gname.clone())
                            .and_modify(|existing: &mut entelechy_session::ParamUiMeta| {
                                if existing.widget.is_none() {
                                    existing.widget = pmeta.widget.clone();
                                }
                                if existing.icon.is_none() {
                                    existing.icon = pmeta.icon.clone();
                                }
                                if existing.group.is_none() {
                                    existing.group = pmeta.group.clone();
                                }
                                if existing.min.is_none() {
                                    existing.min = pmeta.min;
                                }
                                if existing.max.is_none() {
                                    existing.max = pmeta.max;
                                }
                                if existing.step.is_none() {
                                    existing.step = pmeta.step;
                                }
                                if existing.enum_variants.is_empty() {
                                    existing.enum_variants = pmeta.enum_variants.clone();
                                }
                                if existing.struct_name.is_none() {
                                    existing.struct_name = pmeta.struct_name.clone();
                                }
                                if existing.struct_fields.is_empty() {
                                    existing.struct_fields = pmeta.struct_fields.clone();
                                }
                            })
                            .or_insert_with(|| pmeta.clone());
                    }
                }
            }
        }
        let arc = Arc::new(map);
        self.scene_param_ui_cache = Some((graph_ptr, runtime_rev, Arc::clone(&arc)));
        arc
    }

    /// Resolves cached declarative [`entelechy_session::ParamUiMeta`] for either
    /// a scene parameter (`node == None`) or a node-local parameter (`Some(nid)`).
    pub(super) fn lookup_param_ui_meta(
        &mut self,
        session: &Session,
        node: Option<&str>,
        name: &str,
    ) -> Option<entelechy_session::ParamUiMeta> {
        if let Some(nid) = node {
            let graph = session.graph()?;
            let gnode = graph.nodes.iter().find(|n| &*n.id.0 == nid)?;
            return session
                .kernel_ui_meta(&gnode.kernel)
                .params
                .get(name)
                .cloned();
        }
        self.ensure_scene_param_ui_meta(session).get(name).cloned()
    }

    /// Renders a single-line luminous glass capsule for continuous `Float` / `Double`
    /// parameters: subtle translucent trough, whisper-soft proportion glow, crisp
    /// `2*s` bottom progress filament + jewel tip, and right-aligned tabular readout
    /// cleanly separated above the filament.
    #[allow(clippy::too_many_arguments)]
    fn render_float_capsule(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        node: Option<&str>,
        name: &str,
        record_field: Option<usize>,
        value_text: String,
        ratio: f32,
        dial_rad: Option<f32>,
        ai_flash: bool,
        overridden: bool,
        row_hovered: bool,
        can_edit: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let active = self.scrub.as_ref().is_some_and(|d| {
            d.node.as_deref() == node
                && d.name == name
                && d.record_field == record_field
                && d.component.is_none()
        });
        let hovered = active || self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let hot = hovered && can_edit;

        // 1. Subtle glass trough scaled with `glass_opacity` (never an opaque brick).
        let trough_col = if active {
            crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.34, 0.68))
        } else if hot {
            crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.24, 0.52))
        } else {
            crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.14, 0.40))
        };
        blend_rect_argb(panel, x, y, w, h, trough_col);

        // 2. Soft proportion wash + crisp `2*s` luminous bottom filament + tip jewel.
        let fill_w = ((w as f32) * ratio.clamp(0.0, 1.0)).round() as u32;
        let filament_col = if ai_flash {
            pal.track_fill_ai
        } else if active || hot {
            pal.accent
        } else if overridden || row_hovered {
            pal.track_fill
        } else {
            crate::theme::scale_alpha(pal.track_fill, 4, 5)
        };
        let fil_h = 2 * s;
        let wash_h = h.saturating_sub(fil_h);
        if fill_w > 0 && wash_h > 0 {
            let wash_a = if active {
                0.24
            } else if hot || ai_flash {
                0.16
            } else if overridden {
                0.13
            } else {
                0.09
            };
            blend_rect_argb(
                panel,
                x,
                y,
                fill_w,
                wash_h,
                crate::theme::scale_alpha_f32(filament_col, wash_a),
            );
        }
        draw_tapered_h(
            panel,
            x,
            y + h.saturating_sub(s),
            w,
            s,
            if active || hot {
                0x3EFF_FFFF
            } else {
                0x1EFF_FFFF
            },
        );
        if fill_w > 0 {
            blend_rect_argb(
                panel,
                x,
                y + h.saturating_sub(fil_h),
                fill_w,
                fil_h,
                filament_col,
            );
        }
        let pip_w = 2 * s;
        let pip_h = if active {
            6 * s
        } else if hot {
            5 * s
        } else {
            4 * s
        };
        let pip_x = x + fill_w
            .saturating_sub(pip_w / 2)
            .min(w.saturating_sub(pip_w));
        let pip_y = y + h.saturating_sub(pip_h);
        let pip_col = if ai_flash {
            pal.track_fill_ai
        } else if active || hot {
            pal.ivory
        } else if overridden {
            pal.accent
        } else {
            crate::theme::scale_alpha(pal.ivory, 3, 4)
        };
        blend_rect_argb(panel, pip_x, pip_y, pip_w, pip_h, pip_col);

        // Optional crisp miniature compass dial on the left for `angle` / `deg` / `rad`.
        let dial_space = if let Some(ang) = dial_rad
            && w >= 42 * s
        {
            let d_rad = 3 * s;
            let cx = x + 6 * s;
            let cy = y + wash_h / 2;
            let ring_col = if active || hot {
                crate::theme::scale_alpha(pal.accent, 3, 4)
            } else {
                crate::theme::scale_alpha(pal.muted, 2, 3)
            };
            // Minimalist 8-point octagonal ring + glowing directional pointer tip.
            for &(dx, dy) in &[
                (0i32, -1i32),
                (1, -1),
                (1, 0),
                (1, 1),
                (0, 1),
                (-1, 1),
                (-1, 0),
                (-1, -1),
            ] {
                let px = (cx as i32 + dx * d_rad as i32).max(0) as u32;
                let py = (cy as i32 + dy * d_rad as i32).max(0) as u32;
                blend_rect_argb(panel, px, py, s, s, ring_col);
            }
            let nx = (cx as f32 + ang.cos() * (d_rad as f32)).round().max(0.0) as u32;
            let ny = (cy as f32 - ang.sin() * (d_rad as f32)).round().max(0.0) as u32;
            blend_rect_argb(panel, cx, cy, s, s, pal.muted);
            blend_rect_argb(
                panel,
                nx.saturating_sub(s / 2),
                ny.saturating_sub(s / 2),
                (2 * s).min(w),
                (2 * s).min(h),
                if active || overridden {
                    pal.accent
                } else {
                    pal.ivory
                },
            );
            13 * s
        } else {
            0
        };

        // 3. Crisp right-aligned tabular numeric readout cleanly above the bottom filament.
        let max_cols = (w.saturating_sub(8 * s + dial_space) / char_w).max(2) as usize;
        let shown_len = value_text.chars().count().min(max_cols) as u32;
        let vx = x + w
            .saturating_sub(shown_len * char_w + 5 * s)
            .max(3 * s + dial_space);
        let vy = y + wash_h.saturating_sub(7 * s) / 2;
        let val_ink = if ai_flash {
            pal.ok
        } else if !can_edit {
            pal.muted
        } else if active || overridden {
            pal.accent
        } else {
            pal.ivory
        };
        hud::draw_text_argb(panel, &value_text, vx, vy, s, max_cols, val_ink);

        if can_edit {
            let target = match (record_field, node) {
                (Some(field), _) => HitTarget::RecordFieldScrub {
                    node: node.map(str::to_owned),
                    name: name.to_owned(),
                    field,
                    component: None,
                },
                (None, Some(nid)) => HitTarget::NodeParamScrub {
                    node: nid.to_owned(),
                    name: name.to_owned(),
                    component: None,
                },
                (None, None) => HitTarget::ParamScrub {
                    name: name.to_owned(),
                    component: None,
                },
            };
            self.layout.hits.push((rect, target));
        }
    }

    /// Routes discrete `Int` / `Long` parameters to the most natural widget:
    /// - `@param(widget = "button" | "action")` -> single-line trigger button
    /// - `enum` / `@param(options = ...)` with 2..=4 fitting labels (or `widget = "pills"`) -> inline segmented glass pills
    /// - `enum` / `@param(options = ...)` with 5+ options, narrow width, or `widget = "dropdown"` -> floating glass dropdown capsule
    /// - Plain integers -> precision `[ − | value | + ]` stepper + scrub capsule.
    #[allow(clippy::too_many_arguments)]
    fn render_discrete_int_control(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        node: Option<&str>,
        name: &str,
        display_name: &str,
        value: i64,
        ui_meta: &entelechy_session::ParamUiMeta,
        ai_flash: bool,
        overridden: bool,
        row_hovered: bool,
        can_edit: bool,
        s: u32,
    ) {
        let widget = ui_meta.widget.as_deref().unwrap_or("");
        if widget.eq_ignore_ascii_case("button") || widget.eq_ignore_ascii_case("action") {
            self.render_param_action_button(
                panel,
                ox,
                oy,
                x,
                y,
                w,
                h,
                node,
                name,
                display_name,
                ui_meta,
                can_edit,
                s,
            );
            return;
        }
        if !ui_meta.enum_variants.is_empty() {
            if widget.eq_ignore_ascii_case("flags")
                || widget.eq_ignore_ascii_case("bits")
                || widget.eq_ignore_ascii_case("mask")
            {
                self.render_flag_chips(
                    panel,
                    ox,
                    oy,
                    x,
                    y,
                    w,
                    h,
                    node,
                    name,
                    value,
                    &ui_meta.enum_variants,
                    ai_flash,
                    can_edit,
                    s,
                );
                return;
            }
            let force_dropdown = widget.eq_ignore_ascii_case("dropdown")
                || widget.eq_ignore_ascii_case("select")
                || widget.eq_ignore_ascii_case("combo");
            let force_pills = widget.eq_ignore_ascii_case("pills")
                || widget.eq_ignore_ascii_case("segmented")
                || widget.eq_ignore_ascii_case("tabs");
            let (cell_w, _) = hud::glyph_cell();
            let char_w = cell_w * s;
            let n = ui_meta.enum_variants.len() as u32;
            let gap = 2 * s;
            let pill_w = w.saturating_sub(gap * n.saturating_sub(1)) / n.max(1);
            let all_fit = (2..=4).contains(&n)
                && pill_w >= 26 * s
                && ui_meta
                    .enum_variants
                    .iter()
                    .all(|(lbl, _)| (lbl.chars().count() as u32) * char_w + 6 * s <= pill_w);
            if (force_pills && pill_w >= 20 * s) || (!force_dropdown && all_fit) {
                self.render_enum_pills(
                    panel,
                    ox,
                    oy,
                    x,
                    y,
                    w,
                    h,
                    node,
                    name,
                    value,
                    &ui_meta.enum_variants,
                    ai_flash,
                    can_edit,
                    s,
                );
            } else {
                self.render_enum_dropdown(
                    panel,
                    ox,
                    oy,
                    x,
                    y,
                    w,
                    h,
                    node,
                    name,
                    value,
                    &ui_meta.enum_variants,
                    ai_flash,
                    overridden,
                    row_hovered,
                    can_edit,
                    s,
                );
            }
            return;
        }
        self.render_int_stepper(
            panel,
            ox,
            oy,
            x,
            y,
            w,
            h,
            node,
            name,
            value,
            ui_meta,
            ai_flash,
            overridden,
            row_hovered,
            can_edit,
            s,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn render_param_action_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        node: Option<&str>,
        name: &str,
        display_name: &str,
        ui_meta: &entelechy_session::ParamUiMeta,
        can_edit: bool,
        s: u32,
    ) {
        let icon = StudioIcon::for_action_icon(ui_meta.icon.as_deref().unwrap_or(name))
            .unwrap_or(StudioIcon::Bolt);
        let target = match node {
            Some(nid) => HitTarget::NodeParamStepInt {
                node: nid.to_owned(),
                name: name.to_owned(),
                delta: 1,
                min: None,
                max: None,
            },
            None => HitTarget::ParamStepInt {
                name: name.to_owned(),
                delta: 1,
                min: None,
                max: None,
            },
        };
        if can_edit {
            self.draw_icon_label_button(
                panel,
                ox,
                oy,
                x,
                y,
                w,
                h,
                icon,
                Some(display_name),
                s,
                false,
                target,
            );
        } else {
            let pal = self.theme.palette();
            let (cell_w, _) = hud::glyph_cell();
            let cols = (w.saturating_sub(6 * s) / (cell_w * s)).max(2) as usize;
            let ty = y + h.saturating_sub(7 * s) / 2;
            hud::draw_text_argb(panel, display_name, x + 4 * s, ty, s, cols, pal.muted);
        }
    }

    /// Renders inline borderless segmented glass pills for compact 2–4 option enums.
    #[allow(clippy::too_many_arguments)]
    fn render_enum_pills(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        node: Option<&str>,
        name: &str,
        value: i64,
        options: &[(String, i32)],
        ai_flash: bool,
        can_edit: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let n = options.len().max(1) as u32;
        let gap = 2 * s;
        let pill_w = w.saturating_sub(gap * (n - 1)) / n;

        for (idx, (label, opt_val)) in options.iter().enumerate() {
            let px = x + idx as u32 * (pill_w + gap);
            let pw = if idx + 1 == options.len() {
                (x + w).saturating_sub(px)
            } else {
                pill_w
            };
            let rect = Rect {
                x: ox + px,
                y: oy + y,
                w: pw,
                h,
            };
            let active = value == i64::from(*opt_val);
            let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
            let bg = if active {
                crate::theme::scale_alpha_f32(
                    pal.row_sel_bg,
                    self.mist_alpha(
                        if hovered { 0.44 } else { 0.34 },
                        if hovered { 0.80 } else { 0.66 },
                    ),
                )
            } else if hovered && can_edit {
                crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.24, 0.54))
            } else {
                crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.12, 0.34))
            };
            blend_rect_argb(panel, px, y, pw, h, bg);
            if active {
                draw_tapered_h(
                    panel,
                    px,
                    y + h.saturating_sub(2 * s),
                    pw,
                    2 * s,
                    if ai_flash { pal.ok } else { pal.accent },
                );
            } else if hovered && can_edit {
                draw_tapered_h(
                    panel,
                    px,
                    y + h.saturating_sub(s),
                    pw,
                    s,
                    crate::theme::scale_alpha(pal.accent, 2, 4),
                );
            }
            let max_cols = (pw.saturating_sub(4 * s) / char_w).max(1) as usize;
            let shown_len = label.chars().count().min(max_cols) as u32;
            let tx = px + pw.saturating_sub(shown_len * char_w) / 2;
            let ty = y + h.saturating_sub(7 * s) / 2;
            let ink = if active {
                if ai_flash { pal.ok } else { pal.accent }
            } else if hovered && can_edit {
                pal.ivory
            } else {
                pal.text
            };
            hud::draw_text_argb(panel, label, tx, ty, s, max_cols, ink);
            if can_edit {
                let target = match node {
                    Some(nid) => HitTarget::NodeParamSetInt {
                        node: nid.to_owned(),
                        name: name.to_owned(),
                        value: *opt_val,
                        label: label.clone(),
                    },
                    None => HitTarget::ParamSetInt {
                        name: name.to_owned(),
                        value: *opt_val,
                        label: label.clone(),
                    },
                };
                self.layout.hits.push((rect, target));
            }
        }
    }

    /// Renders a single-line glass dropdown trigger capsule (`[ active_label  ▾ ]`)
    /// opening the floating glass Dropdown Popover on click (and cycling on wheel).
    #[allow(clippy::too_many_arguments)]
    fn render_enum_dropdown(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        node: Option<&str>,
        name: &str,
        value: i64,
        options: &[(String, i32)],
        ai_flash: bool,
        overridden: bool,
        row_hovered: bool,
        can_edit: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let is_open = self.is_dropdown_open_for(node, name);
        let hovered = is_open || self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let hot = hovered && can_edit;

        let bg = if is_open {
            crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.38, 0.72))
        } else if hot {
            crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.24, 0.54))
        } else {
            crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.14, 0.40))
        };
        blend_rect_argb(panel, x, y, w, h, bg);

        let bottom_col = if ai_flash {
            pal.ok
        } else if is_open || hot {
            pal.accent
        } else if overridden {
            crate::theme::scale_alpha(pal.accent, 3, 5)
        } else if row_hovered {
            0x32FF_FFFF
        } else {
            0x1EFF_FFFF
        };
        draw_tapered_h(panel, x, y + h.saturating_sub(s), w, s, bottom_col);

        let active_label = options
            .iter()
            .find(|(_, v)| i64::from(*v) == value)
            .map(|(lbl, _)| lbl.as_str());
        let display_txt = match active_label {
            Some(lbl) => lbl.to_owned(),
            None => format!("{value}"),
        };
        let chev_space = 13 * s;
        let max_cols = (w.saturating_sub(chev_space + 6 * s) / char_w).max(2) as usize;
        let ty = y + h.saturating_sub(7 * s) / 2;
        let ink = if ai_flash {
            pal.ok
        } else if is_open || overridden {
            pal.accent
        } else {
            pal.ivory
        };
        hud::draw_text_argb(panel, &display_txt, x + 5 * s, ty, s, max_cols, ink);

        // Minimalist right-side geometric triangle (`▾` closed, `▴` open).
        let tri_cx = x + w.saturating_sub(7 * s);
        let tri_cy = y + h / 2;
        let tri_col = if is_open || hot {
            pal.accent
        } else if overridden {
            crate::theme::scale_alpha(pal.accent, 3, 4)
        } else {
            pal.muted
        };
        draw_micro_triangle(
            panel,
            tri_cx,
            tri_cy,
            2 * s,
            if is_open {
                CollapsedEdgeSide::Bottom
            } else {
                CollapsedEdgeSide::Top
            },
            tri_col,
        );

        if can_edit {
            self.layout.hits.push((
                rect,
                HitTarget::ParamOpenDropdown {
                    node: node.map(str::to_owned),
                    name: name.to_owned(),
                    options: options.to_vec(),
                    anchor: rect,
                },
            ));
        }
    }

    /// Renders a precision `[ − |  value  | + ]` tactile stepper + scrub capsule
    /// for discrete `Int` / `Long` parameters (honoring `@range(min, max, step)`).
    #[allow(clippy::too_many_arguments)]
    fn render_int_stepper(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        node: Option<&str>,
        name: &str,
        value: i64,
        ui_meta: &entelechy_session::ParamUiMeta,
        ai_flash: bool,
        overridden: bool,
        row_hovered: bool,
        can_edit: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let min_i = ui_meta.min.map(|v| v.round() as i32);
        let max_i = ui_meta.max.map(|v| v.round() as i32);
        let min_l = ui_meta.min.map(|v| v.round() as i64);
        let max_l = ui_meta.max.map(|v| v.round() as i64);
        let step_i = ui_meta.step.map(|v| (v.round() as i32).max(1)).unwrap_or(1);

        let show_caps = can_edit && w >= 54 * s;
        let step_w = if show_caps { (15 * s).min(w / 4) } else { 0 };
        let seam = if show_caps { s } else { 0 };
        let mid_x = x + step_w + seam;
        let mid_w = w.saturating_sub((step_w + seam) * 2).max(20 * s);

        let mid_rect = Rect {
            x: ox + mid_x,
            y: oy + y,
            w: mid_w,
            h,
        };
        let dec_rect = Rect {
            x: ox + x,
            y: oy + y,
            w: step_w,
            h,
        };
        let inc_x = mid_x + mid_w + seam;
        let inc_rect = Rect {
            x: ox + inc_x,
            y: oy + y,
            w: step_w,
            h,
        };

        let active = self
            .scrub
            .as_ref()
            .is_some_and(|d| d.node.as_deref() == node && d.name == name && d.component.is_none());
        let mid_hov = active
            || self
                .hover_pos
                .is_some_and(|(hx, hy)| mid_rect.contains(hx, hy));
        let dec_hov = show_caps
            && self
                .hover_pos
                .is_some_and(|(hx, hy)| dec_rect.contains(hx, hy));
        let inc_hov = show_caps
            && self
                .hover_pos
                .is_some_and(|(hx, hy)| inc_rect.contains(hx, hy));

        let mid_bg = if active {
            crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.36, 0.70))
        } else if mid_hov && can_edit {
            crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.24, 0.52))
        } else {
            crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.14, 0.40))
        };
        blend_rect_argb(panel, mid_x, y, mid_w, h, mid_bg);

        let bottom_col = if ai_flash {
            pal.ok
        } else if active || (mid_hov && can_edit) {
            pal.accent
        } else if overridden {
            crate::theme::scale_alpha(pal.accent, 3, 5)
        } else if row_hovered {
            0x30FF_FFFF
        } else {
            0x1EFF_FFFF
        };
        draw_tapered_h(panel, mid_x, y + h.saturating_sub(s), mid_w, s, bottom_col);

        let display_txt = format!("{value}");
        let max_cols = (mid_w.saturating_sub(4 * s) / char_w).max(1) as usize;
        let shown_len = display_txt.chars().count().min(max_cols) as u32;
        let tx = mid_x + mid_w.saturating_sub(shown_len * char_w) / 2;
        let ty = y + h.saturating_sub(7 * s) / 2;
        let val_ink = if ai_flash {
            pal.ok
        } else if active || overridden {
            pal.accent
        } else {
            pal.ivory
        };
        hud::draw_text_argb(panel, &display_txt, tx, ty, s, max_cols, val_ink);

        if can_edit {
            let scrub_target = match node {
                Some(nid) => HitTarget::NodeParamScrub {
                    node: nid.to_owned(),
                    name: name.to_owned(),
                    component: None,
                },
                None => HitTarget::ParamScrub {
                    name: name.to_owned(),
                    component: None,
                },
            };
            self.layout.hits.push((mid_rect, scrub_target));
        }

        if show_caps {
            let cap_rest = crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.10, 0.34));
            let cap_hot =
                crate::theme::scale_alpha_f32(pal.btn_hover_bg, self.mist_alpha(0.34, 0.70));

            let at_min = min_l.is_some_and(|lo| value <= lo);
            blend_rect_argb(
                panel,
                x,
                y,
                step_w,
                h,
                if dec_hov && !at_min {
                    cap_hot
                } else {
                    cap_rest
                },
            );
            if dec_hov && !at_min {
                draw_tapered_h(panel, x, y + h.saturating_sub(s), step_w, s, pal.accent);
            }
            let minus_ink = if at_min {
                crate::theme::scale_alpha(pal.muted, 1, 2)
            } else if dec_hov {
                pal.ivory
            } else if row_hovered {
                pal.text
            } else {
                pal.muted
            };
            let mx = x + step_w.saturating_sub(5 * s) / 2;
            let my = y + h.saturating_sub(s) / 2;
            blend_rect_argb(panel, mx, my, 5 * s, s, minus_ink);

            let at_max = max_l.is_some_and(|hi| value >= hi);
            blend_rect_argb(
                panel,
                inc_x,
                y,
                step_w,
                h,
                if inc_hov && !at_max {
                    cap_hot
                } else {
                    cap_rest
                },
            );
            if inc_hov && !at_max {
                draw_tapered_h(panel, inc_x, y + h.saturating_sub(s), step_w, s, pal.accent);
            }
            let plus_ink = if at_max {
                crate::theme::scale_alpha(pal.muted, 1, 2)
            } else if inc_hov {
                pal.ivory
            } else if row_hovered {
                pal.text
            } else {
                pal.muted
            };
            let px = inc_x + step_w.saturating_sub(5 * s) / 2;
            let py_h = y + h.saturating_sub(s) / 2;
            let py_v = y + h.saturating_sub(5 * s) / 2;
            blend_rect_argb(panel, px, py_h, 5 * s, s, plus_ink);
            blend_rect_argb(panel, px + 2 * s, py_v, s, 5 * s, plus_ink);

            let (dec_hit, inc_hit) = match node {
                Some(nid) => (
                    HitTarget::NodeParamStepInt {
                        node: nid.to_owned(),
                        name: name.to_owned(),
                        delta: -step_i,
                        min: min_i,
                        max: max_i,
                    },
                    HitTarget::NodeParamStepInt {
                        node: nid.to_owned(),
                        name: name.to_owned(),
                        delta: step_i,
                        min: min_i,
                        max: max_i,
                    },
                ),
                None => (
                    HitTarget::ParamStepInt {
                        name: name.to_owned(),
                        delta: -step_i,
                        min: min_i,
                        max: max_i,
                    },
                    HitTarget::ParamStepInt {
                        name: name.to_owned(),
                        delta: step_i,
                        min: min_i,
                        max: max_i,
                    },
                ),
            };
            self.layout.hits.push((dec_rect, dec_hit));
            self.layout.hits.push((inc_rect, inc_hit));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_vec_chips(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        node: Option<&str>,
        name: &str,
        values: &[String],
        ai_flash: bool,
        can_edit: bool,
        s: u32,
    ) {
        const AXIS_COLS: [u32; 4] = [0xFFE0_7A88, 0xFF6C_D8A4, 0xFF70_B4F4, 0xFFC6_8CF4];
        let pal = self.theme.palette();
        let count = values.len().max(1) as u32;
        let gap = 2 * s;
        let chip_w = w.saturating_sub(gap * (count - 1)) / count;
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        for (idx, val_str) in values.iter().enumerate() {
            let cx = x + idx as u32 * (chip_w + gap);
            let rect = Rect {
                x: ox + cx,
                y: oy + y,
                w: chip_w,
                h,
            };
            let active = self.scrub.as_ref().is_some_and(|d| {
                d.node.as_deref() == node && d.name == name && d.component == Some(idx)
            });
            let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
            let axis_col = AXIS_COLS[idx.min(3)];

            let chip_bg = if active {
                crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.36, 0.70))
            } else if hovered && can_edit {
                crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.24, 0.52))
            } else {
                crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.14, 0.40))
            };
            blend_rect_argb(panel, cx, y, chip_w, h, chip_bg);

            // Crisp 2*s left axis color accent bar (Blender/Houdini RGB/XYZ tactile feel).
            let bar_col = if active || (hovered && can_edit) {
                axis_col
            } else {
                crate::theme::scale_alpha(axis_col, 3, 4)
            };
            blend_rect_argb(panel, cx, y + s, 2 * s, h.saturating_sub(2 * s), bar_col);
            if active || ai_flash || (hovered && can_edit) {
                let glow = if active {
                    pal.accent
                } else if ai_flash {
                    pal.ok
                } else {
                    axis_col
                };
                draw_tapered_h(panel, cx, y + h.saturating_sub(s), chip_w, s, glow);
            }

            let ax_txt = component_label(idx).to_string();
            let ty = y + h.saturating_sub(7 * s) / 2;
            let val_ink = if active { pal.accent } else { pal.ivory };
            if chip_w >= 4 * char_w + 6 * s {
                hud::draw_text_argb(panel, &ax_txt, cx + 4 * s, ty, s, 1, axis_col);
                let val_left = cx + 4 * s + char_w + 2 * s;
                let max_vcols =
                    ((cx + chip_w).saturating_sub(val_left + 3 * s) / char_w).max(1) as usize;
                let shown_len = val_str.chars().count().min(max_vcols) as u32;
                let vx = (cx + chip_w)
                    .saturating_sub(shown_len * char_w + 3 * s)
                    .max(val_left);
                hud::draw_text_argb(panel, val_str, vx, ty, s, max_vcols, val_ink);
            } else {
                let cols = (chip_w.saturating_sub(5 * s) / char_w).max(2) as usize;
                hud::draw_text_argb(panel, val_str, cx + 4 * s, ty, s, cols, val_ink);
            }
            if can_edit {
                let target = match node {
                    Some(nid) => HitTarget::NodeParamScrub {
                        node: nid.to_owned(),
                        name: name.to_owned(),
                        component: Some(idx),
                    },
                    None => HitTarget::ParamScrub {
                        name: name.to_owned(),
                        component: Some(idx),
                    },
                };
                self.layout.hits.push((rect, target));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_flag_chips(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        node: Option<&str>,
        name: &str,
        value: i64,
        options: &[(String, i32)],
        ai_flash: bool,
        can_edit: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let n = options.len().max(1) as u32;
        let gap = 2 * s;
        let chip_w = w.saturating_sub(gap * (n - 1)) / n;
        for (idx, (label, opt_val)) in options.iter().enumerate() {
            let px = x + idx as u32 * (chip_w + gap);
            let pw = if idx + 1 == options.len() {
                (x + w).saturating_sub(px)
            } else {
                chip_w
            };
            let rect = Rect {
                x: ox + px,
                y: oy + y,
                w: pw,
                h,
            };
            let mask = flag_option_mask(options, *opt_val);
            let on = (value & mask) != 0;
            let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
            let bg = if on {
                crate::theme::scale_alpha_f32(
                    pal.row_sel_bg,
                    self.mist_alpha(
                        if hovered { 0.44 } else { 0.32 },
                        if hovered { 0.78 } else { 0.64 },
                    ),
                )
            } else if hovered && can_edit {
                crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.24, 0.52))
            } else {
                crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.12, 0.34))
            };
            blend_rect_argb(panel, px, y, pw, h, bg);
            if on {
                draw_tapered_h(
                    panel,
                    px,
                    y + h.saturating_sub(2 * s),
                    pw,
                    2 * s,
                    if ai_flash { pal.ok } else { pal.accent },
                );
            } else if hovered && can_edit {
                draw_tapered_h(
                    panel,
                    px,
                    y + h.saturating_sub(s),
                    pw,
                    s,
                    crate::theme::scale_alpha(pal.accent, 2, 4),
                );
            }
            let max_cols = (pw.saturating_sub(4 * s) / char_w).max(1) as usize;
            let shown_len = label.chars().count().min(max_cols) as u32;
            let tx = px + pw.saturating_sub(shown_len * char_w) / 2;
            let ty = y + h.saturating_sub(7 * s) / 2;
            let ink = if on {
                if ai_flash { pal.ok } else { pal.accent }
            } else if hovered && can_edit {
                pal.ivory
            } else {
                pal.muted
            };
            hud::draw_text_argb(panel, label, tx, ty, s, max_cols, ink);
            if can_edit {
                self.layout.hits.push((
                    rect,
                    HitTarget::ParamToggleFlag {
                        node: node.map(str::to_owned),
                        name: name.to_owned(),
                        mask,
                        label: label.clone(),
                    },
                ));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_xy_mini_badge(
        &self,
        panel: &mut hud::Panel,
        x: u32,
        y: u32,
        sw: u32,
        vx: f64,
        vy: f64,
        ui_meta: &entelechy_session::ParamUiMeta,
        open: bool,
        hovered: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        blend_rect_argb(
            panel,
            x,
            y,
            sw,
            sw,
            crate::theme::scale_alpha_f32(
                pal.track_bg,
                self.mist_alpha(
                    if open || hovered { 0.42 } else { 0.24 },
                    if open || hovered { 0.78 } else { 0.54 },
                ),
            ),
        );
        let mid = sw / 2;
        blend_rect_argb(
            panel,
            x + mid,
            y + s,
            s,
            sw.saturating_sub(2 * s),
            0x36FF_FFFF,
        );
        blend_rect_argb(
            panel,
            x + s,
            y + mid,
            sw.saturating_sub(2 * s),
            s,
            0x36FF_FFFF,
        );
        let (lo, hi) = if let (Some(a), Some(b)) = (ui_meta.min, ui_meta.max)
            && b > a
        {
            (a, b)
        } else {
            let span = vx.abs().max(vy.abs()).max(1.0);
            (-span, span)
        };
        let tx = ((vx - lo) / (hi - lo)).clamp(0.0, 1.0);
        let ty = (1.0 - (vy - lo) / (hi - lo)).clamp(0.0, 1.0);
        let dx = x + s + ((sw.saturating_sub(3 * s) as f64) * tx).round() as u32;
        let dy = y + s + ((sw.saturating_sub(3 * s) as f64) * ty).round() as u32;
        blend_rect_argb(
            panel,
            dx,
            dy,
            2 * s,
            2 * s,
            if open { pal.ivory } else { pal.accent },
        );
        hud::stroke_rect_argb(
            panel,
            x,
            y,
            sw,
            sw,
            s,
            if open {
                pal.accent
            } else if hovered {
                pal.ivory
            } else {
                0x48FF_FFFF
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_dir_mini_badge(
        &self,
        panel: &mut hud::Panel,
        x: u32,
        y: u32,
        sw: u32,
        dir: [f32; 3],
        open: bool,
        hovered: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let tint = if dir[2] < 0.0 {
            pal.secondary
        } else {
            pal.accent
        };
        let tr = ((tint >> 16) & 0xFF) as f32 / 255.0;
        let tg = ((tint >> 8) & 0xFF) as f32 / 255.0;
        let tb = (tint & 0xFF) as f32 / 255.0;
        let half = (sw as f32 - 1.0) * 0.5;
        let inv_r = 1.0 / half.max(1.0);
        let x0 = x.min(panel.width) as usize;
        let y0 = y.min(panel.height) as usize;
        let x1 = x.saturating_add(sw).min(panel.width) as usize;
        let y1 = y.saturating_add(sw).min(panel.height) as usize;
        let stride = panel.width as usize;
        let aa_band = 1.45 * inv_r;
        for py in y0..y1 {
            let ny = -((py - y0) as f32 - half) * inv_r;
            for px in x0..x1 {
                let nx = ((px - x0) as f32 - half) * inv_r;
                let r2 = nx * nx + ny * ny;
                if r2 >= 1.0 + aa_band * 2.0 {
                    continue;
                }
                let r = r2.sqrt();
                let cov = ((1.0 - r) / aa_band + 0.5).clamp(0.0, 1.0);
                if cov <= 0.001 {
                    continue;
                }
                let nz = (1.0 - r2.min(1.0)).sqrt();
                let ndl = (nx * dir[0] + ny * dir[1] + nz * dir[2].abs().max(0.1)).max(0.0);
                let fres = (1.0 - nz).powi(3);
                let rim = if r2 > 0.68 && (open || hovered) {
                    0.48
                } else {
                    fres * 0.28
                };
                let b = 0.14 + 0.65 * ndl + rim;
                let red = ((b * (0.35 + 0.65 * tr)).min(1.0) * 255.0).round() as u32;
                let grn = ((b * (0.35 + 0.65 * tg)).min(1.0) * 255.0).round() as u32;
                let blu = ((b * (0.35 + 0.65 * tb)).min(1.0) * 255.0).round() as u32;
                let a = (cov * 255.0).round() as u32;
                let src = (a << 24) | (red << 16) | (grn << 8) | blu;
                let slot = &mut panel.pixels[py * stride + px];
                *slot = if a >= 255 {
                    src
                } else {
                    blend_word_argb(*slot, src)
                };
            }
        }
        let dot_x = (x as f32 + half + dir[0] * half * 0.72).round().max(0.0) as u32;
        let dot_y = (y as f32 + half - dir[1] * half * 0.72).round().max(0.0) as u32;
        blend_rect_argb(
            panel,
            dot_x.saturating_sub(s / 2),
            dot_y.saturating_sub(s / 2),
            (2 * s).min(sw),
            (2 * s).min(sw),
            pal.ivory,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn render_matrix_capsule(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        node: Option<&str>,
        name: &str,
        summary: &str,
        ai_flash: bool,
        overridden: bool,
        row_hovered: bool,
        can_edit: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let is_open = self.is_matrix_popover_open_for(node, name);
        let hovered = is_open || self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let hot = hovered && can_edit;

        let bg = if is_open {
            crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.38, 0.72))
        } else if hot {
            crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.24, 0.54))
        } else {
            crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.14, 0.40))
        };
        blend_rect_argb(panel, x, y, w, h, bg);
        draw_tapered_h(
            panel,
            x,
            y + h.saturating_sub(s),
            w,
            s,
            if ai_flash {
                pal.ok
            } else if is_open || hot {
                pal.accent
            } else if overridden {
                crate::theme::scale_alpha(pal.accent, 3, 5)
            } else if row_hovered {
                0x32FF_FFFF
            } else {
                0x1EFF_FFFF
            },
        );
        let chev_space = 13 * s;
        let max_cols = (w.saturating_sub(chev_space + 6 * s) / char_w).max(2) as usize;
        let ty = y + h.saturating_sub(7 * s) / 2;
        let ink = if ai_flash {
            pal.ok
        } else if is_open || overridden {
            pal.accent
        } else {
            pal.ivory
        };
        hud::draw_text_argb(panel, summary, x + 5 * s, ty, s, max_cols, ink);
        draw_micro_triangle(
            panel,
            x + w.saturating_sub(7 * s),
            y + h / 2,
            2 * s,
            if is_open {
                CollapsedEdgeSide::Bottom
            } else {
                CollapsedEdgeSide::Top
            },
            if is_open || hot {
                pal.accent
            } else {
                pal.muted
            },
        );
        if can_edit {
            self.layout.hits.push((
                rect,
                HitTarget::ParamOpenMatrix {
                    node: node.map(str::to_owned),
                    name: name.to_owned(),
                    anchor: rect,
                },
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_record_capsule(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        rec_key: &str,
        struct_name: Option<&str>,
        field_count: usize,
        ai_flash: bool,
        overridden: bool,
        row_hovered: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let expanded = self.expanded_records.contains(rec_key);
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if expanded {
            crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.30, 0.60))
        } else if hovered {
            crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.22, 0.50))
        } else {
            crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.14, 0.38))
        };
        blend_rect_argb(panel, x, y, w, h, bg);
        draw_tapered_h(
            panel,
            x,
            y + h.saturating_sub(s),
            w,
            s,
            if ai_flash {
                pal.ok
            } else if expanded || hovered {
                pal.accent
            } else if overridden {
                crate::theme::scale_alpha(pal.accent, 3, 5)
            } else if row_hovered {
                0x32FF_FFFF
            } else {
                0x1EFF_FFFF
            },
        );
        let summary = if let Some(sn) = struct_name {
            format!("{sn} · {field_count}")
        } else if field_count == 1 {
            "{ 1 field }".to_owned()
        } else {
            format!("{{ {field_count} fields }}")
        };
        let chev_space = 13 * s;
        let max_cols = (w.saturating_sub(chev_space + 6 * s) / char_w).max(2) as usize;
        let ty = y + h.saturating_sub(7 * s) / 2;
        hud::draw_text_argb(
            panel,
            &summary,
            x + 5 * s,
            ty,
            s,
            max_cols,
            if expanded || overridden {
                pal.accent
            } else {
                pal.ivory
            },
        );
        draw_micro_triangle(
            panel,
            x + w.saturating_sub(7 * s),
            y + h / 2,
            2 * s,
            if expanded {
                CollapsedEdgeSide::Bottom
            } else {
                CollapsedEdgeSide::Top
            },
            if expanded || hovered {
                pal.accent
            } else {
                pal.muted
            },
        );
        self.layout
            .hits
            .push((rect, HitTarget::ToggleRecordParam(rec_key.to_owned())));
    }

    #[allow(clippy::too_many_arguments)]
    fn render_record_field_row(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        pane_x: u32,
        y: u32,
        card_w: u32,
        row_h: u32,
        gutter_w: u32,
        single_line: bool,
        node_opt: Option<&str>,
        parent_name: &str,
        field_idx: usize,
        field_name: Option<&str>,
        val: &Value,
        default_val: &Value,
        can_edit: bool,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let row_body_h = row_h.saturating_sub(s);
        let row_rect = Rect {
            x: ox + pane_x,
            y: oy + y,
            w: card_w,
            h: row_body_h,
        };
        let is_overridden = value_differs_from_default(val, default_val);
        let row_hovered = self
            .hover_pos
            .is_some_and(|(hx, hy)| row_rect.contains(hx, hy));
        let is_editing = self.param_edit.as_ref().is_some_and(|e| {
            e.node.as_deref() == node_opt
                && e.name == parent_name
                && e.record_field == Some(field_idx)
        });
        let is_scrubbing = self.scrub.as_ref().is_some_and(|d| {
            d.node.as_deref() == node_opt
                && d.name == parent_name
                && d.record_field == Some(field_idx)
        });

        if is_scrubbing || is_editing {
            blend_rect_argb(
                panel,
                pane_x,
                y,
                card_w,
                row_body_h,
                crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.24, 0.52)),
            );
        } else if row_hovered {
            blend_rect_argb(
                panel,
                pane_x,
                y,
                card_w,
                row_body_h,
                crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.14, 0.34)),
            );
        }
        // Subtle vertical tree filament connecting expanded Record children.
        draw_tapered_v(
            panel,
            pane_x + 7 * s,
            y,
            s,
            row_body_h,
            if is_overridden || is_scrubbing {
                crate::theme::scale_alpha(pal.accent, 3, 5)
            } else {
                crate::theme::scale_alpha(pal.muted, 1, 3)
            },
        );

        let label = match field_name {
            Some(fname) if !fname.is_empty() => fname.to_owned(),
            _ => format!("[{field_idx}]"),
        };
        let name_x = pane_x + 13 * s;
        let (ctrl_x, ctrl_y, ctrl_w, ctrl_h) = if single_line {
            let avail_w = card_w.saturating_sub(5 * s + gutter_w);
            let label_w = ((avail_w as f32) * 0.36).round().clamp(
                (54 * s).min(avail_w / 2) as f32,
                (124 * s).min((avail_w * 45) / 100) as f32,
            ) as u32;
            let ty = y + row_body_h.saturating_sub(7 * s) / 2;
            let lbl_cols =
                ((pane_x + 5 * s + label_w).saturating_sub(name_x) / char_w).max(3) as usize;
            hud::draw_text_argb(
                panel,
                &label,
                name_x,
                ty,
                s,
                lbl_cols,
                if is_overridden || is_scrubbing {
                    pal.accent
                } else if row_hovered {
                    pal.ivory
                } else {
                    pal.text
                },
            );
            let cx = pane_x + 5 * s + label_w + 5 * s;
            let cw = (pane_x + card_w)
                .saturating_sub(gutter_w + 2 * s + cx)
                .max(36 * s);
            let ch = 14 * s;
            let cy = y + row_body_h.saturating_sub(ch) / 2;
            (cx, cy, cw, ch)
        } else {
            let lbl_cols = (card_w.saturating_sub(15 * s) / char_w).max(3) as usize;
            hud::draw_text_argb(
                panel,
                &label,
                name_x,
                y + 2 * s,
                s,
                lbl_cols,
                if is_overridden { pal.accent } else { pal.text },
            );
            (name_x, y + 11 * s, card_w.saturating_sub(15 * s), 12 * s)
        };

        if let Some(edit) = &self.param_edit
            && edit.node.as_deref() == node_opt
            && edit.name == parent_name
            && edit.record_field == Some(field_idx)
        {
            let edit_rect = Rect {
                x: ox + ctrl_x,
                y: oy + ctrl_y,
                w: ctrl_w,
                h: ctrl_h,
            };
            blend_rect_argb(
                panel,
                ctrl_x,
                ctrl_y,
                ctrl_w,
                ctrl_h,
                crate::theme::scale_alpha_f32(pal.input_bg, self.mist_alpha(0.50, 0.88)),
            );
            draw_tapered_h(
                panel,
                ctrl_x,
                ctrl_y + ctrl_h.saturating_sub(s),
                ctrl_w,
                s,
                pal.accent,
            );
            let label_prefix = edit
                .component
                .map(|c| format!("{}: ", component_label(c)))
                .unwrap_or_default();
            let shown = format!("{label_prefix}{}", edit.input);
            let cols = (ctrl_w.saturating_sub(8 * s) / char_w).max(4) as usize;
            let ty = ctrl_y + ctrl_h.saturating_sub(7 * s) / 2;
            hud::draw_text_argb(panel, &shown, ctrl_x + 4 * s, ty, s, cols, pal.ivory);
            let caret_x =
                ctrl_x + 4 * s + ((label_prefix.len() + edit.cursor).min(cols) as u32) * char_w;
            if caret_x + 2 * s < ctrl_x + ctrl_w {
                hud::fill_rect_argb(
                    panel,
                    caret_x,
                    ctrl_y + 2 * s,
                    2 * s,
                    ctrl_h.saturating_sub(4 * s).max(7 * s),
                    pal.accent,
                );
            }
            self.layout.hits.push((edit_rect, HitTarget::ParamEditBox));
            return;
        }

        match val {
            Value::Bool(b) => {
                let pill_w = 54 * s;
                let rect = Rect {
                    x: ox + ctrl_x,
                    y: oy + ctrl_y,
                    w: pill_w.min(ctrl_w),
                    h: ctrl_h,
                };
                let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                let sw_w = 20 * s;
                let sw_h = 10 * s;
                let sw_y = ctrl_y + ctrl_h.saturating_sub(sw_h) / 2;
                let track_col = if *b {
                    crate::theme::scale_alpha(pal.ok, if hovered { 2 } else { 1 }, 3)
                } else {
                    crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.20, 0.50))
                };
                blend_rect_argb(panel, ctrl_x, sw_y, sw_w, sw_h, track_col);
                let knob = 6 * s;
                let kx = if *b {
                    ctrl_x + sw_w.saturating_sub(knob + 2 * s)
                } else {
                    ctrl_x + 2 * s
                };
                blend_rect_argb(
                    panel,
                    kx,
                    sw_y + 2 * s,
                    knob,
                    knob,
                    if *b { pal.ok } else { pal.muted },
                );
                let ty = ctrl_y + ctrl_h.saturating_sub(7 * s) / 2;
                hud::draw_text_argb(
                    panel,
                    if *b { "true" } else { "false" },
                    ctrl_x + sw_w + 5 * s,
                    ty,
                    s,
                    5,
                    if *b { pal.ok } else { pal.muted },
                );
                if can_edit {
                    self.layout.hits.push((
                        rect,
                        HitTarget::RecordFieldToggleBool {
                            node: node_opt.map(str::to_owned),
                            name: parent_name.to_owned(),
                            field: field_idx,
                        },
                    ));
                }
            }
            Value::Float(f) => {
                self.render_float_capsule(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    Some(field_idx),
                    format_float(*f),
                    scalar_fill_ratio(f64::from(*f), default_val, None),
                    None,
                    false,
                    is_overridden,
                    row_hovered,
                    can_edit,
                    s,
                );
            }
            Value::Double(d) => {
                self.render_float_capsule(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    Some(field_idx),
                    format_f64(*d),
                    scalar_fill_ratio(*d, default_val, None),
                    None,
                    false,
                    is_overridden,
                    row_hovered,
                    can_edit,
                    s,
                );
            }
            Value::Int(_) | Value::Long(_) => {
                let v_i64 = match val {
                    Value::Int(i) => i64::from(*i),
                    Value::Long(l) => *l,
                    _ => 0,
                };
                let step_w = if can_edit && ctrl_w >= 54 * s {
                    (14 * s).min(ctrl_w / 4)
                } else {
                    0
                };
                let seam = if step_w > 0 { s } else { 0 };
                let mid_x = ctrl_x + step_w + seam;
                let mid_w = ctrl_w.saturating_sub((step_w + seam) * 2).max(20 * s);
                let mid_rect = Rect {
                    x: ox + mid_x,
                    y: oy + ctrl_y,
                    w: mid_w,
                    h: ctrl_h,
                };
                blend_rect_argb(
                    panel,
                    mid_x,
                    ctrl_y,
                    mid_w,
                    ctrl_h,
                    crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.14, 0.40)),
                );
                let txt = format!("{v_i64}");
                let max_cols = (mid_w.saturating_sub(4 * s) / char_w).max(1) as usize;
                let tx = mid_x + mid_w.saturating_sub(txt.len().min(max_cols) as u32 * char_w) / 2;
                let ty = ctrl_y + ctrl_h.saturating_sub(7 * s) / 2;
                hud::draw_text_argb(
                    panel,
                    &txt,
                    tx,
                    ty,
                    s,
                    max_cols,
                    if is_overridden { pal.accent } else { pal.ivory },
                );
                if can_edit {
                    self.layout.hits.push((
                        mid_rect,
                        HitTarget::RecordFieldScrub {
                            node: node_opt.map(str::to_owned),
                            name: parent_name.to_owned(),
                            field: field_idx,
                            component: None,
                        },
                    ));
                    if step_w > 0 {
                        let dec_rect = Rect {
                            x: ox + ctrl_x,
                            y: oy + ctrl_y,
                            w: step_w,
                            h: ctrl_h,
                        };
                        let inc_x = mid_x + mid_w + seam;
                        let inc_rect = Rect {
                            x: ox + inc_x,
                            y: oy + ctrl_y,
                            w: step_w,
                            h: ctrl_h,
                        };
                        let dec_hov = self
                            .hover_pos
                            .is_some_and(|(hx, hy)| dec_rect.contains(hx, hy));
                        let inc_hov = self
                            .hover_pos
                            .is_some_and(|(hx, hy)| inc_rect.contains(hx, hy));
                        let dec_bg = if dec_hov {
                            crate::theme::scale_alpha_f32(
                                pal.row_hover_bg,
                                self.mist_alpha(0.32, 0.64),
                            )
                        } else {
                            crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.10, 0.34))
                        };
                        let inc_bg = if inc_hov {
                            crate::theme::scale_alpha_f32(
                                pal.row_hover_bg,
                                self.mist_alpha(0.32, 0.64),
                            )
                        } else {
                            crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.10, 0.34))
                        };
                        blend_rect_argb(panel, ctrl_x, ctrl_y, step_w, ctrl_h, dec_bg);
                        blend_rect_argb(panel, inc_x, ctrl_y, step_w, ctrl_h, inc_bg);
                        blend_rect_argb(
                            panel,
                            ctrl_x + step_w.saturating_sub(5 * s) / 2,
                            ctrl_y + ctrl_h.saturating_sub(s) / 2,
                            5 * s,
                            s,
                            if dec_hov { pal.accent } else { pal.muted },
                        );
                        let px = inc_x + step_w.saturating_sub(5 * s) / 2;
                        let inc_col = if inc_hov { pal.accent } else { pal.muted };
                        blend_rect_argb(
                            panel,
                            px,
                            ctrl_y + ctrl_h.saturating_sub(s) / 2,
                            5 * s,
                            s,
                            inc_col,
                        );
                        blend_rect_argb(
                            panel,
                            px + 2 * s,
                            ctrl_y + ctrl_h.saturating_sub(5 * s) / 2,
                            s,
                            5 * s,
                            inc_col,
                        );
                        self.layout.hits.push((
                            dec_rect,
                            HitTarget::RecordFieldStepInt {
                                node: node_opt.map(str::to_owned),
                                name: parent_name.to_owned(),
                                field: field_idx,
                                delta: -1,
                            },
                        ));
                        self.layout.hits.push((
                            inc_rect,
                            HitTarget::RecordFieldStepInt {
                                node: node_opt.map(str::to_owned),
                                name: parent_name.to_owned(),
                                field: field_idx,
                                delta: 1,
                            },
                        ));
                    }
                }
            }
            Value::Vec2(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            Value::Vec3(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            Value::Vec4(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| format_float(*x)).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            Value::DVec2(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| format_f64(*x)).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            Value::DVec3(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| format_f64(*x)).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            Value::DVec4(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| format_f64(*x)).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            Value::IVec2(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            Value::IVec3(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            Value::IVec4(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            Value::LVec2(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            Value::LVec3(v) => {
                self.render_record_vec_chips(
                    panel,
                    ox,
                    oy,
                    ctrl_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    node_opt,
                    parent_name,
                    field_idx,
                    &v.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                    can_edit,
                    s,
                );
            }
            other => {
                let shown = format!("{other}");
                let cols = (ctrl_w / char_w).max(6) as usize;
                let ty = ctrl_y + ctrl_h.saturating_sub(7 * s) / 2;
                hud::draw_text_argb(panel, &shown, ctrl_x, ty, s, cols, pal.text);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_record_vec_chips(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        node: Option<&str>,
        parent_name: &str,
        field_idx: usize,
        values: &[String],
        can_edit: bool,
        s: u32,
    ) {
        const AXIS_COLS: [u32; 4] = [0xFFE0_7A88, 0xFF6C_D8A4, 0xFF70_B4F4, 0xFFC6_8CF4];
        let pal = self.theme.palette();
        let count = values.len().max(1) as u32;
        let gap = 2 * s;
        let chip_w = w.saturating_sub(gap * (count - 1)) / count;
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        for (idx, val_str) in values.iter().enumerate() {
            let cx = x + idx as u32 * (chip_w + gap);
            let rect = Rect {
                x: ox + cx,
                y: oy + y,
                w: chip_w,
                h,
            };
            let active = self.scrub.as_ref().is_some_and(|d| {
                d.node.as_deref() == node
                    && d.name == parent_name
                    && d.record_field == Some(field_idx)
                    && d.component == Some(idx)
            });
            let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
            let axis_col = AXIS_COLS[idx.min(3)];
            blend_rect_argb(
                panel,
                cx,
                y,
                chip_w,
                h,
                if active {
                    crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.36, 0.70))
                } else if hovered && can_edit {
                    crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.24, 0.52))
                } else {
                    crate::theme::scale_alpha_f32(pal.track_bg, self.mist_alpha(0.14, 0.40))
                },
            );
            blend_rect_argb(panel, cx, y + s, 2 * s, h.saturating_sub(2 * s), axis_col);
            let ty = y + h.saturating_sub(7 * s) / 2;
            let cols = (chip_w.saturating_sub(5 * s) / char_w).max(2) as usize;
            hud::draw_text_argb(
                panel,
                val_str,
                cx + 4 * s,
                ty,
                s,
                cols,
                if active { pal.accent } else { pal.ivory },
            );
            if can_edit {
                self.layout.hits.push((
                    rect,
                    HitTarget::RecordFieldScrub {
                        node: node.map(str::to_owned),
                        name: parent_name.to_owned(),
                        field: field_idx,
                        component: Some(idx),
                    },
                ));
            }
        }
    }
    fn ensure_kernel_view(
        &mut self,
        session: &Session,
        detail: Option<&crate::graph_canvas::GraphNodeDetail>,
    ) -> Arc<KernelViewCache> {
        #[cfg(feature = "documents")]
        let history_rev = session.position().0;
        #[cfg(not(feature = "documents"))]
        let history_rev = 0;

        let capsule_sig = session
            .capsule_trust()
            .map(|t| u64::from_le_bytes(t.world_hash[..8].try_into().unwrap_or([0; 8])))
            .unwrap_or(0)
            ^ ((session.capsule_sources().len() as u64) << 32);

        let key = KernelViewKey {
            selected_id: detail.map(|d| d.id.clone()),
            runtime_rev: session.runtime().revision(),
            history_rev,
            graph_ptr: session
                .graph()
                .map_or(0, |g| std::ptr::from_ref(g) as usize),
            capsule_sig,
        };
        if let Some(cached) = &self.kernel_view_cache
            && cached.key == key
        {
            return Arc::clone(cached);
        }
        let (meta_line, source, owner_item) = resolve_selected_kernel(session, detail);
        let content_hash = fnv_str(&source);
        let raw_lines = source.lines().count().max(1);
        let built = Arc::new(KernelViewCache {
            key,
            meta_line,
            source,
            content_hash,
            raw_lines,
            owner_item,
        });
        self.kernel_view_cache = Some(Arc::clone(&built));
        built
    }

    /// Steps to the next/previous match in `GRAPH`: either focusing & centering
    /// matching nodes on the canvas (`Params` mode) or jumping & auto-unfolding
    /// inside the active Kernel source (`Kernel` mode).
    pub(super) fn step_graph_search(&mut self, session: &Session, forward: bool, advance: bool) {
        let query = self.search_query.trim().to_owned();
        if query.is_empty() {
            return;
        }
        if self.graph_pane_mode == GraphPaneMode::Kernel {
            let query_lower = query.to_lowercase();
            let detail = self
                .graph
                .selected()
                .and_then(|id| self.graph.inspect_node(session, id, &[]));
            let kview = self.ensure_kernel_view(session, detail.as_ref());
            let sc = self.ensure_code_matches(&kview.source, kview.content_hash, &query_lower);
            if sc.match_lines.is_empty() {
                return;
            }
            let len = sc.match_lines.len();
            if advance {
                self.search_match_idx = if forward {
                    (self.search_match_idx + 1) % len
                } else {
                    (self.search_match_idx + len - 1) % len
                };
            } else {
                self.search_match_idx %= len;
            }
            let target_line = sc.match_lines[self.search_match_idx];
            self.reveal_code_line(kview.content_hash, &kview.source, true, target_line, false);
            return;
        }

        if self.graph_canvas_collapsed {
            self.param_scroll = 0;
            return;
        }

        self.graph.set_search_query(&query);
        let matches = self.graph.search_matches(session, &query);
        if matches.is_empty() {
            let q_lower = query.to_lowercase();
            let hits_scene_param = session.graph().is_some_and(|g| {
                g.params.iter().any(|p| {
                    contains_ci(&p.name, &q_lower) || contains_ci(&p.ty.to_string(), &q_lower)
                })
            });
            if hits_scene_param && self.graph.selected().is_some() {
                self.graph.select(None);
                self.param_scroll = 0;
            }
            return;
        }
        let len = matches.len();
        if advance {
            self.search_match_idx = if forward {
                (self.search_match_idx + 1) % len
            } else {
                (self.search_match_idx + len - 1) % len
            };
        } else {
            self.search_match_idx %= len;
        }
        let target = &matches[self.search_match_idx];
        if self.graph.focus_node(session, target) {
            self.param_scroll = 0;
            self.kernel_scroll = 0;
        }
    }

    /// Returns the currently displayed `GRAPH [kernel]` source directly from
    /// the cache for clipboard copy without per-frame string cloning.
    pub(super) fn selected_kernel_text(&self) -> Option<String> {
        self.kernel_view_cache.as_ref().map(|v| v.source.clone())
    }
}

fn resolve_selected_kernel(
    session: &Session,
    detail: Option<&crate::graph_canvas::GraphNodeDetail>,
) -> (String, String, Option<String>) {
    let scene_owner = || -> Option<String> {
        #[cfg(feature = "documents")]
        if let Ok(snap) = session.project_documents(false) {
            return Some(snap.root_relative);
        }
        find_capsule_scene_source(session.capsule_sources()).map(|(rel, _)| rel)
    };

    if let Some(detail) = detail {
        match detail.kind {
            GraphNodeKind::Node => {
                if let Some(graph) = session.graph()
                    && let Some(node) = graph.nodes.iter().find(|n| &*n.id.0 == detail.id.as_str())
                    && let Some(version) = session.runtime().kernel(&node.kernel)
                {
                    if let Some(native) = version.native() {
                        let ins = if detail.inputs.is_empty() {
                            "(none)".to_owned()
                        } else {
                            detail
                                .inputs
                                .iter()
                                .map(|(p, s, st)| {
                                    format!("{p} {} {s}", if *st { "<~" } else { "<-" })
                                })
                                .collect::<Vec<_>>()
                                .join("\n  ")
                        };
                        let outs = if detail.outputs.is_empty() {
                            "(none)".to_owned()
                        } else {
                            detail.outputs.join(", ")
                        };
                        let body = format!(
                            "// Built-in Host Native Operation\n\
                             node {}: {} {{\n\
                               {}\n\
                             }}\n\
                             // outputs: {outs}\n",
                            detail.id, node.kernel, ins
                        );
                        return (format!("native host op · {native:?}"), body, scene_owner());
                    }

                    let generation = version.generation().0;
                    let hash = version
                        .semantic_hash()
                        .map(|h| format!(" · #{}", h.short()))
                        .unwrap_or_default();
                    let caps = version
                        .module()
                        .map(|m| m.manifest.requires.to_string())
                        .filter(|s| !s.is_empty())
                        .map(|s| format!(" · {s}"))
                        .unwrap_or_default();
                    #[cfg(feature = "documents")]
                    let mut owner = session.kernel_owner_relative(version.id());
                    #[cfg(not(feature = "documents"))]
                    let mut owner: Option<String> = None;

                    let src = if !version.source().trim().is_empty() {
                        version.source().to_owned()
                    } else if let Some((found_rel, found_src)) = find_kernel_in_capsule_sources(
                        session.capsule_sources(),
                        &version.id().to_string(),
                    ) {
                        if owner.is_none() {
                            owner = Some(found_rel);
                        }
                        found_src
                    } else {
                        format_compiled_ir_law(session, &version)
                    };

                    let owner_tag = owner
                        .as_deref()
                        .map(|o| format!(" · {o}"))
                        .unwrap_or_default();
                    let meta = format!("g{generation}{hash}{caps}{owner_tag}");
                    return (meta, src, owner);
                }
            }
            GraphNodeKind::Subgraph => {
                let mut lines = vec![format!(
                    "// Subgraph `{}` ({} nodes)",
                    detail.id.trim_start_matches("grp:"),
                    detail.child_nodes.len()
                )];
                for child in &detail.child_nodes {
                    let k = session
                        .graph()
                        .and_then(|g| g.nodes.iter().find(|n| &*n.id.0 == child.as_str()))
                        .map(|n| format!(" : {}", n.kernel))
                        .unwrap_or_default();
                    lines.push(format!("node {child}{k}"));
                }
                return (
                    format!("subgraph · {} nodes", detail.child_nodes.len()),
                    lines.join("\n"),
                    scene_owner(),
                );
            }
            GraphNodeKind::Input => {
                let name = detail.id.trim_start_matches("in:");
                #[cfg(feature = "documents")]
                let owner = session
                    .project_documents(false)
                    .ok()
                    .and_then(|snap| {
                        snap.field_inputs
                            .iter()
                            .find(|f| f.name == name)
                            .map(|f| f.relative.clone())
                            .or(Some(snap.root_relative))
                    })
                    .or_else(scene_owner);
                #[cfg(not(feature = "documents"))]
                let owner = scene_owner();
                let body = format!("// Scene External Input\ninput {name};\n");
                return (format!("scene input · {name}"), body, owner);
            }
            GraphNodeKind::Draft => {
                let target = detail.kernel.as_deref().unwrap_or("?");
                let ins: Vec<String> = detail
                    .inputs
                    .iter()
                    .map(|(p, src, _)| format!("    {p} <- {src};"))
                    .collect();
                let body = format!(
                    "// Uncommitted Canvas Draft Node\n\
                     // Connect all required input sockets on the graph canvas to commit.\n\
                     node {}: {target} {{\n{}\n}}\n",
                    detail.id,
                    ins.join("\n")
                );
                return (format!("draft · {target}"), body, scene_owner());
            }
            GraphNodeKind::Output => {
                let name = detail.id.trim_start_matches("out:");
                let src = detail
                    .inputs
                    .first()
                    .map(|(_, s, _)| s.as_str())
                    .unwrap_or("?");
                let body = format!("// Scene Output\noutput {name} <- {src};\n");
                return (format!("scene output · {name}"), body, scene_owner());
            }
        }
    }

    #[cfg(feature = "documents")]
    if let Ok(text) = session.scene_text() {
        let root_rel = session
            .root()
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "scene.esn".to_owned());
        let lines = text.lines().count();
        return (
            format!("{root_rel} · {lines} lines · select a node for its kernel"),
            text,
            Some(root_rel),
        );
    }

    if let Some((rel, text)) = find_capsule_scene_source(session.capsule_sources()) {
        let lines = text.lines().count();
        return (
            format!("{rel} · {lines} lines · select a node for its kernel"),
            text,
            Some(rel),
        );
    }

    (
        "select a graph node to inspect its Kernel law".to_owned(),
        "// Select any compute node on the graph canvas to inspect its `.ent` Kernel source.\n"
            .to_owned(),
        None,
    )
}

fn find_capsule_scene_source(sources: &[(String, String)]) -> Option<(String, String)> {
    sources
        .iter()
        .find(|(rel, _)| rel.to_ascii_lowercase().ends_with(".esn"))
        .map(|(rel, text)| (rel.clone(), text.clone()))
}

/// Locates a `kernel <id> { ... }` declaration inside a sealed capsule's signed
/// `.ent` / `.esn` sources, returning `(owner_relative, source_block)` including
/// immediately preceding doc-comment lines.
fn find_kernel_in_capsule_sources(
    sources: &[(String, String)],
    kernel_id: &str,
) -> Option<(String, String)> {
    if sources.is_empty() || kernel_id.is_empty() {
        return None;
    }
    let unversioned = kernel_id.strip_suffix("@1");
    // Search `.ent` kernel modules first, then `.esn` scene files (inline kernels).
    for prefer_ent in [true, false] {
        for (rel, text) in sources {
            let is_ent = rel.to_ascii_lowercase().ends_with(".ent");
            let is_esn = rel.to_ascii_lowercase().ends_with(".esn");
            if prefer_ent && !is_ent {
                continue;
            }
            if !prefer_ent && !is_esn {
                continue;
            }
            if let Some(block) = extract_kernel_block(text, kernel_id, unversioned) {
                return Some((rel.clone(), block));
            }
        }
    }
    None
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'@')
}

fn extract_kernel_block(text: &str, kernel_id: &str, unversioned: Option<&str>) -> Option<String> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut depth: i32 = 0;

    while i < len {
        // Skip line comments
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Skip block comments
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        // Skip string literals
        if bytes[i] == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }

        if depth == 0 && bytes[i] == b'k' {
            let at_word_start = i == 0 || !is_ident_char(bytes[i - 1]);
            if at_word_start
                && i + 6 < len
                && &bytes[i..i + 6] == b"kernel"
                && bytes[i + 6].is_ascii_whitespace()
            {
                let kw_start = i;
                let mut j = i + 6;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let id_start = j;
                while j < len && is_ident_char(bytes[j]) {
                    j += 1;
                }
                let ident = &text[id_start..j];
                let matched = ident == kernel_id || unversioned.is_some_and(|base| ident == base);
                if matched {
                    // Advance past optional whitespace/comments to opening `{`.
                    while j < len {
                        if bytes[j].is_ascii_whitespace() {
                            j += 1;
                        } else if j + 1 < len && bytes[j] == b'/' && bytes[j + 1] == b'/' {
                            j += 2;
                            while j < len && bytes[j] != b'\n' {
                                j += 1;
                            }
                        } else {
                            break;
                        }
                    }
                    if j < len && bytes[j] == b'{' {
                        let block_start = include_preceding_doc_comments(text, kw_start);
                        let mut k = j + 1;
                        let mut kdepth: i32 = 1;
                        while k < len && kdepth > 0 {
                            if k + 1 < len && bytes[k] == b'/' && bytes[k + 1] == b'/' {
                                k += 2;
                                while k < len && bytes[k] != b'\n' {
                                    k += 1;
                                }
                                continue;
                            }
                            if k + 1 < len && bytes[k] == b'/' && bytes[k + 1] == b'*' {
                                k += 2;
                                while k + 1 < len && !(bytes[k] == b'*' && bytes[k + 1] == b'/') {
                                    k += 1;
                                }
                                k = (k + 2).min(len);
                                continue;
                            }
                            if bytes[k] == b'"' {
                                k += 1;
                                while k < len {
                                    if bytes[k] == b'\\' && k + 1 < len {
                                        k += 2;
                                        continue;
                                    }
                                    if bytes[k] == b'"' {
                                        k += 1;
                                        break;
                                    }
                                    k += 1;
                                }
                                continue;
                            }
                            match bytes[k] {
                                b'{' => kdepth += 1,
                                b'}' => kdepth -= 1,
                                _ => {}
                            }
                            k += 1;
                        }
                        if kdepth == 0 {
                            if k < len && bytes[k] == b'\r' {
                                k += 1;
                            }
                            if k < len && bytes[k] == b'\n' {
                                k += 1;
                            }
                            return Some(text[block_start..k].to_owned());
                        }
                    }
                }
            }
        }

        match bytes[i] {
            b'{' => depth += 1,
            b'}' if depth > 0 => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    None
}

fn include_preceding_doc_comments(text: &str, kw_start: usize) -> usize {
    let bytes = text.as_bytes();
    // Snap to start of the `kernel` keyword's own line.
    let mut line_start = kw_start;
    while line_start > 0 && bytes[line_start - 1] != b'\n' {
        line_start -= 1;
    }
    let mut start = line_start;
    while start > 0 {
        // Walk back over the previous line's newline (`\n` or `\r\n`).
        let mut prev_end = start - 1;
        if prev_end > 0 && bytes[prev_end - 1] == b'\r' {
            prev_end -= 1;
        }
        let mut prev_start = prev_end;
        while prev_start > 0 && bytes[prev_start - 1] != b'\n' {
            prev_start -= 1;
        }
        let trimmed = text[prev_start..prev_end].trim();
        if trimmed.starts_with("//") {
            start = prev_start;
        } else {
            break;
        }
    }
    start
}

fn resolve_struct_type_names(raw: &str, struct_names: &[&str]) -> String {
    if struct_names.is_empty() || !raw.contains('S') {
        return raw.to_owned();
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_';
        if prev_ok && bytes[i] == b'S' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            let next_ok =
                j == bytes.len() || (!bytes[j].is_ascii_alphanumeric() && bytes[j] != b'_');
            if next_ok
                && let Ok(idx) = raw[i + 1..j].parse::<usize>()
                && let Some(name) = struct_names.get(idx)
            {
                out.push_str(name);
                i = j;
                continue;
            }
        }
        let ch = raw[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Synthesizes a readable, syntax-highlighted Compiled IR Kernel Law summary
/// from the validated IR [`entelechy_kernel::Manifest`] / `Module` and capsule
/// proofs whenever original `.ent` source text is not bundled (package Kernels,
/// `--no-source` capsules, or `--strip-symbols` builds).
fn format_compiled_ir_law(session: &Session, version: &entelechy_kernel::KernelVersion) -> String {
    let id_str = version.id().to_string();
    let Some(module) = version.module() else {
        return format!("// Compiled Kernel `{id_str}` (no IR or source attached)\n");
    };
    let manifest = &module.manifest;
    let struct_names: Vec<&str> = module.structs.iter().map(|s| s.name.as_str()).collect();
    let fmt_ty = |s: String| resolve_struct_type_names(&s, &struct_names);

    let mut out = String::new();
    let has_sources = !session.capsule_sources().is_empty();
    let note = if has_sources {
        "compiled package/external IR — source outside capsule"
    } else {
        "sealed binary IR — source omitted (--no-source)"
    };
    out.push_str(&format!("// Compiled IR Kernel Law ({note})\n"));
    out.push_str(&format!(
        "// mode: {} · budget: {} · worst_work: {} · entry: {} ops",
        manifest.mode,
        manifest.budget,
        module.worst_work(),
        module.entry.body.len(),
    ));
    if !module.functions.is_empty() {
        out.push_str(&format!(" · helpers: {}", module.functions.len()));
    }
    if !module.structs.is_empty() {
        out.push_str(&format!(" · structs: {}", module.structs.len()));
    }
    out.push('\n');

    if let Some(trust) = session.capsule_trust() {
        for proof in trust.proofs.iter().filter(|p| p.kernel_id == id_str) {
            out.push_str(&format!("// proof [{}]: {}\n", proof.kind, proof.summary));
        }
    }

    out.push_str(&format!("\nkernel {id_str} {{\n"));
    let req = manifest.requires.to_string();
    if !req.is_empty() {
        let joined = req
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| format!("{t};"))
            .collect::<Vec<_>>()
            .join(" ");
        out.push_str(&format!("    requires {{ {joined} }}\n"));
    }
    for port in &manifest.inputs {
        let ty = fmt_ty(port.ty.to_string());
        out.push_str(&format!("    input {}: {ty};\n", port.name));
    }
    for param in &manifest.params {
        let ty = fmt_ty(param.ty.to_string());
        out.push_str(&format!(
            "    param {}: {ty} = {};\n",
            param.name, param.default
        ));
    }
    for port in &manifest.outputs {
        let ty = fmt_ty(port.ty.to_string());
        out.push_str(&format!("    output {}: {ty};\n", port.name));
    }
    if !manifest.memories.is_empty() {
        out.push_str(&format!(
            "    // memories: {}\n",
            manifest.memories.join(", ")
        ));
    }
    if !module.structs.is_empty() {
        out.push_str("\n    // Struct layouts:\n");
        for st in module.structs.iter().take(8) {
            let fields = st
                .fields
                .iter()
                .map(|f| format!("{}: {}", f.name, fmt_ty(f.ty.to_string())))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!("    //   struct {} {{ {fields} }}\n", st.name));
        }
        if module.structs.len() > 8 {
            out.push_str(&format!(
                "    //   ... +{} more structs\n",
                module.structs.len() - 8
            ));
        }
    }
    if !module.functions.is_empty() {
        out.push_str("\n    // Compiled helpers:\n");
        for f in module.functions.iter().take(12) {
            let args = f
                .args
                .iter()
                .map(|a| fmt_ty(a.to_string()))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!(
                "    //   fn {}({args})  [{} ops]\n",
                f.name,
                f.body.len()
            ));
        }
        if module.functions.len() > 12 {
            out.push_str(&format!(
                "    //   ... +{} more helpers\n",
                module.functions.len() - 12
            ));
        }
    }
    out.push_str(&format!(
        "\n    // Validated IR body ({} mode, {} top-level ops",
        manifest.mode,
        module.entry.body.len()
    ));
    if module.merge.is_some() {
        out.push_str(", +merge");
    }
    if module.init.is_some() {
        out.push_str(", +init");
    }
    out.push_str(")\n}\n");
    out
}

/// Formats a continuous `Float` / `Double` readout according to declarative
/// semantic widget hints (`percent`, `angle` / `deg`, `rad`, or plain numeric),
/// returning `(label, fill_ratio, optional_compass_dial_radians)`.
fn format_float_semantic(
    val: f64,
    is_double: bool,
    default_val: &Value,
    ui_meta: Option<&entelechy_session::ParamUiMeta>,
) -> (String, f32, Option<f32>) {
    let widget = ui_meta.and_then(|m| m.widget.as_deref()).unwrap_or("");
    if widget.eq_ignore_ascii_case("percent") || widget.eq_ignore_ascii_case("pct") || widget == "%"
    {
        let pct = format!("{}%", format_float((val * 100.0) as f32));
        let ratio = if let Some(m) = ui_meta
            && let (Some(lo), Some(hi)) = (m.min, m.max)
            && lo.is_finite()
            && hi.is_finite()
            && hi > lo
        {
            ((val - lo) / (hi - lo)).clamp(0.0, 1.0) as f32
        } else {
            (val as f32).clamp(0.0, 1.0)
        };
        return (pct, ratio, None);
    }
    if widget.eq_ignore_ascii_case("angle") || widget.eq_ignore_ascii_case("deg") {
        let lbl = format!("{}°", format_float(val as f32));
        let ratio = if let Some(m) = ui_meta
            && let (Some(lo), Some(hi)) = (m.min, m.max)
            && lo.is_finite()
            && hi.is_finite()
            && hi > lo
        {
            ((val - lo) / (hi - lo)).clamp(0.0, 1.0) as f32
        } else {
            (val.rem_euclid(360.0) / 360.0) as f32
        };
        return (lbl, ratio, Some((val as f32).to_radians()));
    }
    if widget.eq_ignore_ascii_case("rad") {
        let deg = (val as f32).to_degrees();
        let lbl = format!("{}°", format_float(deg));
        let ratio = if let Some(m) = ui_meta
            && let (Some(lo), Some(hi)) = (m.min, m.max)
            && lo.is_finite()
            && hi.is_finite()
            && hi > lo
        {
            ((val - lo) / (hi - lo)).clamp(0.0, 1.0) as f32
        } else {
            (val.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU) as f32
        };
        return (lbl, ratio, Some(val as f32));
    }
    (
        if is_double {
            format_f64(val)
        } else {
            format_float(val as f32)
        },
        scalar_fill_ratio(val, default_val, ui_meta),
        None,
    )
}

/// Splits a snake_case parameter name into `(prefix, suffix)` for automatic
/// contiguous prefix grouping (`start_pose` -> `("start", "pose")`).
fn split_param_prefix(name: &str) -> Option<(&str, &str)> {
    let idx = name.find('_')?;
    if idx < 2 || idx + 1 >= name.len() {
        return None;
    }
    Some((&name[..idx], &name[idx + 1..]))
}
