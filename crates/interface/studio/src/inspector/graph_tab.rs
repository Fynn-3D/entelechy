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
use super::helpers::{component_label, format_float, scalar_fill_ratio, vec_color_swatch};
use super::icons::{StudioIcon, draw_icon};
use super::render::{blend_rect_argb, draw_tapered_h, draw_tapered_v, feather_rect_edges};
use super::{
    AI_TOUCH_FLASH, GraphPaneMode, HitTarget, Inspector, InspectorFrameInfo, Rect, ScrollKind,
    SplitterKind,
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
            self.graph.sync_layout(session);
            self.render_houdini_param_pane(
                panel,
                session,
                info,
                ox,
                oy,
                pad_x,
                body_y + 4 * s,
                full_w,
                body_h.saturating_sub(8 * s),
                wide,
                s,
            );
            return;
        }

        let (gx, gy, gw, gh, param_pane) = if self.graph_params_collapsed {
            if wide {
                let rail_w = 16 * s;
                let rail_gap = 4 * s;
                let gw = full_w.saturating_sub(rail_w + rail_gap).max(48 * s);
                let rail_x = pad_x + gw + rail_gap;
                let rail_y = body_y + 4 * s;
                let rail_h = body_h.saturating_sub(8 * s);
                self.render_collapsed_params_rail(
                    panel, session, info, ox, oy, rail_x, rail_y, rail_w, rail_h, true, s,
                );
                (
                    pad_x,
                    body_y + 4 * s,
                    gw,
                    body_h.saturating_sub(8 * s),
                    None,
                )
            } else {
                let rail_h = 14 * s;
                let rail_gap = 4 * s;
                let gy = body_y + 4 * s;
                let gh = body_h.saturating_sub(rail_h + rail_gap + 6 * s).max(48 * s);
                let rail_y = gy + gh + rail_gap;
                self.render_collapsed_params_rail(
                    panel, session, info, ox, oy, pad_x, rail_y, full_w, rail_h, false, s,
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
    fn render_collapsed_params_rail(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        wide: bool,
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
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let sel = self.graph.selected();
        let param_count = session.graph().map(|g| g.params.len()).unwrap_or(0);
        let mod_count = session.params().len();
        let has_focus = sel.is_some() || mod_count > 0;

        let bg = if hovered {
            Some(crate::theme::scale_alpha_f32(
                pal.row_sel_bg,
                self.mist_alpha(0.30, 0.68),
            ))
        } else if has_focus {
            let a = self.mist_alpha(0.0, 0.32);
            (a > 0.02).then(|| crate::theme::scale_alpha_f32(pal.header_bg, a))
        } else {
            let a = self.mist_alpha(0.0, 0.22);
            (a > 0.02).then(|| crate::theme::scale_alpha_f32(pal.card_bg, a))
        };
        let accent_col = if hovered || sel.is_some() {
            pal.accent
        } else if mod_count > 0 {
            pal.border_accent
        } else {
            crate::theme::scale_alpha(pal.muted, 1, 3)
        };
        if let Some(fill) = bg {
            blend_rect_argb(panel, x, y, w, h, fill);
        }
        if wide {
            draw_tapered_v(panel, x, y + 4 * s, s, h.saturating_sub(8 * s), accent_col);
            // Status pip at top of vertical rail (accent = node selected/mod, ok = pv active).
            if has_focus || info.preview_node.is_some() {
                let dot_col = if sel.is_some() || mod_count > 0 {
                    pal.accent
                } else {
                    pal.ok
                };
                hud::fill_rect_argb(
                    panel,
                    x + w.saturating_sub(4 * s) / 2,
                    y + 5 * s,
                    4 * s,
                    4 * s,
                    dot_col,
                );
            }
            let icon_x = x + w.saturating_sub(7 * s) / 2;
            let glyph_x = x + w.saturating_sub(char_w) / 2;
            let ink = if hovered || sel.is_some() {
                pal.accent
            } else {
                pal.ivory
            };
            if h >= 92 * s {
                let letters = ["p", "a", "r", "a", "m"];
                let step = 10 * s;
                let total_h = 22 * s + letters.len() as u32 * step;
                let start_y = y + h.saturating_sub(total_h) / 2;
                draw_icon(panel, icon_x, start_y, s, ink, StudioIcon::Sliders);
                draw_icon(
                    panel,
                    icon_x,
                    start_y + 11 * s,
                    s,
                    ink,
                    StudioIcon::ChevronLeft,
                );
                for (i, ch) in letters.iter().enumerate() {
                    let c = if hovered { pal.ivory } else { pal.muted };
                    hud::draw_text_argb(
                        panel,
                        ch,
                        glyph_x,
                        start_y + 22 * s + i as u32 * step,
                        s,
                        1,
                        c,
                    );
                }
            } else {
                let cy = y + h.saturating_sub(7 * s) / 2;
                draw_icon(panel, icon_x, cy, s, ink, StudioIcon::ChevronLeft);
            }
        } else {
            draw_tapered_h(panel, x + 4 * s, y, w.saturating_sub(8 * s), s, accent_col);
            let ink = if hovered || sel.is_some() {
                pal.accent
            } else {
                pal.ivory
            };
            let iy = y + h.saturating_sub(7 * s) / 2;
            draw_icon(panel, x + 5 * s, iy, s, ink, StudioIcon::Sliders);
            let right_x = x + w.saturating_sub(12 * s);
            draw_icon(panel, right_x, iy, s, ink, StudioIcon::ChevronUp);
            let lbl = if let Some(id) = sel {
                let clean = id
                    .trim_start_matches("grp:")
                    .trim_start_matches("in:")
                    .trim_start_matches("out:");
                format!("{clean} · params")
            } else if mod_count > 0 {
                format!("params ({param_count}) · {mod_count} mod")
            } else {
                format!("params ({param_count})")
            };
            let cols = (right_x.saturating_sub(x + 17 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(panel, &lbl, x + 15 * s, iy, s, cols, ink);
        }
        self.layout.hits.push((rect, HitTarget::ToggleGraphParams));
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
                .filter(|p| overrides.contains_key(&p.name))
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
            let lbl = if overridden_count > 0 {
                format!(
                    "scene params ({}) · {overridden_count} mod",
                    graph.params.len()
                )
            } else {
                format!("scene params ({})", graph.params.len())
            };
            let hdr_cols = (right_edge.saturating_sub(pane_x) / char_w).max(6) as usize;
            hud::draw_text_argb(panel, &lbl, pane_x, list_y + 2 * s, s, hdr_cols, pal.accent);
            list_y += hdr_h + 2 * s;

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
        let mode_h = 12 * s;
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
        // right-edge tool dock; [graph] restores the full node graph).
        if is_tool_node || self.graph_canvas_collapsed {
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
            }
        }
        draw_tapered_h(
            panel,
            pane_x,
            list_y + mode_h + s,
            pane_w,
            s,
            crate::theme::scale_alpha(pal.muted, 1, 7),
        );

        if effective_mode == GraphPaneMode::Tool
            && let Some(ref detail) = selected_detail
        {
            list_y += mode_h + 5 * s;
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
            let mut body_top = list_y + mode_h + 4 * s;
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
                true,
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

            let mut k_right = pane_x + pane_w;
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
                }
            }
            return;
        }

        list_y += mode_h + 4 * s;

        let scoped_params: Vec<&entelechy_graph::GraphParam> =
            if self.search_open && !self.search_query.trim().is_empty() {
                let q = self.search_query.trim().to_lowercase();
                let filtered: Vec<&entelechy_graph::GraphParam> = scoped_params
                    .iter()
                    .copied()
                    .filter(|p| contains_ci(&p.name, &q) || contains_ci(&p.ty.to_string(), &q))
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

        let total = rows.len();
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
        let row_h = 24 * s;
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

        let now = clock_now();
        let mut y = list_y;
        for row in &rows[start..end] {
            let (
                node_opt,
                name,
                ty_str,
                default_val,
                val_owned,
                is_overridden,
                is_ai_flash,
                can_edit,
            ) = match row {
                ParamRow::Scene(param) => {
                    let val = overrides.get(&param.name).unwrap_or(&param.default).clone();
                    let is_ov = overrides.contains_key(&param.name);
                    let is_ai = now.is_some_and(|now| {
                        self.param_ai_touch
                            .get(&param.name)
                            .is_some_and(|at| now.since(*at) < AI_TOUCH_FLASH)
                    });
                    (
                        None,
                        param.name.as_str(),
                        param.ty.to_string(),
                        &param.default,
                        val,
                        is_ov,
                        is_ai,
                        true,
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
                        .filter(|d| d.node.as_deref() == Some(*node_id) && d.name == entry.name)
                        .map(|d| d.current_value.clone())
                        .unwrap_or_else(|| entry.value.clone());
                    (
                        Some(*node_id),
                        entry.name.as_str(),
                        entry.ty.clone(),
                        &entry.default,
                        live_val,
                        entry.is_overridden,
                        false,
                        *can_edit,
                    )
                }
            };
            let val = &val_owned;

            let row_body_h = row_h.saturating_sub(2 * s);
            let row_rect = Rect {
                x: ox + pane_x,
                y: oy + y,
                w: card_w,
                h: row_body_h,
            };
            let is_editing = self
                .param_edit
                .as_ref()
                .is_some_and(|e| e.node.as_deref() == node_opt && e.name == name);
            let is_scrubbing = self
                .scrub
                .as_ref()
                .is_some_and(|d| d.node.as_deref() == node_opt && d.name == name);
            let row_hovered = self
                .hover_pos
                .is_some_and(|(hx, hy)| row_rect.contains(hx, hy));

            // Borderless floating row: zero card brick at rest; soft translucent
            // mist blooms only on hover, active scrub/edit, or AI resonance.
            if is_scrubbing || is_editing {
                blend_rect_argb(
                    panel,
                    pane_x,
                    y,
                    card_w,
                    row_body_h,
                    crate::theme::scale_alpha_f32(pal.row_sel_bg, self.mist_alpha(0.32, 0.64)),
                );
            } else if is_ai_flash {
                blend_rect_argb(
                    panel,
                    pane_x,
                    y,
                    card_w,
                    row_body_h,
                    crate::theme::scale_alpha_f32(pal.ok_bg, self.mist_alpha(0.24, 0.52)),
                );
            } else if row_hovered {
                blend_rect_argb(
                    panel,
                    pane_x,
                    y,
                    card_w,
                    row_body_h,
                    crate::theme::scale_alpha_f32(pal.row_hover_bg, self.mist_alpha(0.22, 0.48)),
                );
            }
            draw_tapered_h(
                panel,
                pane_x + 4 * s,
                y + row_body_h,
                card_w.saturating_sub(8 * s),
                s,
                crate::theme::scale_alpha(pal.muted, 1, 14),
            );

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

            let name_x = pane_x + 5 * s;
            let line1_y = y + 2 * s;
            let mut right_edge = pane_x + card_w - 3 * s;
            if let Some(nid) = node_opt {
                if can_edit {
                    let pw = 11 * s;
                    let px = right_edge.saturating_sub(pw);
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        px,
                        y + s,
                        pw,
                        10 * s,
                        StudioIcon::Promote,
                        s,
                        false,
                        HitTarget::NodeParamPromote {
                            node: nid.to_owned(),
                            name: name.to_owned(),
                            ty: ty_str.clone(),
                        },
                    );
                    right_edge = px.saturating_sub(2 * s);
                    if is_overridden {
                        let rw = 11 * s;
                        let rx = right_edge.saturating_sub(rw);
                        self.draw_icon_button(
                            panel,
                            ox,
                            oy,
                            rx,
                            y + s,
                            rw,
                            10 * s,
                            StudioIcon::Reset,
                            s,
                            false,
                            HitTarget::NodeParamReset {
                                node: nid.to_owned(),
                                name: name.to_owned(),
                            },
                        );
                        right_edge = rx.saturating_sub(3 * s);
                    }
                }
            } else if is_overridden {
                let rw = 11 * s;
                let rx = right_edge.saturating_sub(rw);
                self.draw_icon_button(
                    panel,
                    ox,
                    oy,
                    rx,
                    y + s,
                    rw,
                    10 * s,
                    StudioIcon::Reset,
                    s,
                    false,
                    HitTarget::ParamReset(name.to_owned()),
                );
                right_edge = rx.saturating_sub(3 * s);
            }

            if let Some(swatch_rgb) = vec_color_swatch(val) {
                let sw = 10 * s;
                let sx = right_edge.saturating_sub(sw);
                hud::fill_rect_argb(panel, sx, line1_y, sw, 6 * s, 0xFF00_0000 | swatch_rgb);
                hud::stroke_rect_argb(panel, sx, line1_y, sw, 6 * s, s, 0x55FF_FFFF);
                right_edge = sx.saturating_sub(4 * s);
            }

            let scalar_readout: Option<String> = if is_editing {
                None
            } else {
                match val {
                    Value::Float(f) => Some(format_float(*f)),
                    Value::Double(d) => Some(format_float(*d as f32)),
                    Value::Int(i) => Some(format!("{i}")),
                    _ => None,
                }
            };

            let mut scalar_val_rect: Option<Rect> = None;
            if let Some(ref readout) = scalar_readout {
                let val_chars = readout.chars().count();
                let val_w = ((val_chars as u32) * char_w).min(card_w / 2);
                let val_x = right_edge.saturating_sub(val_w);
                let val_ink = if is_ai_flash {
                    pal.ok
                } else if is_scrubbing || is_overridden {
                    pal.accent
                } else {
                    pal.ivory
                };
                hud::draw_text_argb(
                    panel,
                    readout,
                    val_x,
                    line1_y,
                    s,
                    (val_w / char_w).max(1) as usize,
                    val_ink,
                );
                if can_edit {
                    scalar_val_rect = Some(Rect {
                        x: ox + val_x.saturating_sub(2 * s),
                        y: oy + y,
                        w: val_w + 4 * s,
                        h: 10 * s,
                    });
                }
                right_edge = val_x.saturating_sub(4 * s);

                let name_cols = (right_edge.saturating_sub(name_x) / char_w).max(4) as usize;
                let name_ink = if is_ai_flash {
                    pal.ok
                } else if is_overridden {
                    pal.accent
                } else if row_hovered || is_scrubbing || node_opt.is_none() {
                    pal.ivory
                } else {
                    pal.text
                };
                hud::draw_text_argb(panel, name, name_x, line1_y, s, name_cols, name_ink);

                // Quiet inline type whisper right beside name when generous width allows.
                let drawn_name_w = (name.chars().count().min(name_cols) as u32) * char_w;
                let ty_x = name_x + drawn_name_w + 5 * s;
                let ty_w = (ty_str.len() as u32) * char_w;
                if ty_x + ty_w + 2 * s <= right_edge {
                    hud::draw_text_argb(
                        panel,
                        &ty_str,
                        ty_x,
                        line1_y,
                        s,
                        ty_str.len(),
                        crate::theme::scale_alpha(pal.muted, 3, 4),
                    );
                }
            } else {
                let ty_w = (ty_str.len() as u32 * cell_w * s).min(64 * s);
                let ty_x = right_edge.saturating_sub(ty_w);
                hud::draw_text_argb(
                    panel,
                    &ty_str,
                    ty_x,
                    line1_y,
                    s,
                    ty_str.len(),
                    crate::theme::scale_alpha(pal.muted, 3, 4),
                );

                let name_cols = (ty_x.saturating_sub(name_x + 4 * s) / char_w).max(4) as usize;
                let name_ink = if is_ai_flash {
                    pal.ok
                } else if is_overridden {
                    pal.accent
                } else if row_hovered || is_editing || node_opt.is_none() {
                    pal.ivory
                } else {
                    pal.text
                };
                hud::draw_text_argb(panel, name, name_x, line1_y, s, name_cols, name_ink);
            }

            let ctrl_y = y + 11 * s;
            let ctrl_h = 10 * s;
            let ctrl_w = card_w.saturating_sub(8 * s);

            if let Some(edit) = &self.param_edit
                && edit.node.as_deref() == node_opt
                && edit.name == name
            {
                let edit_rect = Rect {
                    x: ox + name_x,
                    y: oy + ctrl_y,
                    w: ctrl_w,
                    h: ctrl_h,
                };
                blend_rect_argb(
                    panel,
                    name_x,
                    ctrl_y,
                    ctrl_w,
                    ctrl_h,
                    crate::theme::scale_alpha_f32(pal.input_bg, self.mist_alpha(0.38, 0.80)),
                );
                draw_tapered_h(
                    panel,
                    name_x,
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
                let cols = (ctrl_w.saturating_sub(6 * s) / char_w).max(4) as usize;
                hud::draw_text_argb(
                    panel,
                    &shown,
                    name_x + 3 * s,
                    ctrl_y + s,
                    s,
                    cols,
                    pal.ivory,
                );
                let caret_col = (label_prefix.len() + edit.cursor).min(cols);
                let caret_x = name_x + 3 * s + caret_col as u32 * char_w;
                if caret_x + 2 * s < name_x + ctrl_w {
                    hud::fill_rect_argb(panel, caret_x, ctrl_y + s, 2 * s, 8 * s, pal.accent);
                }
                self.layout.hits.push((edit_rect, HitTarget::ParamEditBox));
            } else {
                match val {
                    Value::Bool(b) => {
                        let pill_w = 50 * s;
                        let rect = Rect {
                            x: ox + name_x,
                            y: oy + ctrl_y,
                            w: pill_w,
                            h: ctrl_h,
                        };
                        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                        let sw_w = 18 * s;
                        let sw_h = 8 * s;
                        let sw_y = ctrl_y + s;
                        let track_col = if *b {
                            crate::theme::scale_alpha(pal.ok, if hovered { 2 } else { 1 }, 3)
                        } else {
                            crate::theme::scale_alpha_f32(
                                pal.track_bg,
                                self.mist_alpha(
                                    if hovered { 0.34 } else { 0.22 },
                                    if hovered { 0.68 } else { 0.52 },
                                ),
                            )
                        };
                        blend_rect_argb(panel, name_x, sw_y, sw_w, sw_h, track_col);
                        draw_tapered_h(
                            panel,
                            name_x,
                            sw_y + sw_h.saturating_sub(s),
                            sw_w,
                            s,
                            if *b {
                                crate::theme::scale_alpha(pal.ok, 3, 4)
                            } else if hovered {
                                crate::theme::scale_alpha(pal.accent, 1, 2)
                            } else {
                                0x24FF_FFFF
                            },
                        );
                        let knob = 6 * s;
                        let kx = if *b {
                            name_x + sw_w.saturating_sub(knob + s)
                        } else {
                            name_x + s
                        };
                        let knob_col = if *b {
                            pal.ok
                        } else if hovered {
                            pal.ivory
                        } else {
                            pal.muted
                        };
                        blend_rect_argb(panel, kx, sw_y + s, knob, knob, knob_col);

                        let ink = if *b {
                            pal.ok
                        } else if hovered {
                            pal.ivory
                        } else {
                            pal.muted
                        };
                        let lbl = if *b { "true" } else { "false" };
                        hud::draw_text_argb(
                            panel,
                            lbl,
                            name_x + sw_w + 5 * s,
                            ctrl_y + s,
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
                        self.render_scalar_scrub(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            node_opt,
                            name,
                            scalar_fill_ratio(*f as f64, default_val),
                            is_ai_flash,
                            is_overridden,
                            row_hovered,
                            can_edit,
                            scalar_val_rect,
                            s,
                        );
                    }
                    Value::Double(d) => {
                        self.render_scalar_scrub(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            node_opt,
                            name,
                            scalar_fill_ratio(*d, default_val),
                            is_ai_flash,
                            is_overridden,
                            row_hovered,
                            can_edit,
                            scalar_val_rect,
                            s,
                        );
                    }
                    Value::Int(i) => {
                        self.render_scalar_scrub(
                            panel,
                            ox,
                            oy,
                            name_x,
                            ctrl_y,
                            ctrl_w,
                            ctrl_h,
                            node_opt,
                            name,
                            scalar_fill_ratio(*i as f64, default_val),
                            is_ai_flash,
                            is_overridden,
                            row_hovered,
                            can_edit,
                            scalar_val_rect,
                            s,
                        );
                    }
                    Value::Vec2(v) => {
                        self.render_vec_chips(
                            panel,
                            ox,
                            oy,
                            name_x,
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
                            name_x,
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
                            name_x,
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
                    Value::IVec2(v) => {
                        self.render_vec_chips(
                            panel,
                            ox,
                            oy,
                            name_x,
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
                            name_x,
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
                            name_x,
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
                    other => {
                        let shown = format!("{other}");
                        let cols = (ctrl_w / char_w).max(6) as usize;
                        hud::draw_text_argb(panel, &shown, name_x, ctrl_y + s, s, cols, pal.text);
                    }
                }
            }
            y += row_h;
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

    #[allow(clippy::too_many_arguments)]
    fn render_scalar_scrub(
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
        ratio: f32,
        ai_flash: bool,
        overridden: bool,
        row_hovered: bool,
        can_edit: bool,
        val_hit_rect: Option<Rect>,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let active = self
            .scrub
            .as_ref()
            .is_some_and(|d| d.node.as_deref() == node && d.name == name && d.component.is_none());
        let track_hovered = active
            || self.hover_pos.is_some_and(|(hx, hy)| {
                rect.contains(hx, hy) || val_hit_rect.is_some_and(|vr| vr.contains(hx, hy))
            });
        let hot = track_hovered && can_edit;

        // Luminous hairline rail matching the top header opacity slider —
        // zero opaque rectangular track brick and zero alpha overwrite bugs.
        let rail_h = if hot || active { 3 * s } else { 2 * s };
        let track_y = y + h.saturating_sub(rail_h) / 2;
        let rail_col = if hot || active {
            0x4AFF_FFFF
        } else if row_hovered {
            0x38FF_FFFF
        } else {
            0x28FF_FFFF
        };
        draw_tapered_h(panel, x, track_y, w, rail_h, rail_col);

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
        if fill_w > 0 {
            if active || hot || ai_flash {
                blend_rect_argb(
                    panel,
                    x,
                    track_y.saturating_sub(s),
                    fill_w,
                    rail_h + 2 * s,
                    crate::theme::scale_alpha_f32(filament_col, if active { 0.24 } else { 0.16 }),
                );
            }
            blend_rect_argb(panel, x, track_y, fill_w, rail_h, filament_col);
        }

        // Tactile luminous vertical pip parked cleanly on the rail.
        let pip_w = 2 * s;
        let pip_h = if active {
            8 * s
        } else if hot {
            7 * s
        } else if row_hovered {
            6 * s
        } else {
            5 * s
        };
        let pip_x = x + fill_w
            .saturating_sub(pip_w / 2)
            .min(w.saturating_sub(pip_w));
        let pip_y = y + h.saturating_sub(pip_h) / 2;
        let pip_col = if ai_flash {
            pal.track_fill_ai
        } else if active || hot {
            pal.ivory
        } else if overridden || row_hovered {
            pal.accent
        } else {
            crate::theme::scale_alpha(pal.ivory, 3, 4)
        };
        blend_rect_argb(panel, pip_x, pip_y, pip_w, pip_h, pip_col);

        if can_edit {
            let make_target = || match node {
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
            self.layout.hits.push((rect, make_target()));
            if let Some(vr) = val_hit_rect {
                self.layout.hits.push((vr, make_target()));
            }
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
        let gap = 3 * s;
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
                Some(crate::theme::scale_alpha_f32(
                    pal.row_sel_bg,
                    self.mist_alpha(0.38, 0.72),
                ))
            } else if hovered && can_edit {
                Some(crate::theme::scale_alpha_f32(
                    pal.row_hover_bg,
                    self.mist_alpha(0.28, 0.56),
                ))
            } else {
                let rest_a = self.mist_alpha(0.08, 0.30);
                (rest_a > 0.02).then(|| crate::theme::scale_alpha_f32(pal.track_bg, rest_a))
            };
            if let Some(fill) = chip_bg {
                blend_rect_argb(panel, cx, y, chip_w, h, fill);
            }
            let glow = if active {
                pal.accent
            } else if ai_flash {
                pal.ok
            } else if hovered && can_edit {
                crate::theme::scale_alpha(pal.accent, 3, 4)
            } else {
                crate::theme::scale_alpha(axis_col, 2, 5)
            };
            draw_tapered_h(panel, cx, y + h.saturating_sub(s), chip_w, s, glow);

            let prefix = format!("{}:", component_label(idx));
            let ty = y + s;
            let val_ink = if active { pal.accent } else { pal.ivory };
            if chip_w >= 4 * char_w + 4 * s {
                hud::draw_text_argb(panel, &prefix, cx + 2 * s, ty, s, 2, axis_col);
                let vx = cx + 2 * s + 2 * char_w;
                let vcols = (cx + chip_w)
                    .saturating_sub(vx + 2 * s)
                    .checked_div(char_w)
                    .unwrap_or(1)
                    .max(1) as usize;
                hud::draw_text_argb(panel, val_str, vx, ty, s, vcols, val_ink);
            } else {
                let label = format!("{prefix}{val_str}");
                let cols = (chip_w.saturating_sub(4 * s) / char_w).max(3) as usize;
                hud::draw_text_argb(panel, &label, cx + 2 * s, ty, s, cols, val_ink);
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

        self.graph.set_search_query(&query);
        let matches = self.graph.search_matches(session, &query);
        if matches.is_empty() {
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
