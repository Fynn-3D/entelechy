//! `DEBUG` tab rendering: upgraded F10 telemetry, clickable GPU node hotspot
//! bars, Host/GPU VRAM map, and direct F6 Preview picker.

use entelechy_session::Session;
use entelechy_stage::hud;

use super::code_view::contains_ci;
use super::helpers::fmt_bytes;
use super::icons::{StudioIcon, draw_icon};
use super::render::{blend_rect_argb, draw_tapered_v};
use super::{
    CollapsedEdgeSide, HitTarget, Inspector, InspectorFrameInfo, PaneCollapse, Rect, ScrollKind,
    SplitterKind,
};

impl Inspector {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_debug_tab(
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
        let char_w = cell_w * s;
        let pad_x = 10 * s;
        let full_w = width.saturating_sub(pad_x * 2);
        let wide = width >= 560 * s;
        let col_gap = 12 * s;
        let edge_t = 8 * s;
        let edge_gap = 2 * s;
        let body_top = body_y + 5 * s;
        let avail_h = body_h.saturating_sub(10 * s);
        let (show_left, left_x, left_w, show_right, right_x, right_w) = if wide {
            match self.debug_collapse {
                PaneCollapse::First => {
                    self.draw_collapsed_pane_edge(
                        panel,
                        ox,
                        oy,
                        pad_x,
                        body_top,
                        edge_t,
                        avail_h,
                        CollapsedEdgeSide::Left,
                        false,
                        HitTarget::SplitterFold {
                            kind: SplitterKind::Debug,
                            side: PaneCollapse::None,
                        },
                        s,
                    );
                    let rx = pad_x + edge_t + edge_gap;
                    let rw = full_w.saturating_sub(edge_t + edge_gap);
                    (false, pad_x, 0, true, rx, rw)
                }
                PaneCollapse::Second => {
                    let lw = full_w.saturating_sub(edge_t + edge_gap).max(120 * s);
                    self.draw_collapsed_pane_edge(
                        panel,
                        ox,
                        oy,
                        pad_x + lw + edge_gap,
                        body_top,
                        edge_t,
                        avail_h,
                        CollapsedEdgeSide::Right,
                        info.preview_node.is_some(),
                        HitTarget::SplitterFold {
                            kind: SplitterKind::Debug,
                            side: PaneCollapse::None,
                        },
                        s,
                    );
                    (true, pad_x, lw, false, pad_x, 0)
                }
                PaneCollapse::None => {
                    let usable = full_w.saturating_sub(col_gap);
                    self.layout.split_span = usable;
                    let min_l = 180 * s;
                    let max_l = usable.saturating_sub(150 * s).max(min_l);
                    let lw = ((usable as f32 * self.debug_split_ratio).round() as u32)
                        .clamp(min_l, max_l);
                    self.draw_pane_splitter(
                        panel,
                        ox,
                        oy,
                        pad_x + lw,
                        body_top,
                        col_gap,
                        avail_h,
                        true,
                        SplitterKind::Debug,
                        s,
                    );
                    (
                        true,
                        pad_x,
                        lw,
                        true,
                        pad_x + lw + col_gap,
                        full_w.saturating_sub(lw + col_gap),
                    )
                }
            }
        } else {
            (true, pad_x, full_w, true, pad_x, full_w)
        };
        let left_cols = (left_w / char_w).max(12) as usize;
        let body_bottom = body_y.saturating_add(body_h);
        let mut y = body_top;

        if show_left {
            // 1. Telemetry summary card (full upgraded F10: FPS/GPU, clock/tick,
            //    CPU/Wait/Present, window/output/downloads, scheduler ran/reused/fused,
            //    Host/GPU memory budget & audio clock).
            let card1_h = 68 * s;
            blend_rect_argb(
                panel,
                left_x,
                y,
                left_w,
                card1_h,
                crate::theme::scale_alpha(pal.card_bg, 2, 5),
            );

            let st = &info.stats;
            let fr = &st.frame;
            let inner_x = left_x + 6 * s;
            let inner_right = left_x + left_w.saturating_sub(6 * s);

            // Row 1: FPS + GPU ms (left) | scene clock `t` + paused state (right)
            let row1_y = y + 4 * s;
            let clock_tag = if info.paused {
                format!("t {:.1}s paused", fr.scene_time_s)
            } else {
                format!("t {:.1}s", fr.scene_time_s)
            };
            let clock_w = clock_tag.len() as u32 * char_w;
            let clock_x = inner_right.saturating_sub(clock_w);
            hud::draw_text_argb(
                panel,
                &clock_tag,
                clock_x,
                row1_y,
                s,
                clock_tag.len(),
                if info.paused {
                    pal.accent
                } else {
                    pal.secondary
                },
            );
            let fps_str = if info.resting {
                "idle (power-save)".to_owned()
            } else if st.fps >= 1.0 {
                format!("{:.0} fps ({:.1}ms)", st.fps, st.interval_ms)
            } else if let Some(ms) = info.frame_ms {
                format!("frame {:.1}ms", ms)
            } else {
                "resting 0 hz".to_owned()
            };
            let gpu_str = st
                .gpu_ms
                .map(|g| format!("gpu {:.2}ms", g))
                .unwrap_or_else(|| format!("{} clocked", info.backend));
            let row1_cols = (clock_x.saturating_sub(inner_x + 4 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(
                panel,
                &format!("{fps_str} · {gpu_str}"),
                inner_x,
                row1_y,
                s,
                row1_cols,
                pal.accent,
            );

            // Row 2: CPU / Wait / Present timings (left) | evaluated tick counter (right)
            let row2_y = y + 16 * s;
            let tick_tag = format!("tick {}", fr.frame_count);
            let tick_w = tick_tag.len() as u32 * char_w;
            let tick_x = inner_right.saturating_sub(tick_w);
            hud::draw_text_argb(
                panel,
                &tick_tag,
                tick_x,
                row2_y,
                s,
                tick_tag.len(),
                pal.ivory,
            );
            let timing_row = format!(
                "cpu {:.2} · wait {:.2} · pres {:.1}ms",
                st.cpu_ms, st.wait_ms, st.present_ms
            );
            let row2_cols = (tick_x.saturating_sub(inner_x + 4 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(panel, &timing_row, inner_x, row2_y, s, row2_cols, pal.text);

            // Row 3: Viewport `win` + rendered `out` resolution (left) | readbacks `dl` + path (right)
            let row3_y = y + 28 * s;
            let path_short = if fr.present_path.contains("device") {
                "dev"
            } else if fr.present_path.contains("blit") {
                "blit"
            } else if fr.present_path.contains("maximized") {
                "max"
            } else {
                info.backend.as_str()
            };
            let dl_tag = format!("dl {} · {path_short}", fr.downloads);
            let dl_w = dl_tag.len() as u32 * char_w;
            let dl_x = inner_right.saturating_sub(dl_w);
            hud::draw_text_argb(
                panel,
                &dl_tag,
                dl_x,
                row3_y,
                s,
                dl_tag.len(),
                if fr.downloads > 0 { pal.err } else { pal.muted },
            );
            let res_row = if fr.window_size.0 > 0 && fr.output_size.0 > 0 {
                format!(
                    "win {}x{} x{} · out {}x{}",
                    fr.window_size.0,
                    fr.window_size.1,
                    fr.window_scale.max(1),
                    fr.output_size.0,
                    fr.output_size.1
                )
            } else if fr.window_size.0 > 0 {
                format!(
                    "win {}x{} x{}",
                    fr.window_size.0,
                    fr.window_size.1,
                    fr.window_scale.max(1)
                )
            } else {
                format!("backend {}", info.backend)
            };
            let row3_cols = (dl_x.saturating_sub(inner_x + 4 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(panel, &res_row, inner_x, row3_y, s, row3_cols, pal.ivory);

            // Row 4: Graph scheduler stats (ran / reused / fused / async) + offloaded backend
            let row4_y = y + 40 * s;
            let off_tag = if fr.routed_count > 0 {
                format!(
                    "off {} {} ({})",
                    fr.routed_count,
                    fr.routed_backend,
                    fmt_bytes(fr.routed_bytes)
                )
            } else {
                String::new()
            };
            let row4_limit = if !off_tag.is_empty() {
                let ow = off_tag.len() as u32 * char_w;
                let ox_r = inner_right.saturating_sub(ow);
                hud::draw_text_argb(panel, &off_tag, ox_r, row4_y, s, off_tag.len(), pal.accent);
                ox_r.saturating_sub(inner_x + 4 * s)
            } else {
                inner_right.saturating_sub(inner_x)
            };
            let async_tag = if fr.async_pending > 0 {
                format!(" · async {}", fr.async_pending)
            } else {
                String::new()
            };
            let sched_row = format!(
                "ran {} · reuse {} · fuse {}{async_tag}",
                fr.ran_nodes, fr.reused_nodes, fr.fused_nodes
            );
            hud::draw_text_argb(
                panel,
                &sched_row,
                inner_x,
                row4_y,
                s,
                (row4_limit / char_w).max(6) as usize,
                pal.text,
            );

            // Row 5: Host/GPU VRAM, budget %, field/node census, eviction & audio state
            let row5_y = y + 52 * s;
            let mem = session.memory_map();
            let nodes_n = session.graph().map(|g| g.nodes.len()).unwrap_or(0);
            let pct_tag = (fr.mem_used_bytes * 100)
                .checked_div(fr.mem_budget_bytes)
                .map(|pct| format!(" ({pct}%)"))
                .unwrap_or_default();
            let evict_tag = if fr.let_go > 0 {
                format!(" · letgo {}", fr.let_go)
            } else {
                String::new()
            };
            let snd_tag = if fr.sound_desc.is_some() {
                " · snd"
            } else {
                ""
            };
            let stage_tag = if info.stage_worlds > 1 {
                let br = if info.stage_branch.is_empty() {
                    "main"
                } else {
                    info.stage_branch.as_str()
                };
                format!(" · {br}({}w)", info.stage_worlds)
            } else {
                String::new()
            };
            let mem_row = format!(
                "host {}{pct_tag} · gpu {} · {}f · {}n{evict_tag}{snd_tag}{stage_tag}",
                fmt_bytes(mem.census.host),
                fmt_bytes(mem.census.device),
                mem.census.fields,
                nodes_n
            );
            hud::draw_text_argb(
                panel,
                &mem_row,
                inner_x,
                row5_y,
                s,
                left_cols.saturating_sub(2),
                if fr.let_go > 0 { pal.err } else { pal.muted },
            );
            y += card1_h + 5 * s;

            // 2. GPU Node Hotspots (visual accent heat bars).
            draw_icon(panel, left_x, y, s, pal.accent, StudioIcon::Bolt);
            hud::draw_text_argb(
                panel,
                "gpu hotspots",
                left_x + 10 * s,
                y,
                s,
                left_cols.saturating_sub(2),
                pal.accent,
            );
            if st.between_ms >= 0.01 {
                let bw = format!("gap {:.2}ms", st.between_ms);
                let bx = left_x + left_w.saturating_sub(bw.len() as u32 * char_w);
                hud::draw_text_argb(panel, &bw, bx, y, s, bw.len(), pal.muted);
            }
            y += 11 * s;

            let max_hot = 6usize;
            if st.busiest_nodes.is_empty() {
                hud::draw_text_argb(
                    panel,
                    "collecting gpu timestamps...",
                    left_x + 4 * s,
                    y,
                    s,
                    left_cols.saturating_sub(1),
                    pal.muted,
                );
                y += 13 * s;
            } else {
                let total_gpu = st.gpu_ms.filter(|g| *g > 0.001).unwrap_or_else(|| {
                    st.busiest_nodes
                        .iter()
                        .map(|(_, ms)| *ms)
                        .sum::<f64>()
                        .max(0.001)
                });
                let peak = st
                    .busiest_nodes
                    .first()
                    .map(|(_, ms)| *ms)
                    .unwrap_or(1.0)
                    .max(0.001);
                let row_h = 12 * s;
                for (name, ms) in st.busiest_nodes.iter().take(max_hot) {
                    if y + row_h > body_bottom {
                        break;
                    }
                    let rect = Rect {
                        x: ox + left_x,
                        y: oy + y,
                        w: left_w,
                        h: row_h.saturating_sub(s),
                    };
                    let is_pv = info.preview_node.as_deref() == Some(name.as_str());
                    let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                    let bg = if is_pv {
                        crate::theme::scale_alpha(pal.row_sel_bg, 5, 6)
                    } else if hovered {
                        crate::theme::scale_alpha(pal.row_hover_bg, 3, 4)
                    } else {
                        crate::theme::scale_alpha(pal.card_bg, 1, 3)
                    };
                    blend_rect_argb(panel, left_x, y, left_w, row_h.saturating_sub(s), bg);
                    let frac = (*ms / peak).clamp(0.0, 1.0) as f32;
                    let bar_w = ((left_w as f32) * frac) as u32;
                    if bar_w > 0 {
                        blend_rect_argb(
                            panel,
                            left_x,
                            y,
                            bar_w,
                            row_h.saturating_sub(s),
                            crate::theme::scale_alpha(
                                if is_pv {
                                    pal.heat_bar_active
                                } else {
                                    pal.heat_bar
                                },
                                3,
                                4,
                            ),
                        );
                    }
                    if is_pv {
                        draw_tapered_v(
                            panel,
                            left_x,
                            y,
                            2 * s,
                            row_h.saturating_sub(s),
                            pal.accent,
                        );
                    }
                    let pct = (*ms / total_gpu * 100.0).clamp(0.0, 100.0);
                    let right = format!("{ms:.2}ms {pct:.0}%");
                    let rx = left_x + left_w.saturating_sub(right.len() as u32 * char_w + 4 * s);
                    hud::draw_text_argb(panel, &right, rx, y + 2 * s, s, right.len(), pal.ivory);
                    let ncols = (rx.saturating_sub(left_x + 8 * s) / char_w).max(4) as usize;
                    hud::draw_text_argb(
                        panel,
                        name,
                        left_x + 5 * s,
                        y + 2 * s,
                        s,
                        ncols,
                        if is_pv {
                            pal.accent
                        } else if hovered {
                            pal.ivory
                        } else {
                            pal.text
                        },
                    );
                    let click_target = if is_pv { None } else { Some(name.clone()) };
                    self.layout
                        .hits
                        .push((rect, HitTarget::SelectPreviewNode(click_target)));
                    y += row_h;
                }
                let top_wait = st.wait_nodes.first().filter(|(_, ms)| *ms >= 0.05);
                if (top_wait.is_some() || st.wait_after_ms >= 0.05) && y + 11 * s <= body_bottom {
                    let wtxt = match top_wait {
                        Some((w_node, w_ms)) if st.wait_after_ms >= 0.05 => {
                            format!("wait: {w_node} {w_ms:.2}ms · end {:.2}ms", st.wait_after_ms)
                        }
                        Some((w_node, w_ms)) => format!("wait bottleneck: {w_node} {w_ms:.2}ms"),
                        None => format!("wait frame end: {:.2}ms", st.wait_after_ms),
                    };
                    hud::draw_text_argb(panel, &wtxt, left_x + 2 * s, y + s, s, left_cols, pal.err);
                    y += 11 * s;
                }
            }
        }
        if !show_right {
            self.layout.debug_preview_count = 0;
            self.layout.visible_debug_nodes = 0;
            return;
        }
        let mut py = if wide { body_y + 5 * s } else { y + 6 * s };

        // 3. Direct Graph Node Preview Picker (side column when wide, stacked when narrow).
        if py + 20 * s > body_bottom {
            return;
        }
        let mut all_nodes: Vec<(Option<String>, String, entelechy_stage::PreviewKind)> = vec![(
            None,
            "output (final)".to_owned(),
            entelechy_stage::PreviewKind::Image,
        )];
        let mut img_nodes = 0usize;
        let mut total_nodes = 0usize;
        if let Some(graph) = session.graph() {
            total_nodes = graph.nodes.len();
            for node in &graph.nodes {
                let (_, kind) = entelechy_stage::preview_port_and_kind(session, &node.id);
                if kind == entelechy_stage::PreviewKind::Image {
                    img_nodes += 1;
                }
                let id = node.id.to_string();
                all_nodes.push((Some(id.clone()), id, kind));
            }
        }
        let items: Vec<(Option<String>, String, entelechy_stage::PreviewKind)> =
            if self.debug_preview_images_only {
                all_nodes
                    .into_iter()
                    .filter(|(target, _, kind)| {
                        target.is_none()
                            || *kind == entelechy_stage::PreviewKind::Image
                            || info.preview_node.as_deref() == target.as_deref()
                    })
                    .collect()
            } else {
                all_nodes
            };
        let items: Vec<(Option<String>, String, entelechy_stage::PreviewKind)> =
            if self.search_open && !self.search_query.trim().is_empty() {
                let q = self.search_query.trim().to_lowercase();
                let filtered: Vec<_> = items
                    .into_iter()
                    .filter(|(_, label, _)| contains_ci(label, &q))
                    .collect();
                self.layout.search_total = filtered.len();
                self.layout.search_current = usize::from(!filtered.is_empty());
                filtered
            } else {
                items
            };

        let filter_lbl = if self.debug_preview_images_only {
            format!("img:{img_nodes}")
        } else {
            format!("all:{total_nodes}")
        };
        let filter_w = (filter_lbl.len() as u32 * cell_w + 17) * s;
        let filter_x = right_x + right_w.saturating_sub(filter_w);
        self.draw_icon_label_button(
            panel,
            ox,
            oy,
            filter_x,
            py.saturating_sub(s),
            filter_w,
            11 * s,
            StudioIcon::DocAsset,
            Some(&filter_lbl),
            s,
            self.debug_preview_images_only,
            HitTarget::TogglePreviewFilter,
        );
        let cur_pv = info.preview_node.as_deref().unwrap_or("output");
        draw_icon(panel, right_x, py + s, s, pal.accent, StudioIcon::Preview);
        let hdr_cols = (filter_x.saturating_sub(right_x + 14 * s) / char_w).max(6) as usize;
        hud::draw_text_argb(
            panel,
            &format!("preview · {cur_pv}"),
            right_x + 10 * s,
            py + s,
            s,
            hdr_cols,
            pal.accent,
        );
        py += 13 * s;

        let row_h = 13 * s;
        let list_y = py;
        let list_h = body_bottom.saturating_sub(list_y + 2 * s);
        let visible = (list_h / row_h).max(1) as usize;
        self.layout.visible_debug_nodes = visible;
        self.layout.debug_preview_count = items.len();
        let has_sb = items.len() > visible;
        let row_w = if has_sb {
            right_w.saturating_sub(7 * s)
        } else {
            right_w
        };
        let start = self
            .debug_preview_scroll
            .min(items.len().saturating_sub(visible));
        if has_sb {
            self.draw_scrollbar(
                panel,
                ox,
                oy,
                right_x + right_w.saturating_sub(4 * s),
                list_y,
                list_h,
                items.len(),
                visible,
                start,
                false,
                ScrollKind::DebugNodes,
                s,
            );
        }
        let end = (start + visible).min(items.len());
        for (target_opt, label, kind) in &items[start..end] {
            let rect = Rect {
                x: ox + right_x,
                y: oy + py,
                w: row_w,
                h: row_h.saturating_sub(s),
            };
            let active = info.preview_node.as_deref() == target_opt.as_deref();
            let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
            let bg = if active {
                crate::theme::scale_alpha(pal.row_sel_bg, 5, 6)
            } else if hovered {
                crate::theme::scale_alpha(pal.row_hover_bg, 3, 4)
            } else {
                crate::theme::scale_alpha(pal.card_bg, 1, 3)
            };
            blend_rect_argb(panel, right_x, py, row_w, row_h.saturating_sub(s), bg);
            if active {
                draw_tapered_v(
                    panel,
                    right_x,
                    py,
                    2 * s,
                    row_h.saturating_sub(s),
                    pal.accent,
                );
            }
            let tag = if target_opt.is_none() {
                "out"
            } else {
                kind.tag()
            };
            let tag_w = if tag.is_empty() {
                0
            } else {
                (tag.len() as u32) * char_w + 4 * s
            };
            let tag_ink = match kind {
                entelechy_stage::PreviewKind::Image => pal.ok,
                entelechy_stage::PreviewKind::Grid => pal.secondary,
                _ => pal.muted,
            };
            if !tag.is_empty() {
                let tx = right_x + row_w.saturating_sub(tag_w);
                hud::draw_text_argb(panel, tag, tx, py + 3 * s, s, tag.len(), tag_ink);
            }
            let (row_icon, row_icon_ink) = if target_opt.is_none() {
                (StudioIcon::Preview, pal.accent)
            } else {
                match kind {
                    entelechy_stage::PreviewKind::Image => (StudioIcon::DocAsset, pal.ok),
                    entelechy_stage::PreviewKind::Grid => (StudioIcon::DocField, pal.secondary),
                    entelechy_stage::PreviewKind::Volume => (StudioIcon::Groups, pal.node_output),
                    entelechy_stage::PreviewKind::Line => (StudioIcon::DocTable, pal.node_normal),
                    entelechy_stage::PreviewKind::Other => (StudioIcon::DocKernel, pal.muted),
                }
            };
            draw_icon(
                panel,
                right_x + 5 * s,
                py + row_h.saturating_sub(8 * s) / 2,
                s,
                row_icon_ink,
                row_icon,
            );
            let ink = if active {
                pal.accent
            } else if hovered || *kind == entelechy_stage::PreviewKind::Image {
                pal.ivory
            } else {
                pal.text
            };
            let lbl_cols = (row_w.saturating_sub(19 * s + tag_w) / char_w).max(4) as usize;
            hud::draw_text_argb(panel, label, right_x + 15 * s, py + 3 * s, s, lbl_cols, ink);
            self.layout
                .hits
                .push((rect, HitTarget::SelectPreviewNode(target_opt.clone())));
            py += row_h;
        }
    }
}
