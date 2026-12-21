//! `DEBUG` tab rendering: upgraded F10 telemetry, clickable GPU node hotspot
//! bars, Host/GPU VRAM map, and direct F6 Preview picker.

use entelechy_session::Session;
use entelechy_session::play::hud;

use super::helpers::fmt_bytes;
use super::{HitTarget, Inspector, InspectorFrameInfo, Rect, ScrollKind};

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
        let left_x = pad_x;
        let left_w = if wide {
            full_w.saturating_sub(col_gap) * 52 / 100
        } else {
            full_w
        };
        let right_x = if wide {
            left_x + left_w + col_gap
        } else {
            pad_x
        };
        let right_w = if wide {
            full_w.saturating_sub(left_w + col_gap)
        } else {
            full_w
        };
        let left_cols = (left_w / char_w).max(12) as usize;
        let body_bottom = body_y.saturating_add(body_h);
        let mut y = body_y + 5 * s;

        // 1. Telemetry summary card (Upgraded F10 frame + GPU/CPU/Wait + Memory).
        let card1_h = 46 * s;
        hud::fill_rect_argb(panel, left_x, y, left_w, card1_h, pal.card_bg);
        hud::stroke_rect_argb(panel, left_x, y, left_w, card1_h, s, pal.border_subtle);

        let st = &info.stats;
        let fps_str = if st.fps >= 1.0 {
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
        hud::draw_text_argb(
            panel,
            &format!("{fps_str} · {gpu_str}"),
            left_x + 6 * s,
            y + 5 * s,
            s,
            left_cols.saturating_sub(2),
            pal.accent,
        );

        let timing_row = format!(
            "cpu {:.2}ms · wait {:.2}ms · pres {:.1}ms",
            st.cpu_ms, st.wait_ms, st.present_ms
        );
        hud::draw_text_argb(
            panel,
            &timing_row,
            left_x + 6 * s,
            y + 18 * s,
            s,
            left_cols.saturating_sub(2),
            pal.text,
        );

        let mem = session.memory_map();
        let nodes_n = session.graph().map(|g| g.nodes.len()).unwrap_or(0);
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
            "host {} · gpu {} · {}f · {}n{stage_tag}",
            fmt_bytes(mem.census.host),
            fmt_bytes(mem.census.device),
            mem.census.fields,
            nodes_n
        );
        hud::draw_text_argb(
            panel,
            &mem_row,
            left_x + 6 * s,
            y + 31 * s,
            s,
            left_cols.saturating_sub(2),
            pal.muted,
        );
        y += card1_h + 6 * s;

        // 2. GPU Node Hotspots (visual accent heat bars).
        hud::draw_text_argb(panel, "gpu hotspots", left_x, y, s, left_cols, pal.accent);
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
                    pal.row_sel_bg
                } else if hovered {
                    pal.row_hover_bg
                } else {
                    pal.card_bg
                };
                hud::fill_rect_argb(panel, left_x, y, left_w, row_h.saturating_sub(s), bg);
                let frac = (*ms / peak).clamp(0.0, 1.0) as f32;
                let bar_w = ((left_w as f32) * frac) as u32;
                if bar_w > 0 {
                    hud::fill_rect_argb(
                        panel,
                        left_x,
                        y,
                        bar_w,
                        row_h.saturating_sub(s),
                        if is_pv {
                            pal.heat_bar_active
                        } else {
                            pal.heat_bar
                        },
                    );
                }
                if is_pv {
                    hud::fill_rect_argb(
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
            if let Some((w_node, w_ms)) = st.wait_nodes.first()
                && *w_ms >= 0.05
                && y + 11 * s <= body_bottom
            {
                let wtxt = format!("wait bottleneck: {w_node} {w_ms:.2}ms");
                hud::draw_text_argb(panel, &wtxt, left_x + 2 * s, y + s, s, left_cols, pal.err);
                y += 11 * s;
            }
        }
        let mut py = if wide { body_y + 5 * s } else { y + 6 * s };

        // 3. Direct Graph Node Preview Picker (side column when wide, stacked when narrow).
        if py + 20 * s > body_bottom {
            return;
        }
        let mut all_nodes: Vec<(Option<String>, String, entelechy_session::play::PreviewKind)> =
            vec![(
                None,
                "output (final)".to_owned(),
                entelechy_session::play::PreviewKind::Image,
            )];
        let mut img_nodes = 0usize;
        let mut total_nodes = 0usize;
        if let Some(graph) = session.graph() {
            total_nodes = graph.nodes.len();
            for node in &graph.nodes {
                let (_, kind) = entelechy_session::play::preview_port_and_kind(session, &node.id);
                if kind == entelechy_session::play::PreviewKind::Image {
                    img_nodes += 1;
                }
                let id = node.id.to_string();
                all_nodes.push((Some(id.clone()), id, kind));
            }
        }
        let items: Vec<(Option<String>, String, entelechy_session::play::PreviewKind)> =
            if self.debug_preview_images_only {
                all_nodes
                    .into_iter()
                    .filter(|(target, _, kind)| {
                        target.is_none()
                            || *kind == entelechy_session::play::PreviewKind::Image
                            || info.preview_node.as_deref() == target.as_deref()
                    })
                    .collect()
            } else {
                all_nodes
            };

        let filter_lbl = if self.debug_preview_images_only {
            format!("img:{img_nodes}")
        } else {
            format!("all:{total_nodes}")
        };
        let filter_w = (filter_lbl.len() as u32 * cell_w + 8) * s;
        let filter_x = right_x + right_w.saturating_sub(filter_w);
        self.draw_button(
            panel,
            ox,
            oy,
            filter_x,
            py.saturating_sub(s),
            filter_w,
            11 * s,
            &filter_lbl,
            s,
            self.debug_preview_images_only,
            HitTarget::TogglePreviewFilter,
        );
        let cur_pv = info.preview_node.as_deref().unwrap_or("output");
        let hdr_cols = (filter_x.saturating_sub(right_x + 4 * s) / char_w).max(6) as usize;
        hud::draw_text_argb(
            panel,
            &format!("preview · {cur_pv}"),
            right_x,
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
                pal.row_sel_bg
            } else if hovered {
                pal.row_hover_bg
            } else {
                pal.card_bg
            };
            hud::fill_rect_argb(panel, right_x, py, row_w, row_h.saturating_sub(s), bg);
            if active {
                hud::fill_rect_argb(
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
                entelechy_session::play::PreviewKind::Image => pal.ok,
                entelechy_session::play::PreviewKind::Grid => pal.secondary,
                _ => pal.muted,
            };
            if !tag.is_empty() {
                let tx = right_x + row_w.saturating_sub(tag_w);
                hud::draw_text_argb(panel, tag, tx, py + 3 * s, s, tag.len(), tag_ink);
            }
            let ink = if active {
                pal.accent
            } else if hovered || *kind == entelechy_session::play::PreviewKind::Image {
                pal.ivory
            } else {
                pal.text
            };
            let lbl_cols = (row_w.saturating_sub(10 * s + tag_w) / char_w).max(4) as usize;
            hud::draw_text_argb(panel, label, right_x + 6 * s, py + 3 * s, s, lbl_cols, ink);
            self.layout
                .hits
                .push((rect, HitTarget::SelectPreviewNode(target_opt.clone())));
            py += row_h;
        }
    }
}
