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
            match self.debug_ui.collapse {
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
                    let lw = ((usable as f32 * self.dock_geom.debug_split_ratio).round() as u32)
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
            y += card1_h + 3 * s;

            // Reserve guaranteed vertical room so GPU hotspots never disappear on
            // compact bottom drawers (e.g., 1280x720@2x Retina = ~95 logical px body).
            let hotspot_reserve = if st.busiest_nodes.is_empty() {
                0
            } else {
                26 * s
            };

            // 1b. Live Frame-Time Oscilloscope Waveform (96-frame zero-alloc ring).
            let wave_h = if !self.debug_ui.frame_wave.is_empty() {
                if avail_h >= 150 * s { 28 * s } else { 20 * s }
            } else {
                22 * s
            };
            let show_wave = !self.debug_ui.frame_wave.is_empty()
                && y + wave_h + 18 * s + hotspot_reserve <= body_bottom
                || (self.debug_ui.frame_wave.is_empty()
                    && y + wave_h + 20 * s + hotspot_reserve <= body_bottom);
            if show_wave {
                blend_rect_argb(
                    panel,
                    left_x,
                    y,
                    left_w,
                    wave_h,
                    crate::theme::scale_alpha(pal.card_bg, 2, 5),
                );
                let w_inner_x = left_x + 6 * s;
                let w_inner_w = left_w.saturating_sub(12 * s);
                if let Some(ws) = self.debug_ui.frame_wave.stats() {
                    let stat_txt = format!(
                        "avg {:.1} · p95 {:.1} · max {:.1}ms",
                        ws.avg, ws.p95, ws.max
                    );
                    let st_w = stat_txt.len() as u32 * char_w;
                    let st_x = (left_x + left_w.saturating_sub(6 * s)).saturating_sub(st_w);
                    hud::draw_text_argb(
                        panel,
                        &stat_txt,
                        st_x,
                        y + 2 * s,
                        s,
                        stat_txt.len(),
                        pal.muted,
                    );
                    let lbl_cols =
                        (st_x.saturating_sub(w_inner_x + 4 * s) / char_w).max(4) as usize;
                    hud::draw_text_argb(
                        panel,
                        "frame wave",
                        w_inner_x,
                        y + 2 * s,
                        s,
                        lbl_cols,
                        pal.secondary,
                    );

                    let plot_y = y + 10 * s;
                    let plot_h = wave_h.saturating_sub(12 * s).max(5 * s);
                    let ceil_ms = (ws.max * 1.15).max(20.0);
                    // 16.67ms (60Hz) and 8.33ms (120Hz) reference hairlines.
                    for &(ref_ms, ref_col) in &[
                        (16.67f32, crate::theme::scale_alpha(pal.node_output, 2, 7)),
                        (8.33f32, crate::theme::scale_alpha(pal.ok, 2, 7)),
                    ] {
                        if ref_ms < ceil_ms {
                            let gy = plot_y + plot_h
                                - (((ref_ms / ceil_ms) * plot_h as f32).round() as u32)
                                    .clamp(1, plot_h);
                            let step = (4 * s).max(2);
                            let mut gx = w_inner_x;
                            while gx + s < w_inner_x + w_inner_w {
                                blend_rect_argb(
                                    panel,
                                    gx,
                                    gy,
                                    (2 * s).min(w_inner_x + w_inner_w - gx),
                                    1,
                                    ref_col,
                                );
                                gx += step;
                            }
                        }
                    }

                    let count = self.debug_ui.frame_wave.len();
                    let bar_step =
                        (w_inner_w as f32 / crate::probe::FRAME_WAVE_CAP as f32).max(1.0);
                    let bar_w = (bar_step.floor() as u32).max(1);
                    let offset_slots = crate::probe::FRAME_WAVE_CAP.saturating_sub(count);
                    for i in 0..count {
                        let ms = self.debug_ui.frame_wave.get(i);
                        let bx =
                            w_inner_x + (((offset_slots + i) as f32) * bar_step).floor() as u32;
                        if bx >= w_inner_x + w_inner_w {
                            break;
                        }
                        let bw = bar_w.min(w_inner_x + w_inner_w - bx);
                        let bh = (((ms / ceil_ms).clamp(0.0, 1.0)) * plot_h as f32)
                            .ceil()
                            .max(1.0) as u32;
                        let by = plot_y + plot_h.saturating_sub(bh);
                        let base_col = if ms <= 8.35 {
                            pal.ok
                        } else if ms <= 16.70 {
                            pal.accent
                        } else if ms <= 33.40 {
                            pal.node_output
                        } else {
                            pal.err
                        };
                        blend_rect_argb(
                            panel,
                            bx,
                            by,
                            bw,
                            bh,
                            crate::theme::scale_alpha(base_col, 5, 11),
                        );
                        blend_rect_argb(
                            panel,
                            bx,
                            by,
                            bw,
                            s.min(bh),
                            crate::theme::scale_alpha(base_col, 9, 10),
                        );
                    }
                } else {
                    hud::draw_text_argb(
                        panel,
                        "frame wave · waiting for evaluated frames...",
                        w_inner_x,
                        y + 7 * s,
                        s,
                        left_cols.saturating_sub(2),
                        pal.muted,
                    );
                }
                y += wave_h + 3 * s;
            }

            // 1c. Live Pixel / Field Probe Card (zero GPU readbacks while off).
            let has_sample = info.probe_active && info.probe_sample.is_some();
            let probe_h = if has_sample { 38 * s } else { 15 * s };
            if y + probe_h + hotspot_reserve <= body_bottom || info.probe_active {
                blend_rect_argb(
                    panel,
                    left_x,
                    y,
                    left_w,
                    probe_h,
                    crate::theme::scale_alpha(
                        if info.probe_active {
                            pal.row_sel_bg
                        } else {
                            pal.card_bg
                        },
                        2,
                        5,
                    ),
                );
                if info.probe_active {
                    draw_tapered_v(panel, left_x, y, 2 * s, probe_h, pal.accent);
                }
                let p_pad = left_x + 6 * s;
                let mut btn_right = left_x + left_w.saturating_sub(4 * s);
                let btn_y = y + 2 * s;
                let btn_h = 11 * s;

                let toggle_lbl = if info.probe_active { "on" } else { "probe" };
                let toggle_w = (toggle_lbl.len() as u32 * cell_w + 17) * s;
                btn_right = btn_right.saturating_sub(toggle_w);
                self.draw_icon_label_button(
                    panel,
                    ox,
                    oy,
                    btn_right,
                    btn_y,
                    toggle_w,
                    btn_h,
                    StudioIcon::ToolEyedrop,
                    Some(toggle_lbl),
                    s,
                    info.probe_active,
                    HitTarget::ToggleProbe,
                );

                if let Some(sample) = info.probe_sample.as_ref().filter(|_| info.probe_active) {
                    let v4_w = (2 * cell_w + 17) * s;
                    btn_right = btn_right.saturating_sub(v4_w + 3 * s);
                    self.draw_icon_label_button(
                        panel,
                        ox,
                        oy,
                        btn_right,
                        btn_y,
                        v4_w,
                        btn_h,
                        StudioIcon::Copy,
                        Some("v4"),
                        s,
                        false,
                        HitTarget::CopyProbeVec4(sample.format_vec4()),
                    );
                    let hex_w = (3 * cell_w + 17) * s;
                    btn_right = btn_right.saturating_sub(hex_w + 3 * s);
                    self.draw_icon_label_button(
                        panel,
                        ox,
                        oy,
                        btn_right,
                        btn_y,
                        hex_w,
                        btn_h,
                        StudioIcon::Copy,
                        Some("hex"),
                        s,
                        false,
                        HitTarget::CopyProbeHex(sample.hex_rgb()),
                    );
                    if info.probe_locked {
                        let unpin_w = (5 * cell_w + 17) * s;
                        btn_right = btn_right.saturating_sub(unpin_w + 3 * s);
                        self.draw_icon_label_button(
                            panel,
                            ox,
                            oy,
                            btn_right,
                            btn_y,
                            unpin_w,
                            btn_h,
                            StudioIcon::Reset,
                            Some("unpin"),
                            s,
                            true,
                            HitTarget::UnlockProbe,
                        );
                    }
                }

                draw_icon(
                    panel,
                    p_pad,
                    y + 4 * s,
                    s,
                    if info.probe_active {
                        pal.accent
                    } else {
                        pal.secondary
                    },
                    StudioIcon::ToolEyedrop,
                );
                let title_str = if info.probe_locked {
                    "pixel probe · pinned"
                } else if info.probe_active {
                    "pixel probe · hover canvas"
                } else {
                    "pixel probe · Alt+I"
                };
                let title_cols =
                    (btn_right.saturating_sub(p_pad + 13 * s) / char_w).max(4) as usize;
                hud::draw_text_argb(
                    panel,
                    title_str,
                    p_pad + 10 * s,
                    y + 3 * s,
                    s,
                    title_cols,
                    if info.probe_active {
                        pal.accent
                    } else {
                        pal.muted
                    },
                );

                if let Some(sample) = info.probe_sample.as_ref().filter(|_| info.probe_active) {
                    let sw = 16 * s;
                    let sy = y + 17 * s;
                    hud::fill_rect_argb(panel, p_pad, sy, sw, sw, sample.swatch_argb());
                    hud::stroke_rect_argb(
                        panel,
                        p_pad,
                        sy,
                        sw,
                        sw,
                        1,
                        crate::theme::scale_alpha(pal.ivory, 2, 5),
                    );
                    let tx = p_pad + sw + 6 * s;
                    let t_cols = (left_x + left_w.saturating_sub(5 * s))
                        .saturating_sub(tx)
                        .checked_div(char_w)
                        .unwrap_or(6)
                        .max(6) as usize;
                    let (u, v) = sample.uv();
                    let badge = if sample.has_non_finite() {
                        " NaN!"
                    } else if sample.is_hdr() {
                        " HDR"
                    } else {
                        ""
                    };
                    let l1 = format!(
                        "({},{}) uv({:.3},{:.3}) {} Y{:.3}{badge}",
                        sample.px,
                        sample.py,
                        u,
                        v,
                        sample.hex_rgb(),
                        sample.luminance()
                    );
                    let l2 = format!(
                        "R{:.4} G{:.4} B{:.4} A{:.3} · {}",
                        sample.rgba[0],
                        sample.rgba[1],
                        sample.rgba[2],
                        sample.rgba[3],
                        sample.source
                    );
                    hud::draw_text_argb(panel, &l1, tx, sy, s, t_cols, pal.ivory);
                    let l2_col = if sample.has_non_finite() {
                        pal.err
                    } else if sample.is_hdr() {
                        pal.node_output
                    } else {
                        pal.text
                    };
                    hud::draw_text_argb(panel, &l2, tx, sy + 10 * s, s, t_cols, l2_col);
                }
                y += probe_h + 4 * s;
            }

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

        // 2b. Live Non-Image Typed Field Scope Card (only when previewing a non-pixel Field).
        if let Some(scope) = info.field_scope.as_deref() {
            let scope_h = match &scope.kind {
                crate::field_scope::FieldScopeKind::Heatmap2D { .. } => 104 * s,
                crate::field_scope::FieldScopeKind::TableRows { rows, .. } => {
                    (32 + rows.len().clamp(2, 5) as u32 * 10) * s
                }
                crate::field_scope::FieldScopeKind::TooLarge { .. } => 34 * s,
                _ => 76 * s,
            }
            .min(body_bottom.saturating_sub(py + 36 * s));
            if scope_h >= 34 * s {
                crate::field_scope::draw_debug_scope_card(
                    panel, scope, right_x, py, right_w, scope_h, s, self.theme,
                );
                let hdr_y = py + 2 * s;
                let btn_h = 10 * s;
                let mut r_edge = right_x + right_w.saturating_sub(4 * s);
                let cls_w = 13 * s;
                r_edge = r_edge.saturating_sub(cls_w);
                self.draw_icon_button(
                    panel,
                    ox,
                    oy,
                    r_edge,
                    hdr_y,
                    cls_w,
                    btn_h,
                    StudioIcon::Close,
                    s,
                    false,
                    HitTarget::SelectPreviewNode(None),
                );
                if let Some((z, depth)) = scope.volume_slice() {
                    let step_w = 12 * s;
                    r_edge = r_edge.saturating_sub(step_w + 2 * s);
                    self.draw_icon_label_button(
                        panel,
                        ox,
                        oy,
                        r_edge,
                        hdr_y,
                        step_w,
                        btn_h,
                        StudioIcon::ChevronRight,
                        None,
                        s,
                        false,
                        HitTarget::FieldScopeSlice(1),
                    );
                    let z_lbl = format!("z{z}/{depth}");
                    let z_w = z_lbl.len() as u32 * char_w + 4 * s;
                    r_edge = r_edge.saturating_sub(z_w);
                    hud::draw_text_argb(
                        panel,
                        &z_lbl,
                        r_edge + 2 * s,
                        hdr_y + s,
                        s,
                        z_lbl.len(),
                        pal.accent,
                    );
                    r_edge = r_edge.saturating_sub(step_w + 2 * s);
                    self.draw_icon_label_button(
                        panel,
                        ox,
                        oy,
                        r_edge,
                        hdr_y,
                        step_w,
                        btn_h,
                        StudioIcon::ChevronLeft,
                        None,
                        s,
                        false,
                        HitTarget::FieldScopeSlice(-1),
                    );
                }
                let title = format!(
                    "{} · {} · {} {}",
                    scope.kind_tag(),
                    scope.node,
                    scope.domain_label,
                    scope.schema_label
                );
                let t_x = right_x + 6 * s;
                let t_cols = (r_edge.saturating_sub(t_x + 3 * s) / char_w).max(4) as usize;
                hud::draw_text_argb(panel, &title, t_x, hdr_y + s, s, t_cols, pal.secondary);
                py += scope_h + 4 * s;
            }
        }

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
            if self.debug_ui.preview_images_only {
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
            if self.search.open && !self.search.query.trim().is_empty() {
                let q = self.search.query.trim().to_lowercase();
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

        let filter_lbl = if self.debug_ui.preview_images_only {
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
            self.debug_ui.preview_images_only,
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
            .debug_ui
            .preview_scroll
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
