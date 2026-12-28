//! Top-level Studio Inspector drawer, collapsed pill, search bar, and
//! breathing-seam composition.

mod controls;
mod primitives;

pub(crate) use primitives::{
    blend_rect_argb, blend_word_argb, draw_tapered_h, draw_tapered_v, feather_rect_edges,
};
use primitives::{
    draw_dock_edge_glow, draw_feathered_collapsed_seam, draw_feathered_splitter_seam,
    draw_soft_chevron, paint_breathing_seam, snapshot_panel_rect,
};
pub(in crate::inspector) use primitives::{
    draw_micro_triangle, feather_panel_perimeter, seam_breath,
};

use entelechy_session::Session;
use entelechy_stage::hud;

use super::icons::{StudioIcon, draw_icon};
use super::{
    BreathingSeam, BreathingSeamKind, CollapsedEdgeSide, DockBlend, FooterMetrics, HitTarget,
    Inspector, InspectorDock, InspectorFrameInfo, InspectorTab, MIN_GLASS_OPACITY, PEN_SWATCH_RGB,
    PaneCollapse, Rect, ResizeEdge, ScrollKind, ScrollbarMetrics, SplitterKind,
};
impl Inspector {
    /// Renders either the minimal collapsed edge handle pill or the full
    /// translucent Studio Inspector drawer into a freshly allocated [`hud::Panel`].
    pub fn render_panel(
        &mut self,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        scale: u32,
    ) -> hud::Panel {
        let mut panel = hud::Panel::default();
        self.render_into_panel(&mut panel, session, info, win_w, win_h, scale);
        panel
    }

    /// Renders the Studio Inspector in place into `panel`, reusing `panel.pixels`'
    /// existing heap allocation to eliminate per-frame large allocations and
    /// kernel page faults on HiDPI displays.
    pub fn render_into_panel(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        scale: u32,
    ) {
        self.layout.hits.clear();
        self.layout.scrollbars.clear();
        self.layout.bounds = None;
        self.layout.footer = None;
        self.layout.last_footer_hint = None;
        self.layout.last_footer_backdrop_pct = None;
        let s = scale.max(1);
        self.layout.scale = s;
        self.last_win = (win_w, win_h);
        self.graph_ui.last_preview_node = info.preview_node.clone();
        if self.graph.observe_scene_changes(session) {
            self.bump();
        }
        if win_w < 80 * s || win_h < 60 * s {
            panel.width = 0;
            panel.height = 0;
            panel.pixels.clear();
            return;
        }
        // In synchronous headless/test renders where `tick()` was not invoked,
        // settle hover/drag motion envelopes directly onto their targets.
        if !self.motion.ticked_by_host {
            let targets = self.motion_targets();
            self.motion.snap(targets);
        }

        if !self.open {
            self.render_collapsed_pill(panel, info, win_w, win_h, s);
            return;
        }
        if self.touch_mode
            && !self.dock_geom.portrait_auto_folded
            && self.tab == InspectorTab::Graph
            && !self.graph_ui.canvas_collapsed
            && win_w < 480 * s
            && win_h > win_w
        {
            self.graph_ui.params_collapsed = true;
            self.dock_geom.portrait_auto_folded = true;
        }
        self.render_drawer(panel, session, info, win_w, win_h, s);
    }

    /// Fast-path canvas-only repaint: when only the inner `GRAPH` canvas changed
    /// (pan, zoom, single-node drag, or node hover) while outer chrome, tabs,
    /// splitter, and parameter pane stayed identical, repaints solely the graph
    /// viewport in place and returns the tight dirty panel row band `(y0, y1)`
    /// for partial GPU upload.
    pub fn render_graph_canvas_only(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
    ) -> Option<(u32, u32)> {
        if !self.open
            || self.tab != InspectorTab::Graph
            || self.graph_ui.canvas_collapsed
            || self.graph_ui.param_popover.is_some()
        {
            return None;
        }
        let breath_changed =
            (seam_breath(info.anim_time) - seam_breath(self.last_anim_time)).abs() > 1e-4;
        self.last_anim_time = info.anim_time;
        let (mut y0, mut y1) = self.graph.render_cached_viewport(
            panel,
            session,
            info.preview_node.as_deref(),
            &info.stats.busiest_nodes,
            info.anim_time,
            self.theme,
        )?;
        if breath_changed
            && let Some((sy0, sy1)) = self.refresh_breathing_seams(panel, info.anim_time)
        {
            y0 = y0.min(sy0);
            y1 = y1.max(sy1);
        }
        if let Some((fy0, fy1)) = self.draw_footer_bar(panel, session, info, true) {
            y0 = y0.min(fy0);
            y1 = y1.max(fy1);
        }
        Some((y0, y1))
    }

    /// Fast-path 24 Hz living dataflow + ambient seam breathing update: when
    /// only `anim_time` changed on the active `GRAPH` tab, repaints solely the
    /// cached graph canvas animation layer (and any idle breathing seams) in
    /// place without re-rendering chrome, buttons, text, or parameters.
    pub fn render_graph_animation_only(
        &mut self,
        panel: &mut hud::Panel,
        anim_time: f32,
    ) -> Option<(u32, u32)> {
        if !self.open
            || self.tab != InspectorTab::Graph
            || self.graph_ui.canvas_collapsed
            || self.graph_ui.param_popover.is_some()
        {
            return None;
        }
        self.last_anim_time = anim_time;
        let (gy0, gy1) = self.graph.render_animation_only(panel, anim_time)?;
        if let Some((sy0, sy1)) = self.refresh_breathing_seams(panel, anim_time) {
            Some((gy0.min(sy0), gy1.max(sy1)))
        } else {
            Some((gy0, gy1))
        }
    }

    /// Ultra-lightweight (<0.05ms) ambient breathing refresh for idle Studio
    /// seams (outer dock edge, internal splitter, collapsed pane edge + fold
    /// chevron) on tabs without active graph dataflow animation.
    pub fn render_seam_breathing_only(
        &mut self,
        panel: &mut hud::Panel,
        anim_time: f32,
    ) -> Option<(u32, u32)> {
        if !self.wants_seam_breathing() {
            return None;
        }
        self.last_anim_time = anim_time;
        self.refresh_breathing_seams(panel, anim_time)
    }

    fn refresh_breathing_seams(
        &self,
        panel: &mut hud::Panel,
        anim_time: f32,
    ) -> Option<(u32, u32)> {
        if self.breathing_seams.is_empty() || panel.width == 0 || panel.height == 0 {
            return None;
        }
        let stride = panel.width as usize;
        let mut dirty_y0 = u32::MAX;
        let mut dirty_y1 = 0u32;
        for seam in &self.breathing_seams {
            if seam.x + seam.w > panel.width
                || seam.y + seam.h > panel.height
                || seam.base_pixels.len() != (seam.w * seam.h) as usize
            {
                continue;
            }
            let rw = seam.w as usize;
            for r in 0..seam.h as usize {
                let dst0 = ((seam.y as usize) + r) * stride + (seam.x as usize);
                let src0 = r * rw;
                panel.pixels[dst0..dst0 + rw].copy_from_slice(&seam.base_pixels[src0..src0 + rw]);
            }
            paint_breathing_seam(panel, seam.kind, anim_time);
            dirty_y0 = dirty_y0.min(seam.y);
            dirty_y1 = dirty_y1.max(seam.y + seam.h);
        }
        (dirty_y0 < dirty_y1).then_some((dirty_y0, dirty_y1))
    }

    fn render_collapsed_pill(
        &mut self,
        out_panel: &mut hud::Panel,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        s: u32,
    ) {
        self.breathing_seams.clear();
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let ms_tag = info
            .frame_ms
            .map(|m| format!("{m:.1}ms"))
            .unwrap_or_else(|| "studio".to_owned());
        let core = if let Some(busy) = &info.protocol.busy_agent {
            let secs = info.protocol.busy_elapsed_s.unwrap_or(0);
            format!("@{busy} {secs}s · {ms_tag}")
        } else {
            let base = match &info.protocol.listen_addr {
                Some(addr) => {
                    let port = addr.rsplit(':').next().unwrap_or(addr.as_str());
                    format!(":{port} · {ms_tag}")
                }
                None if info.protocol.serving => format!("live · {ms_tag}"),
                None if info.pen_active => format!("pen · {ms_tag}"),
                None => ms_tag,
            };
            if let Some(pct) = info.backdrop_zoom_pct {
                format!("bg {pct}% · {base}")
            } else {
                base
            }
        };
        let label = match self.dock {
            InspectorDock::Left => format!("{core} >"),
            InspectorDock::Bottom => format!("^ {core}"),
            InspectorDock::Right | InspectorDock::Float => format!("< {core}"),
        };
        let pad_x = 8 * s;
        let has_dot = info.protocol.serving || info.pen_active;
        let dot_space = if has_dot { 8 * s } else { 0 };
        let w = (pad_x * 2 + dot_space + label.len() as u32 * cell_w * s).min(win_w);
        let h = 17 * s;
        let margin = 8 * s;
        let (ox, oy) = match self.dock {
            InspectorDock::Left => (margin, margin),
            InspectorDock::Bottom => (
                win_w.saturating_sub(w + margin),
                win_h.saturating_sub(h + margin),
            ),
            InspectorDock::Right | InspectorDock::Float => {
                (win_w.saturating_sub(w + margin), margin)
            }
        };

        let bounds = Rect { x: ox, y: oy, w, h };
        self.layout.bounds = Some(bounds);
        self.layout.hits.push((bounds, HitTarget::ToggleCollapsed));

        let hovered = self
            .hover_pos
            .is_some_and(|(hx, hy)| bounds.contains(hx, hy));
        let hover_t = if self.motion.ticked_by_host {
            self.motion.pill_hover
        } else if hovered {
            1.0
        } else {
            0.0
        };
        let base_bg = crate::theme::scale_alpha_f32(pal.pill_bg, self.glass_opacity);
        let mut panel = std::mem::take(out_panel);
        hud::reset_panel(&mut panel, w, h, base_bg, false, Some((ox, oy)));
        if hover_t > 0.01 {
            blend_rect_argb(
                &mut panel,
                0,
                0,
                w,
                h,
                crate::theme::scale_alpha_f32(pal.row_sel_bg, 0.55 * hover_t),
            );
        }
        let mut tx = pad_x;
        if has_dot {
            let dot_col = if info.pen_active {
                0xFF00_0000 | PEN_SWATCH_RGB[(info.pen_color_idx as usize) % 4]
            } else {
                pal.ok
            };
            hud::fill_rect_argb(&mut panel, tx, 6 * s, 5 * s, 5 * s, dot_col);
            tx += dot_space;
        }
        let text_col = if hover_t > 0.45 {
            pal.ivory
        } else {
            pal.accent
        };
        hud::draw_text_argb(&mut panel, &label, tx, 5 * s, s, label.len(), text_col);
        feather_panel_perimeter(&mut panel, 3 * s, 2 * s);
        let ai_t = self.motion.ai_pulse;
        if ai_t > 0.02 {
            let ai_col = if self.motion.ai_pulse_ok {
                pal.ok
            } else {
                pal.err
            };
            draw_tapered_h(
                &mut panel,
                2 * s,
                h.saturating_sub(2 * s),
                w.saturating_sub(4 * s),
                (2 * s).min(h),
                crate::theme::scale_alpha_f32(ai_col, 0.85 * ai_t),
            );
        } else if hover_t > 0.02 || info.protocol.serving || info.pen_active {
            let glow_t = if info.protocol.serving || info.pen_active {
                0.45_f32.max(0.75 * hover_t)
            } else {
                0.75 * hover_t
            };
            draw_tapered_h(
                &mut panel,
                3 * s,
                h.saturating_sub(2 * s),
                w.saturating_sub(6 * s),
                s,
                crate::theme::scale_alpha_f32(pal.accent, glow_t),
            );
        }
        *out_panel = panel;
    }

    fn render_drawer(
        &mut self,
        out_panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        s: u32,
    ) {
        self.last_anim_time = info.anim_time;
        self.breathing_seams.clear();
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let active_drag = self.panel_drag.filter(|d| d.moved);
        let is_max = self.maximized && active_drag.is_none();
        let visual_dock = if active_drag.is_some() {
            InspectorDock::Float
        } else {
            self.dock
        };

        let (base_ox, base_oy, base_w, base_h) = self.drawer_rect(win_w, win_h, s);

        // Single unified seamless visual treatment for both Overlay and Split docking.
        let docked = !is_max && visual_dock != InspectorDock::Float;
        let top_feather = if docked && visual_dock == InspectorDock::Bottom {
            (12 * s).min(base_oy)
        } else {
            0
        };
        let side_feather =
            if docked && matches!(visual_dock, InspectorDock::Left | InspectorDock::Right) {
                (8 * s).min(win_w.saturating_sub(base_w))
            } else {
                0
            };
        let (ox, oy, width, height) = (
            base_ox,
            base_oy.saturating_sub(top_feather),
            base_w,
            base_h.saturating_add(top_feather),
        );

        let drawer_rect = Rect {
            x: ox,
            y: oy,
            w: width,
            h: height,
        };
        self.layout.bounds = Some(drawer_rect);

        // Register resize handles FIRST (highest hit-test priority). When stretched
        // flush to 100% full window, keep a slim rim handle outside header buttons
        // so the user can always grab the edge back down without obstructing buttons.
        if active_drag.is_none() && !is_max {
            let edge_t = if docked {
                if visual_dock == InspectorDock::Bottom {
                    if top_feather > 0 {
                        top_feather.max(10 * s)
                    } else {
                        4 * s
                    }
                } else if side_feather > 0 {
                    side_feather.max(10 * s)
                } else {
                    6 * s
                }
            } else {
                8 * s
            };
            match visual_dock {
                InspectorDock::Right => {
                    self.layout.hits.push((
                        Rect {
                            x: ox,
                            y: oy,
                            w: edge_t,
                            h: height,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::Left),
                    ));
                }
                InspectorDock::Left => {
                    self.layout.hits.push((
                        Rect {
                            x: ox + width.saturating_sub(edge_t),
                            y: oy,
                            w: edge_t,
                            h: height,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::Right),
                    ));
                }
                InspectorDock::Bottom => {
                    self.layout.hits.push((
                        Rect {
                            x: ox,
                            y: oy,
                            w: width,
                            h: edge_t,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::Top),
                    ));
                }
                InspectorDock::Float => {
                    let grip = 14 * s;
                    self.layout.hits.push((
                        Rect {
                            x: ox + width.saturating_sub(grip),
                            y: oy + height.saturating_sub(grip),
                            w: grip,
                            h: grip,
                        },
                        HitTarget::ResizeEdge(ResizeEdge::BottomRight),
                    ));
                }
            }
        }

        let overlaid = !is_max;
        let glass_op = if overlaid { self.glass_opacity } else { 1.0 };
        let chrome_op = if overlaid {
            if self.glass_opacity <= 0.005 {
                0.0
            } else {
                (self.glass_opacity + 0.04).min(1.0)
            }
        } else {
            1.0
        };
        self.graph.set_glass_opacity(glass_op);
        let shell_bg = if overlaid {
            crate::theme::scale_alpha_f32(pal.glass_bg, glass_op)
        } else {
            pal.glass_bg
        };
        let header_bg = if overlaid {
            crate::theme::scale_alpha_f32(pal.header_bg, chrome_op)
        } else {
            pal.header_bg
        };

        let mut panel = std::mem::take(out_panel);
        hud::reset_panel(&mut panel, width, height, shell_bg, false, Some((ox, oy)));

        let resize_hot = self.panel_resize.is_some()
            || self.hover_pos.is_some_and(|(hx, hy)| {
                self.layout
                    .hits
                    .iter()
                    .any(|(r, t)| matches!(t, HitTarget::ResizeEdge(_)) && r.contains(hx, hy))
            });

        let pad_x = 10 * s;
        let (chrome_x, chrome_w) = if docked {
            match visual_dock {
                InspectorDock::Right => (side_feather, width.saturating_sub(side_feather)),
                InspectorDock::Left => (0, width.saturating_sub(side_feather)),
                InspectorDock::Bottom | InspectorDock::Float => (0, width),
            }
        } else {
            (0, width)
        };
        let top_inset = if docked { top_feather } else { 0 };

        // ---- Single-row Minimalist Draggable Header: [::] title · timing [SKIN] [BLEND] [L|B|R|F] [FS] [MAX] [v] ----
        let header_y = top_inset;
        let header_h = 22 * s;
        hud::fill_rect_argb(
            &mut panel, chrome_x, header_y, chrome_w, header_h, header_bg,
        );

        let close_w = 14 * s;
        let close_h = 13 * s;
        let close_x = (chrome_x + chrome_w).saturating_sub(pad_x + close_w);
        let close_y = header_y + 4 * s;
        let close_icon = if is_max {
            StudioIcon::Close
        } else {
            match visual_dock {
                InspectorDock::Right => StudioIcon::ChevronRight,
                InspectorDock::Left => StudioIcon::ChevronLeft,
                InspectorDock::Bottom => StudioIcon::ChevronDown,
                InspectorDock::Float => StudioIcon::Minus,
            }
        };
        self.draw_icon_button(
            &mut panel,
            ox,
            oy,
            close_x,
            close_y,
            close_w,
            close_h,
            close_icon,
            s,
            false,
            HitTarget::ToggleCollapsed,
        );

        // Compact geometric Maximize/Restore + 4-way Dock + Overlay/Split Blend + Theme Swatch + Opacity.
        let dock_btn_w = 13 * s;
        let dock_gap = 2 * s;
        let mut cursor_right = close_x.saturating_sub(4 * s);
        let max_bx = cursor_right.saturating_sub(dock_btn_w);
        self.draw_maximize_button(
            &mut panel, ox, oy, max_bx, close_y, dock_btn_w, close_h, is_max, header_bg, s,
        );
        cursor_right = max_bx.saturating_sub(dock_gap + 2 * s);

        let dock_modes = [
            InspectorDock::Left,
            InspectorDock::Bottom,
            InspectorDock::Right,
            InspectorDock::Float,
        ];
        for &mode in dock_modes.iter().rev() {
            let bx = cursor_right.saturating_sub(dock_btn_w);
            let is_active = !is_max && self.dock == mode && active_drag.is_none();
            let is_snap = active_drag.and_then(|d| d.snap_preview) == Some(mode);
            self.draw_dock_button(
                &mut panel,
                ox,
                oy,
                bx,
                close_y,
                dock_btn_w,
                close_h,
                mode,
                is_active || is_snap,
                header_bg,
                s,
            );
            cursor_right = bx.saturating_sub(dock_gap);
        }

        // 1-click Overlay (full-viewport Player) vs Split (2-pane inset) toggle beside the dock cluster.
        let blend_bx = cursor_right.saturating_sub(dock_btn_w + 2 * s);
        self.draw_dock_blend_button(
            &mut panel,
            ox,
            oy,
            blend_bx,
            close_y,
            dock_btn_w,
            close_h,
            self.dock_blend == DockBlend::Overlay,
            header_bg,
            s,
        );
        cursor_right = blend_bx.saturating_sub(dock_gap);

        // 1-click Theme Skin swatch button right beside the dock cluster.
        let theme_bx = cursor_right.saturating_sub(dock_btn_w + 2 * s);
        self.draw_theme_button(
            &mut panel, ox, oy, theme_bx, close_y, dock_btn_w, close_h, s,
        );
        cursor_right = theme_bx.saturating_sub(dock_gap);

        // Live Studio glass opacity scrubber right beside the Theme swatch
        // (gracefully compacts or hides on ultra-narrow drawers to protect the drag grip/title).
        let op_w = if chrome_w >= 270 * s { 26 * s } else { 18 * s };
        let min_op_x = chrome_x + pad_x + 32 * s;
        if cursor_right >= min_op_x + op_w + 2 * s {
            let op_bx = cursor_right.saturating_sub(op_w + 2 * s);
            self.draw_opacity_slider(&mut panel, ox, oy, op_bx, close_y, op_w, close_h, s);
            cursor_right = op_bx.saturating_sub(dock_gap);
        }

        let mut header_right = cursor_right.saturating_sub(4 * s);
        if let Some(trust) = session.capsule_trust()
            && trust.forkable
        {
            let fork_w = (4 * cell_w + 17) * s;
            let fork_x = header_right.saturating_sub(fork_w);
            self.draw_icon_label_button(
                &mut panel,
                ox,
                oy,
                fork_x,
                close_y,
                fork_w,
                close_h,
                StudioIcon::Universe,
                Some("fork"),
                s,
                true,
                HitTarget::ActionFork,
            );
            header_right = fork_x.saturating_sub(5 * s);
        }

        // Subtle 2x3 drag-grip dots on the far left of the header bar.
        let grip_col = if active_drag.is_some() {
            pal.accent
        } else {
            pal.muted
        };
        let grip_x0 = chrome_x + pad_x;
        for row in 0..3u32 {
            for col in 0..2u32 {
                hud::fill_rect_argb(
                    &mut panel,
                    grip_x0 + col * 3 * s,
                    header_y + 6 * s + row * 3 * s,
                    s,
                    s,
                    grip_col,
                );
            }
        }
        let title_x = grip_x0 + 9 * s;
        let header_cols = (header_right.saturating_sub(title_x) / char_w).max(6) as usize;
        if let Some(drag) = active_drag {
            let snap_txt = match drag.snap_preview {
                Some(target) => format!("snap -> dock {}", target.label()),
                None => "drag to edge to dock · release to float".to_owned(),
            };
            hud::draw_text_argb(
                &mut panel,
                &snap_txt,
                title_x,
                header_y + 7 * s,
                s,
                header_cols,
                pal.accent,
            );
        } else {
            let title = if info.title.is_empty() {
                session
                    .graph()
                    .map(|g| g.name.as_str())
                    .unwrap_or("entelechy")
            } else {
                info.title.as_str()
            };
            let timing = if info.paused {
                "paused".to_owned()
            } else if info.resting {
                format!(
                    "{} idle {:.1}ms",
                    info.backend,
                    info.stats.gpu_ms.unwrap_or(info.stats.cpu_ms)
                )
            } else if info.stats.fps >= 1.0 {
                format!(
                    "{} {:.0}fps {:.1}ms",
                    info.backend,
                    info.stats.fps,
                    info.stats.gpu_ms.unwrap_or(info.stats.cpu_ms)
                )
            } else if let Some(ms) = info.frame_ms {
                format!("{} {:.1}ms", info.backend, ms)
            } else {
                info.backend.clone()
            };
            let tag = if let Some(prev) = &info.preview_node {
                format!(" · pv:{prev}")
            } else if info.pen_active {
                " · pen".to_owned()
            } else if let Some(parent_bytes) = session.forked_from() {
                format!(
                    " · fork:{:02x}{:02x}{:02x}{:02x}",
                    parent_bytes[0], parent_bytes[1], parent_bytes[2], parent_bytes[3]
                )
            } else {
                String::new()
            };
            let header_line = format!("{title} · {timing}{tag}");
            hud::draw_text_argb(
                &mut panel,
                &header_line,
                title_x,
                header_y + 7 * s,
                s,
                header_cols,
                pal.ivory,
            );
        }

        // Push HeaderDrag AFTER header buttons so buttons take click priority.
        self.layout.hits.push((
            Rect {
                x: ox + chrome_x,
                y: oy + header_y,
                w: chrome_w,
                h: header_h,
            },
            HitTarget::HeaderDrag,
        ));

        // Seamless flat chrome across all modes (Overlay, Split, Float, Max):
        // tonal shifts and tapered accent indicators replace hard divider lines.
        let tab_y = header_y + header_h;
        let tab_h = 18 * s;
        hud::fill_rect_argb(&mut panel, chrome_x, tab_y, chrome_w, tab_h, header_bg);
        let capsule_lbl = if self.capsule_ui.count_cache > 0 {
            format!("capsule({})", self.capsule_ui.count_cache)
        } else {
            "capsule".to_owned()
        };
        let node_count = session.graph().map(|g| g.nodes.len()).unwrap_or(0);
        let graph_lbl = if node_count > 0 {
            format!("graph({node_count})")
        } else {
            "graph".to_owned()
        };
        let session_lbl = if self.session_ui.protocol_seq > 0 {
            format!("session({})", self.session_ui.protocol_seq)
        } else {
            "session".to_owned()
        };
        let tabs = [
            (InspectorTab::Capsule, capsule_lbl),
            (InspectorTab::Graph, graph_lbl),
            (InspectorTab::Debug, "debug".to_owned()),
            (InspectorTab::Session, session_lbl),
        ];
        let compact_tabs = chrome_w >= 540 * s;
        let find_w = 14 * s;
        let find_pad = 6 * s;
        let tabs_avail_w = chrome_w.saturating_sub(find_w + find_pad * 2);
        let tab_w = if compact_tabs {
            108 * s
        } else {
            (tabs_avail_w / 4).max(32 * s)
        };
        for (idx, (tab, lbl)) in tabs.iter().enumerate() {
            let tx = chrome_x + idx as u32 * tab_w;
            let tw = if !compact_tabs && idx == 3 {
                (chrome_x + tabs_avail_w).saturating_sub(tx)
            } else {
                tab_w
            };
            let rect = Rect {
                x: ox + tx,
                y: oy + tab_y,
                w: tw,
                h: tab_h,
            };
            let active = self.tab == *tab;
            let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
            let bg = if active {
                if overlaid {
                    crate::theme::scale_alpha_f32(pal.row_sel_bg, chrome_op)
                } else {
                    pal.row_sel_bg
                }
            } else if hovered {
                if overlaid {
                    crate::theme::scale_alpha_f32(pal.row_hover_bg, chrome_op)
                } else {
                    pal.row_hover_bg
                }
            } else {
                header_bg
            };
            hud::fill_rect_argb(&mut panel, tx, tab_y, tw, tab_h, bg);
            if active {
                draw_tapered_h(
                    &mut panel,
                    tx + 2 * s,
                    tab_y + tab_h.saturating_sub(2 * s),
                    tw.saturating_sub(4 * s),
                    2 * s,
                    pal.accent,
                );
            }
            let show_dot = *tab == InspectorTab::Session && info.protocol.serving;
            let icon_w = 7 * s;
            let icon_gap = 4 * s;
            let dot_w = if show_dot { 5 * s } else { 0 };
            let ink = if active {
                pal.accent
            } else if hovered {
                pal.ivory
            } else {
                pal.muted
            };
            let tab_icon = StudioIcon::for_tab(*tab);
            let show_text = tw >= 36 * s;
            if show_text {
                let prefix_w = icon_w + icon_gap + dot_w;
                let text_w =
                    (lbl.len() as u32 * cell_w * s).min(tw.saturating_sub(6 * s + prefix_w));
                let total_w = prefix_w + text_w;
                let start_x = tx + tw.saturating_sub(total_w) / 2;
                let iy = tab_y + tab_h.saturating_sub(7 * s) / 2;
                draw_icon(&mut panel, start_x, iy, s, ink, tab_icon);
                if show_dot {
                    hud::fill_rect_argb(
                        &mut panel,
                        start_x + icon_w + 2 * s,
                        tab_y + 7 * s,
                        3 * s,
                        3 * s,
                        pal.ok,
                    );
                }
                let avail_cols = (tw.saturating_sub(prefix_w + 4 * s) / char_w).max(2) as usize;
                hud::draw_text_argb(
                    &mut panel,
                    lbl,
                    start_x + prefix_w,
                    tab_y + 5 * s,
                    s,
                    avail_cols,
                    ink,
                );
            } else {
                let ix = tx + tw.saturating_sub(icon_w) / 2;
                let iy = tab_y + tab_h.saturating_sub(7 * s) / 2;
                draw_icon(&mut panel, ix, iy, s, ink, tab_icon);
                if show_dot {
                    hud::fill_rect_argb(
                        &mut panel,
                        ix + icon_w + s,
                        tab_y + 5 * s,
                        2 * s,
                        2 * s,
                        pal.ok,
                    );
                }
            }
            self.layout.hits.push((rect, HitTarget::Tab(*tab)));
        }

        // Compact right-aligned Studio Search icon button (`Ctrl/Cmd+F`).
        let find_x = chrome_x + chrome_w.saturating_sub(find_w + find_pad);
        let find_y = tab_y + 3 * s;
        let find_h = 12 * s;
        self.draw_icon_button(
            &mut panel,
            ox,
            oy,
            find_x,
            find_y,
            find_w,
            find_h,
            StudioIcon::Search,
            s,
            self.search.open,
            HitTarget::ToggleSearch,
        );

        // ---- Optional single-row contextual Search Bar (slides cleanly below tabs) ----
        let search_bar_y = tab_y + tab_h;
        let search_bar_h = if self.search.open { 18 * s } else { 0 };
        self.layout.search_current = 0;
        self.layout.search_total = 0;

        // ---- Active tab body ----
        let body_y = search_bar_y + search_bar_h;
        let footer_h = 14 * s;
        let bottom_inset = 0;
        let body_h = height.saturating_sub(body_y + footer_h + bottom_inset);
        match self.tab {
            InspectorTab::Capsule => {
                self.render_capsule_tab(
                    &mut panel, session, info, ox, oy, body_y, body_h, width, s,
                );
            }
            InspectorTab::Graph => {
                self.render_graph_tab(&mut panel, session, info, ox, oy, body_y, body_h, width, s);
            }
            InspectorTab::Debug => {
                self.render_debug_tab(&mut panel, session, info, ox, oy, body_y, body_h, width, s);
            }
            InspectorTab::Session => {
                self.render_session_tab(
                    &mut panel, session, info, ox, oy, body_y, body_h, width, s,
                );
            }
        }

        // Render the Search Bar AFTER the tab body so its match badge (`3/14`)
        // reflects the exact current frame with zero 1-frame lag.
        if self.search.open {
            self.render_search_bar(
                &mut panel,
                ox,
                oy,
                chrome_x,
                search_bar_y,
                chrome_w,
                search_bar_h,
                s,
            );
        }

        // Floating glass Parameter Popover (Dropdown / Color Picker) renders
        // above tab body & scrollbars so it is never clipped by list bounds.
        self.render_active_param_popover(&mut panel, ox, oy, s);

        // ---- Dynamic Bottom Hint Status Bar (hover-responsive + float resize grip) ----
        let footer_y = height.saturating_sub(footer_h + bottom_inset);
        self.layout.footer = Some(FooterMetrics {
            chrome_x,
            chrome_w,
            y: footer_y,
            h: footer_h,
            pad_x: chrome_x + pad_x,
            scale: s,
            float_grip: !is_max && visual_dock == InspectorDock::Float,
            bg_argb: header_bg,
        });
        self.draw_footer_bar(&mut panel, session, info, false);

        // Floating Studio panels also dissolve smoothly along their 4-sided
        // perimeter instead of drawing a rigid wireframe box.
        if !is_max && visual_dock == InspectorDock::Float {
            feather_panel_perimeter(&mut panel, 5 * s, 5 * s);
            if active_drag.is_some() {
                draw_tapered_h(
                    &mut panel,
                    6 * s,
                    2 * s,
                    width.saturating_sub(12 * s),
                    s,
                    crate::theme::scale_alpha(pal.accent, 3, 5),
                );
            } else if self.motion.ai_pulse > 0.02 {
                let ai_col = if self.motion.ai_pulse_ok {
                    pal.ok
                } else {
                    pal.err
                };
                draw_tapered_h(
                    &mut panel,
                    6 * s,
                    2 * s,
                    width.saturating_sub(12 * s),
                    (2 * s).min(height),
                    crate::theme::scale_alpha_f32(ai_col, 0.72 * self.motion.ai_pulse),
                );
            }
        }

        // Dissolve the outer docked boundary smoothly from 0% alpha into the
        // panel glass in both Overlay and Split modes. On hover/drag (or AI
        // co-creation resonance), smoothly fade the full-edge gradient glow.
        if docked {
            match visual_dock {
                InspectorDock::Bottom if top_feather > 0 => {
                    let base_a = ((header_bg >> 24) & 0xFF) as f32;
                    let rgb = header_bg & 0x00FF_FFFF;
                    let stride = width as usize;
                    for y in 0..top_feather.min(height) {
                        let u = (y + 1) as f32 / (top_feather + 1) as f32;
                        let smooth = u * u * (3.0 - 2.0 * u);
                        let a = (base_a * smooth).round().clamp(0.0, 255.0) as u32;
                        let px_word = (a << 24) | rgb;
                        let off = (y as usize) * stride;
                        panel.pixels[off..off + stride].fill(px_word);
                    }
                }
                InspectorDock::Right if side_feather > 0 && side_feather < width => {
                    let stride = width as usize;
                    let f_us = side_feather as usize;
                    for y in 0..height as usize {
                        let row = y * stride;
                        let edge = panel.pixels[row + f_us];
                        let base_a = ((edge >> 24) & 0xFF) as f32;
                        let rgb = edge & 0x00FF_FFFF;
                        for x in 0..f_us {
                            let u = (x + 1) as f32 / (f_us + 1) as f32;
                            let smooth = u * u * (3.0 - 2.0 * u);
                            let a = (base_a * smooth).round().clamp(0.0, 255.0) as u32;
                            panel.pixels[row + x] = (a << 24) | rgb;
                        }
                    }
                }
                InspectorDock::Left if side_feather > 0 && side_feather < width => {
                    let stride = width as usize;
                    let f_us = side_feather as usize;
                    let start_x = stride - f_us;
                    for y in 0..height as usize {
                        let row = y * stride;
                        let edge = panel.pixels[row + start_x - 1];
                        let base_a = ((edge >> 24) & 0xFF) as f32;
                        let rgb = edge & 0x00FF_FFFF;
                        for i in 0..f_us {
                            let u = (f_us - i) as f32 / (f_us + 1) as f32;
                            let smooth = u * u * (3.0 - 2.0 * u);
                            let a = (base_a * smooth).round().clamp(0.0, 255.0) as u32;
                            panel.pixels[row + start_x + i] = (a << 24) | rgb;
                        }
                    }
                }
                _ => {}
            }
            if active_drag.is_none() {
                let raw_feather = if visual_dock == InspectorDock::Bottom {
                    top_feather
                } else {
                    side_feather
                };
                // Even when stretched flush to 100% full screen (`raw_feather == 0`),
                // keep a whisper-slim 2px rim glow along the grabbable edge so the user
                // can always spot and pull the drawer back without clicking Maximize.
                let feather = raw_feather.max(2 * s);
                // Primary seam: serene breathing ambient aurora along the docked
                // drag edge when idle (0.15..0.36), blooming seamlessly on hover/drag.
                let breath = seam_breath(info.anim_time);
                let idle_glow = 0.15 + 0.21 * breath;
                let steady_idle = !resize_hot
                    && self.motion.edge_hover < 0.01
                    && self.motion.edge_drag < 0.01
                    && self.motion.ai_pulse < 0.02;
                if steady_idle && feather > 0 {
                    let band = feather + 3 * s;
                    let y_pad = (4 * s).min(height / 8);
                    let side_h = height.saturating_sub(2 * y_pad);
                    let (sx, sy, sw, sh) = match visual_dock {
                        InspectorDock::Bottom => (0, 0, width, band.min(height)),
                        InspectorDock::Right => (0, y_pad, band.min(width), side_h),
                        InspectorDock::Left => {
                            (width.saturating_sub(band), y_pad, band.min(width), side_h)
                        }
                        InspectorDock::Float => (0, 0, 0, 0),
                    };
                    if let Some((rx, ry, rw, rh, base_pixels)) =
                        snapshot_panel_rect(&panel, sx, sy, sw, sh)
                    {
                        let kind = BreathingSeamKind::DockEdge {
                            dock: visual_dock,
                            feather,
                            scale: s,
                            accent: pal.accent,
                        };
                        paint_breathing_seam(&mut panel, kind, info.anim_time);
                        self.breathing_seams.push(BreathingSeam {
                            x: rx,
                            y: ry,
                            w: rw,
                            h: rh,
                            base_pixels,
                            kind,
                        });
                    }
                } else {
                    let edge_intensity = if self.motion.ticked_by_host {
                        idle_glow
                            + (1.0 - idle_glow) * self.motion.edge_hover
                            + 0.42 * self.motion.edge_drag
                    } else if resize_hot {
                        if self.panel_resize.is_some() {
                            1.42
                        } else {
                            1.0
                        }
                    } else {
                        idle_glow
                    };
                    if edge_intensity > 0.01 {
                        draw_dock_edge_glow(
                            &mut panel,
                            visual_dock,
                            feather,
                            s,
                            pal.accent,
                            edge_intensity,
                        );
                    }
                }
                if self.motion.ai_pulse > 0.02 {
                    let ai_col = if self.motion.ai_pulse_ok {
                        pal.ok
                    } else {
                        pal.err
                    };
                    draw_dock_edge_glow(
                        &mut panel,
                        visual_dock,
                        feather,
                        s,
                        ai_col,
                        0.68 * self.motion.ai_pulse,
                    );
                }
            }
        }

        self.layout.hits.push((drawer_rect, HitTarget::DrawerBody));
        *out_panel = panel;
    }

    #[allow(clippy::too_many_arguments)]
    fn render_search_bar(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad_x = 8 * s;

        let bar_op = if self.glass_opacity <= 0.005 {
            0.0
        } else {
            (self.glass_opacity + 0.04).min(1.0)
        };
        hud::fill_rect_argb(
            panel,
            x,
            y,
            w,
            h,
            crate::theme::scale_alpha_f32(pal.header_bg, bar_op),
        );

        let btn_h = 12 * s;
        let btn_y = y + 3 * s;
        let close_w = 13 * s;
        let close_x = x + w.saturating_sub(pad_x + close_w);
        self.draw_icon_button(
            panel,
            ox,
            oy,
            close_x,
            btn_y,
            close_w,
            btn_h,
            StudioIcon::Close,
            s,
            false,
            HitTarget::CloseSearch,
        );

        let mut right_edge = close_x.saturating_sub(3 * s);
        let has_step_nav = matches!(self.tab, InspectorTab::Capsule | InspectorTab::Graph);
        if has_step_nav {
            let nav_w = 13 * s;
            let next_x = right_edge.saturating_sub(nav_w);
            let prev_x = next_x.saturating_sub(nav_w + 2 * s);
            self.draw_icon_button(
                panel,
                ox,
                oy,
                prev_x,
                btn_y,
                nav_w,
                btn_h,
                StudioIcon::ChevronLeft,
                s,
                false,
                HitTarget::SearchPrev,
            );
            self.draw_icon_button(
                panel,
                ox,
                oy,
                next_x,
                btn_y,
                nav_w,
                btn_h,
                StudioIcon::ChevronRight,
                s,
                false,
                HitTarget::SearchNext,
            );
            right_edge = prev_x.saturating_sub(4 * s);
        }

        let has_query = !self.search.query.trim().is_empty();
        let badge = if !has_query {
            String::new()
        } else if has_step_nav && self.layout.search_total > 0 {
            format!(
                "{}/{}",
                self.layout.search_current, self.layout.search_total
            )
        } else if self.layout.search_total > 0 {
            format!("{} hit", self.layout.search_total)
        } else {
            "0".to_owned()
        };
        if !badge.is_empty() {
            let bw = (badge.len() as u32) * char_w + 4 * s;
            let bx = right_edge.saturating_sub(bw);
            let bcol = if self.layout.search_total > 0 {
                pal.accent
            } else {
                pal.err
            };
            hud::draw_text_argb(
                panel,
                &badge,
                bx + 2 * s,
                btn_y + 2 * s,
                s,
                badge.len(),
                bcol,
            );
            right_edge = bx.saturating_sub(4 * s);
        }

        let box_x = x + pad_x;
        let box_w = right_edge.saturating_sub(box_x);
        if box_w < 36 * s {
            return;
        }
        let box_rect = Rect {
            x: ox + box_x,
            y: oy + btn_y,
            w: box_w,
            h: btn_h,
        };
        blend_rect_argb(
            panel,
            box_x,
            btn_y,
            box_w,
            btn_h,
            crate::theme::scale_alpha(pal.card_bg, 3, 5),
        );
        if self.search.focused {
            draw_tapered_h(
                panel,
                box_x,
                btn_y + btn_h.saturating_sub(s),
                box_w,
                s,
                pal.accent,
            );
        }
        draw_icon(
            panel,
            box_x + 4 * s,
            btn_y + btn_h.saturating_sub(7 * s) / 2,
            s,
            pal.accent,
            StudioIcon::Search,
        );

        let text_x = box_x + 14 * s;
        let max_cols = (box_w.saturating_sub(18 * s) / char_w).max(4) as usize;
        if self.search.query.is_empty() {
            let placeholder = match self.tab {
                InspectorTab::Capsule => "find in capsule...",
                InspectorTab::Graph if self.graph_ui.pane_mode == super::GraphPaneMode::Kernel => {
                    "find in kernel..."
                }
                InspectorTab::Graph => "find nodes & params...",
                InspectorTab::Debug => "filter preview nodes...",
                InspectorTab::Session => "filter timeline...",
            };
            hud::draw_text_argb(
                panel,
                placeholder,
                text_x,
                btn_y + 2 * s,
                s,
                max_cols,
                pal.muted,
            );
            if self.search.focused {
                hud::fill_rect_argb(panel, text_x, btn_y + 2 * s, s, 8 * s, pal.accent);
            }
        } else {
            let chars: Vec<char> = self.search.query.chars().collect();
            let cur = self.search.cursor.min(chars.len());
            let mut win_start = 0usize;
            while win_start < cur {
                let slice: String = chars[win_start..cur].iter().collect();
                if hud::str_display_cols(&slice) < max_cols {
                    break;
                }
                win_start += 1;
            }
            let visible_str: String = chars[win_start..].iter().collect();
            hud::draw_text_argb(
                panel,
                &visible_str,
                text_x,
                btn_y + 2 * s,
                s,
                max_cols,
                pal.ivory,
            );
            if self.search.focused {
                let before_cur: String = chars[win_start..cur].iter().collect();
                let caret_cols = hud::str_display_cols(&before_cur).min(max_cols) as u32;
                hud::fill_rect_argb(
                    panel,
                    text_x + caret_cols * char_w,
                    btn_y + 2 * s,
                    s,
                    8 * s,
                    pal.accent,
                );
            }
        }
        self.layout.hits.push((box_rect, HitTarget::SearchInputBox));
    }
}
