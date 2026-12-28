//! Reusable Studio chrome controls: pane splitters, collapsed edges,
//! trackless hover scrollbars, theme/opacity/dock/maximize buttons.

use super::*;

impl Inspector {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::inspector) fn draw_pane_splitter(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        wide: bool,
        kind: SplitterKind,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let hit_rect = if wide {
            Rect {
                x: ox + x,
                y: oy + y,
                w: w.max(6 * s),
                h,
            }
        } else {
            Rect {
                x: ox + x,
                y: oy + y,
                w,
                h: h.max(6 * s),
            }
        };
        let dragging = self.splitter_drag.is_some_and(|d| d.kind == kind);
        let hovered = self
            .hover_pos
            .is_some_and(|(hx, hy)| hit_rect.contains(hx, hy));
        let hot = dragging || hovered;
        // Secondary feathered aurora seam: slimmer and softer than the primary
        // outer dock edge, breathing calmly when idle (0.16..0.38) and blooming
        // smoothly on hover/drag with zero sharp 1px hard line.
        let breath = seam_breath(self.last_anim_time);
        let idle_glow = 0.16 + 0.22 * breath;
        let steady_idle = !hot && self.motion.splitter_hot < 0.01;
        if steady_idle {
            let pad = 4 * s;
            let (sx, sy, sw, sh) = if wide {
                let div_x = x + w / 2;
                let rx0 = div_x.saturating_sub(pad);
                let rx1 = div_x.saturating_add(pad + 1).min(panel.width);
                (rx0, y, rx1.saturating_sub(rx0), h)
            } else {
                let div_y = y + h / 2;
                let ry0 = div_y.saturating_sub(pad);
                let ry1 = div_y.saturating_add(pad + 1).min(panel.height);
                (x, ry0, w, ry1.saturating_sub(ry0))
            };
            let kind = BreathingSeamKind::PaneSplitter {
                x,
                y,
                w,
                h,
                wide,
                scale: s,
                accent: pal.accent,
            };
            if let Some((rx, ry, rw, rh, base_pixels)) = snapshot_panel_rect(panel, sx, sy, sw, sh)
            {
                paint_breathing_seam(panel, kind, self.last_anim_time);
                self.breathing_seams.push(BreathingSeam {
                    x: rx,
                    y: ry,
                    w: rw,
                    h: rh,
                    base_pixels,
                    kind,
                });
            } else {
                paint_breathing_seam(panel, kind, self.last_anim_time);
            }
        } else {
            let hot_t = if self.motion.ticked_by_host {
                self.motion.splitter_hot
            } else if hot {
                1.0
            } else {
                0.0
            };
            let intensity =
                idle_glow + (1.0 - idle_glow) * hot_t + if dragging { 0.22 } else { 0.0 };
            draw_feathered_splitter_seam(panel, x, y, w, h, wide, pal.accent, intensity, hot_t, s);
        }

        if wide {
            // Hover-only soft feathered bidirectional fold chevrons flanking the center grab zone
            // (zero hard rectangular button box; center grab zone remains unobstructed).
            if hovered && !dragging && h >= 56 * s {
                let mid_y = y + h / 2;
                let btn_w = w.max(10 * s);
                let btn_h = 14 * s;
                let bx = x + w.saturating_sub(btn_w) / 2;
                let first_y = mid_y.saturating_sub(16 * s + btn_h / 2);
                let second_y = mid_y + 16 * s - btn_h / 2;
                for (by, dir, side) in [
                    (first_y, CollapsedEdgeSide::Right, PaneCollapse::First),
                    (second_y, CollapsedEdgeSide::Left, PaneCollapse::Second),
                ] {
                    let b_rect = Rect {
                        x: ox + bx,
                        y: oy + by,
                        w: btn_w,
                        h: btn_h,
                    };
                    let b_hov = self
                        .hover_pos
                        .is_some_and(|(hx, hy)| b_rect.contains(hx, hy));
                    draw_soft_chevron(
                        panel,
                        bx + btn_w / 2,
                        by + btn_h / 2,
                        2.4 * s as f32,
                        dir,
                        pal.accent,
                        pal.ivory,
                        if b_hov { 1.05 } else { 0.62 },
                        s,
                    );
                    self.layout
                        .hits
                        .push((b_rect, HitTarget::SplitterFold { kind, side }));
                }
            }
        } else {
            if hovered && !dragging && w >= 56 * s {
                let mid_x = x + w / 2;
                let btn_w = 14 * s;
                let btn_h = h.max(10 * s);
                let by = y + h.saturating_sub(btn_h) / 2;
                let first_x = mid_x.saturating_sub(16 * s + btn_w / 2);
                let second_x = mid_x + 16 * s - btn_w / 2;
                for (bx, dir, side) in [
                    (first_x, CollapsedEdgeSide::Bottom, PaneCollapse::First),
                    (second_x, CollapsedEdgeSide::Top, PaneCollapse::Second),
                ] {
                    let b_rect = Rect {
                        x: ox + bx,
                        y: oy + by,
                        w: btn_w,
                        h: btn_h,
                    };
                    let b_hov = self
                        .hover_pos
                        .is_some_and(|(hx, hy)| b_rect.contains(hx, hy));
                    draw_soft_chevron(
                        panel,
                        bx + btn_w / 2,
                        by + btn_h / 2,
                        2.4 * s as f32,
                        dir,
                        pal.accent,
                        pal.ivory,
                        if b_hov { 1.05 } else { 0.62 },
                        s,
                    );
                    self.layout
                        .hits
                        .push((b_rect, HitTarget::SplitterFold { kind, side }));
                }
            }
        }
        self.layout
            .hits
            .push((hit_rect, HitTarget::PaneSplitter { kind, wide }));
    }

    /// Renders a slim, soft inward-feathered collapsed pane edge (matching the
    /// outer dock edge's velvety aurora at Secondary scale, with zero sharp 1px
    /// border) plus a breathing anti-aliased feathered fold chevron centered on
    /// the seam.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::inspector) fn draw_collapsed_pane_edge(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        side: CollapsedEdgeSide,
        has_status: bool,
        target: HitTarget,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));

        if !hovered {
            let cx = x + w / 2;
            let cy = y + h / 2;
            let cpad = 7 * s;
            let ux0 = x.min(cx.saturating_sub(cpad));
            let uy0 = y.min(cy.saturating_sub(cpad));
            let ux1 = x.saturating_add(w).max(cx.saturating_add(cpad + 1));
            let uy1 = y.saturating_add(h).max(cy.saturating_add(cpad + 1));
            let kind = BreathingSeamKind::CollapsedEdge {
                x,
                y,
                w,
                h,
                side,
                scale: s,
                accent: pal.accent,
                ivory: pal.ivory,
                has_status,
            };
            if let Some((rx, ry, rw, rh, base_pixels)) = snapshot_panel_rect(
                panel,
                ux0,
                uy0,
                ux1.saturating_sub(ux0),
                uy1.saturating_sub(uy0),
            ) {
                paint_breathing_seam(panel, kind, self.last_anim_time);
                self.breathing_seams.push(BreathingSeam {
                    x: rx,
                    y: ry,
                    w: rw,
                    h: rh,
                    base_pixels,
                    kind,
                });
            } else {
                paint_breathing_seam(panel, kind, self.last_anim_time);
            }
        } else {
            draw_feathered_collapsed_seam(panel, x, y, w, h, side, pal.accent, 1.0, 1.0, s);
            let nudge = s;
            let (cx, cy) = match side {
                CollapsedEdgeSide::Left => (x + w / 2 + nudge, y + h / 2),
                CollapsedEdgeSide::Right => (x + w / 2 - nudge.min(w / 2), y + h / 2),
                CollapsedEdgeSide::Top => (x + w / 2, y + h / 2 + nudge),
                CollapsedEdgeSide::Bottom => (x + w / 2, y + h / 2 - nudge.min(h / 2)),
            };
            draw_soft_chevron(
                panel,
                cx,
                cy,
                2.5 * s as f32,
                side,
                pal.accent,
                pal.ivory,
                1.05,
                s,
            );
        }
        self.layout.hits.push((rect, target));
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::inspector) fn draw_scrollbar(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        h: u32,
        total: usize,
        visible: usize,
        scroll: usize,
        inverted: bool,
        kind: ScrollKind,
        s: u32,
    ) {
        if total <= visible || h <= 10 * s {
            return;
        }
        let pal = self.theme.palette();
        let max_scroll = total.saturating_sub(visible).max(1);
        let clamped = scroll.min(max_scroll);
        let top_pos = if inverted {
            max_scroll.saturating_sub(clamped)
        } else {
            clamped
        };
        let thumb_h = ((visible as u32 * h) / total as u32).clamp(12 * s, h);
        let travel = h.saturating_sub(thumb_h);
        let thumb_y_local = y + ((top_pos as u32 * travel) / max_scroll as u32);

        // Generous 10*s interactive hit target around the seamless overlay scrollbar.
        let hit_rect = Rect {
            x: ox + x.saturating_sub(4 * s),
            y: oy + y,
            w: 10 * s,
            h,
        };
        let dragging = self.scroll_drag.is_some_and(|d| d.kind == kind);
        let hovered = self
            .hover_pos
            .is_some_and(|(hx, hy)| hit_rect.contains(hx, hy));
        let vis = if dragging {
            1.0
        } else if self.motion.ticked_by_host {
            if hovered {
                self.motion.scroll_vis.max(0.25)
            } else {
                self.motion.scroll_vis
            }
        } else if hovered {
            1.0
        } else {
            0.0
        };

        if vis > 0.04 {
            draw_tapered_v(
                panel,
                x + s / 2,
                y,
                (2 * s).max(1),
                h,
                crate::theme::scale_alpha_f32(0x24FF_FFFF, vis),
            );
            let (tw, tx, thumb_col) = if dragging {
                (3 * s, x, crate::theme::scale_alpha(pal.accent, 7, 8))
            } else {
                (
                    (2 * s).max(1),
                    x + s / 2,
                    crate::theme::scale_alpha_f32(pal.ivory, 0.28 + 0.50 * vis),
                )
            };
            draw_tapered_v(panel, tx, thumb_y_local, tw, thumb_h, thumb_col);
        } else {
            // Idle scrollbar: zero track box, whisper-soft 1*s tapered ghost line.
            draw_tapered_v(
                panel,
                x + s,
                thumb_y_local,
                s,
                thumb_h,
                crate::theme::scale_alpha(pal.muted, 1, 4),
            );
        }

        self.layout.scrollbars.push(ScrollbarMetrics {
            kind,
            track: hit_rect,
            thumb_y: oy + thumb_y_local,
            thumb_h,
            max_scroll,
            inverted,
        });
        self.layout
            .hits
            .push((hit_rect, HitTarget::Scrollbar(kind)));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_theme_button(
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
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        if hovered {
            blend_rect_argb(
                panel,
                x,
                y,
                w,
                h,
                crate::theme::scale_alpha(pal.btn_hover_bg, 2, 3),
            );
            draw_tapered_h(
                panel,
                x,
                y + h.saturating_sub(s),
                w,
                s,
                crate::theme::scale_alpha(pal.accent, 3, 4),
            );
        }

        // Two-tone 7x7 skin gem preview: cosmos base + accent primary + secondary highlight.
        let ix = x + 3 * s;
        let iy = y + 3 * s;
        hud::fill_rect_argb(panel, ix, iy, 7 * s, 7 * s, pal.cosmos_bg | 0xFF00_0000);
        hud::fill_rect_argb(panel, ix, iy + 3 * s, 4 * s, 4 * s, pal.accent);
        hud::fill_rect_argb(panel, ix + 3 * s, iy, 4 * s, 4 * s, pal.secondary);
        hud::fill_rect_argb(panel, ix + 2 * s, iy + 2 * s, 3 * s, 3 * s, pal.accent);
        self.layout.hits.push((rect, HitTarget::CycleTheme));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_opacity_slider(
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
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let dragging = self.opacity_drag.is_some();
        let hovered = dragging || self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        if hovered {
            blend_rect_argb(
                panel,
                x,
                y,
                w,
                h,
                crate::theme::scale_alpha(pal.btn_hover_bg, 2, 3),
            );
        }
        let pad = 2 * s;
        let track_x = x + pad;
        let track_w = w.saturating_sub(pad * 2).max(4 * s);
        let track_y = y + h.saturating_sub(2 * s) / 2;
        draw_tapered_h(panel, track_x, track_y, track_w, 2 * s, 0x2AFF_FFFF);

        let frac = ((self.glass_opacity - super::MIN_GLASS_OPACITY)
            / (1.0 - super::MIN_GLASS_OPACITY))
            .clamp(0.0, 1.0);
        let fill_w = ((track_w as f32) * frac).round() as u32;
        let fill_col = if hovered {
            pal.accent
        } else {
            crate::theme::scale_alpha(pal.ivory, 3, 5)
        };
        if fill_w > 0 {
            blend_rect_argb(panel, track_x, track_y, fill_w, 2 * s, fill_col);
        }
        let pip_h = if hovered { 7 * s } else { 5 * s };
        let pip_w = 2 * s;
        let pip_x = track_x
            + fill_w
                .saturating_sub(pip_w / 2)
                .min(track_w.saturating_sub(pip_w));
        let pip_y = y + h.saturating_sub(pip_h) / 2;
        blend_rect_argb(
            panel,
            pip_x,
            pip_y,
            pip_w,
            pip_h,
            if hovered { pal.ivory } else { fill_col },
        );
        self.layout.hits.push((rect, HitTarget::GlassOpacity));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_maximize_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        maximized: bool,
        cutout_bg: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if maximized {
            if hovered {
                Some(crate::theme::scale_alpha(pal.row_sel_bg, 5, 6))
            } else {
                Some(crate::theme::scale_alpha(pal.btn_accent_bg, 1, 2))
            }
        } else if hovered {
            Some(crate::theme::scale_alpha(pal.btn_hover_bg, 2, 3))
        } else {
            None
        };
        let ink = if maximized {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.muted
        };
        if let Some(fill) = bg {
            blend_rect_argb(panel, x, y, w, h, fill);
        }
        if maximized {
            draw_tapered_h(
                panel,
                x,
                y + h.saturating_sub(s),
                w,
                s,
                crate::theme::scale_alpha(pal.accent, 3, 4),
            );
        }

        let ix = x + 3 * s;
        let iy = y + 3 * s;
        if maximized {
            hud::stroke_rect_argb(panel, ix + 2 * s, iy, 5 * s, 5 * s, s, ink);
            hud::fill_rect_argb(panel, ix, iy + 2 * s, 5 * s, 5 * s, cutout_bg);
            hud::stroke_rect_argb(panel, ix, iy + 2 * s, 5 * s, 5 * s, s, ink);
        } else {
            hud::stroke_rect_argb(panel, ix, iy, 7 * s, 7 * s, s, ink);
            hud::fill_rect_argb(panel, ix + s, iy + s, 5 * s, s, ink);
        }
        self.layout.hits.push((rect, HitTarget::ToggleMaximize));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_dock_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        mode: InspectorDock,
        active: bool,
        cutout_bg: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if active {
            if hovered {
                Some(crate::theme::scale_alpha(pal.row_sel_bg, 5, 6))
            } else {
                Some(crate::theme::scale_alpha(pal.btn_accent_bg, 1, 2))
            }
        } else if hovered {
            Some(crate::theme::scale_alpha(pal.btn_hover_bg, 2, 3))
        } else {
            None
        };
        let ink = if active {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.muted
        };
        if let Some(fill) = bg {
            blend_rect_argb(panel, x, y, w, h, fill);
        }
        if active {
            draw_tapered_h(
                panel,
                x,
                y + h.saturating_sub(s),
                w,
                s,
                crate::theme::scale_alpha(pal.accent, 3, 4),
            );
        }

        // Minimalist 7x7 geometric dock icon inside the 13x13 button.
        let ix = x + 3 * s;
        let iy = y + 3 * s;
        let iw = 7 * s;
        let ih = 7 * s;
        hud::stroke_rect_argb(panel, ix, iy, iw, ih, s, ink);
        match mode {
            InspectorDock::Left => {
                hud::fill_rect_argb(panel, ix + s, iy + s, 2 * s, 5 * s, ink);
            }
            InspectorDock::Bottom => {
                hud::fill_rect_argb(panel, ix + s, iy + 4 * s, 5 * s, 2 * s, ink);
            }
            InspectorDock::Right => {
                hud::fill_rect_argb(panel, ix + 4 * s, iy + s, 2 * s, 5 * s, ink);
            }
            InspectorDock::Float => {
                hud::fill_rect_argb(panel, ix + 2 * s, iy + 2 * s, 4 * s, 4 * s, cutout_bg);
                hud::stroke_rect_argb(panel, ix + 2 * s, iy + 2 * s, 4 * s, 4 * s, s, ink);
                hud::fill_rect_argb(panel, ix + 2 * s, iy + 2 * s, 4 * s, s, ink);
            }
        }
        self.layout.hits.push((rect, HitTarget::SetDock(mode)));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_dock_blend_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        overlay: bool,
        cutout_bg: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if overlay {
            if hovered {
                Some(crate::theme::scale_alpha(pal.row_sel_bg, 5, 6))
            } else {
                Some(crate::theme::scale_alpha(pal.btn_accent_bg, 1, 2))
            }
        } else if hovered {
            Some(crate::theme::scale_alpha(pal.btn_hover_bg, 2, 3))
        } else {
            None
        };
        let ink = if overlay {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.muted
        };
        if let Some(fill) = bg {
            blend_rect_argb(panel, x, y, w, h, fill);
        }
        if overlay {
            draw_tapered_h(
                panel,
                x,
                y + h.saturating_sub(s),
                w,
                s,
                crate::theme::scale_alpha(pal.accent, 3, 4),
            );
        }

        // 7x7 geometric icon:
        // - Overlay: full-frame Player canvas with translucent overlapping drawer layer
        // - Split: two separated side-by-side non-overlapping panes
        let ix = x + 3 * s;
        let iy = y + 3 * s;
        if overlay {
            hud::stroke_rect_argb(panel, ix, iy, 7 * s, 7 * s, s, ink);
            hud::fill_rect_argb(panel, ix + 2 * s, iy + 2 * s, 5 * s, 5 * s, cutout_bg);
            hud::stroke_rect_argb(panel, ix + 2 * s, iy + 2 * s, 5 * s, 5 * s, s, ink);
            hud::fill_rect_argb(panel, ix + 4 * s, iy + 4 * s, 2 * s, 2 * s, ink);
        } else {
            hud::stroke_rect_argb(panel, ix, iy, 3 * s, 7 * s, s, ink);
            hud::stroke_rect_argb(panel, ix + 4 * s, iy, 3 * s, 7 * s, s, ink);
        }
        self.layout.hits.push((rect, HitTarget::ToggleDockBlend));
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::inspector) fn draw_button(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        label: &str,
        s: u32,
        accent: bool,
        target: HitTarget,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let rect = Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        };
        let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
        let bg = if accent {
            if hovered {
                Some(crate::theme::scale_alpha_f32(
                    pal.row_sel_bg,
                    self.mist_alpha(0.42, 0.82),
                ))
            } else {
                Some(crate::theme::scale_alpha_f32(
                    pal.btn_accent_bg,
                    self.mist_alpha(0.24, 0.58),
                ))
            }
        } else if hovered {
            Some(crate::theme::scale_alpha_f32(
                pal.btn_hover_bg,
                self.mist_alpha(0.34, 0.72),
            ))
        } else {
            let rest_a = self.mist_alpha(0.0, 0.28);
            (rest_a > 0.02).then(|| crate::theme::scale_alpha_f32(pal.btn_bg, rest_a))
        };
        let ink = if accent {
            pal.accent
        } else if hovered {
            pal.ivory
        } else {
            pal.text
        };
        if let Some(fill) = bg {
            blend_rect_argb(panel, x, y, w, h, fill);
        }
        if accent {
            draw_tapered_h(
                panel,
                x,
                y + h.saturating_sub(s),
                w,
                s,
                crate::theme::scale_alpha(pal.accent, 3, 4),
            );
        } else if hovered {
            draw_tapered_h(
                panel,
                x,
                y + h.saturating_sub(s),
                w,
                s,
                crate::theme::scale_alpha(pal.border_accent, 1, 2),
            );
        }
        let text_w = (label.len() as u32 * cell_w * s).min(w.saturating_sub(2 * s));
        let tx = x + w.saturating_sub(text_w) / 2;
        let ty = y + h.saturating_sub(7 * s) / 2;
        hud::draw_text_argb(panel, label, tx, ty, s, label.len(), ink);
        self.layout.hits.push((rect, target));
    }
}
