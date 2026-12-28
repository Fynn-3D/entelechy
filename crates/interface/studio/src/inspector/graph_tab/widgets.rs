//! Parameter capsule and widget renderers for the `GRAPH` Houdini parameter pane
//! (float capsules, int steppers, enum pills/dropdowns, flag/vec chips, XY/dir
//! badges, and matrix capsules).

use entelechy_kernel::Value;
use entelechy_stage::hud;

use super::super::helpers::{
    component_label, flag_option_mask, format_f64, format_float, scalar_fill_ratio,
};
use super::super::icons::StudioIcon;
use super::super::render::{blend_rect_argb, blend_word_argb, draw_micro_triangle, draw_tapered_h};
use super::super::{CollapsedEdgeSide, HitTarget, Inspector, Rect};

impl Inspector {
    /// parameters: subtle translucent trough, whisper-soft proportion glow, crisp
    /// `2*s` bottom progress filament + jewel tip, and right-aligned tabular readout
    /// cleanly separated above the filament.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_float_capsule(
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
        let active = self.graph_ui.scrub.as_ref().is_some_and(|d| {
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
    pub(super) fn render_discrete_int_control(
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

        let active =
            self.graph_ui.scrub.as_ref().is_some_and(|d| {
                d.node.as_deref() == node && d.name == name && d.component.is_none()
            });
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
    pub(super) fn render_vec_chips(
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
            let active = self.graph_ui.scrub.as_ref().is_some_and(|d| {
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
    pub(super) fn draw_xy_mini_badge(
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
    pub(super) fn draw_dir_mini_badge(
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
    pub(super) fn render_matrix_capsule(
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
}

/// Formats a continuous `Float` / `Double` readout according to declarative
/// semantic widget hints (`percent`, `angle` / `deg`, `rad`, or plain numeric),
/// returning `(label, fill_ratio, optional_compass_dial_radians)`.
pub(super) fn format_float_semantic(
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
