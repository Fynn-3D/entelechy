//! Structured record/struct parameter capsule and nested field row renderers
//! for the `GRAPH` parameter pane.

use entelechy_kernel::Value;
use entelechy_stage::hud;

use super::super::helpers::{
    component_label, format_f64, format_float, scalar_fill_ratio, value_differs_from_default,
};
use super::super::render::{blend_rect_argb, draw_micro_triangle, draw_tapered_h, draw_tapered_v};
use super::super::{CollapsedEdgeSide, HitTarget, Inspector, Rect};

impl Inspector {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_record_capsule(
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
        let expanded = self.graph_ui.expanded_records.contains(rec_key);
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
    pub(super) fn render_record_field_row(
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
        let is_editing = self.graph_ui.param_edit.as_ref().is_some_and(|e| {
            e.node.as_deref() == node_opt
                && e.name == parent_name
                && e.record_field == Some(field_idx)
        });
        let is_scrubbing = self.graph_ui.scrub.as_ref().is_some_and(|d| {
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

        if let Some(edit) = &self.graph_ui.param_edit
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
            let active = self.graph_ui.scrub.as_ref().is_some_and(|d| {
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
}
