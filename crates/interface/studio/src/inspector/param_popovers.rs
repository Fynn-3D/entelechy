//! Seamless floating glass popovers for the Studio Parameter Pane:
//! - Enum / options Dropdown selector (with keyboard navigation, live filter,
//!   wheel scrolling, and automatic flip-above near the bottom edge).
//! - True-color HSV + Alpha + Quick Swatch + `#HEX` Color Picker (live 60 FPS
//!   drag for scene parameters, atomic commit on release for node literals).

use entelechy_kernel::Value;
use entelechy_session::Session;
use entelechy_stage::hud;

use super::helpers::{
    backspace_at, current_node_param_value, current_param_value, delete_at, format_hex_rgba,
    insert_at, matrix_cells, parse_hex_rgba, rgba_to_value, value_to_dir3, value_to_rgba,
    value_to_xy,
};
use super::hints::FooterHint;
use super::param_math_popovers::{DirSpherePopover, MatrixPopover, XyPadPopover, place_popover};
use super::render::{blend_rect_argb, draw_tapered_h, draw_tapered_v, feather_rect_edges};
use super::tool_tab::TOOL_SWATCHES;
use super::{Inspector, InspectorAction, InspectorCursor, InspectorMouseButton, Rect};

const MAX_DROPDOWN_VISIBLE: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColorDragZone {
    Sv,
    Hue,
    Alpha,
}

#[derive(Clone, Debug)]
pub(super) struct DropdownPopover {
    pub(super) node: Option<String>,
    pub(super) name: String,
    pub(super) anchor: Rect,
    pub(super) options: Vec<(String, i32)>,
    pub(super) selected_value: i32,
    pub(super) highlight_idx: usize,
    pub(super) scroll: usize,
    pub(super) filter: String,
    pub(super) panel_rect: Rect,
    pub(super) item_rects: Vec<(Rect, i32)>,
}

impl DropdownPopover {
    pub(super) fn filtered(&self) -> Vec<(String, i32)> {
        let q = self.filter.trim().to_ascii_lowercase();
        if q.is_empty() {
            return self.options.clone();
        }
        self.options
            .iter()
            .filter(|(label, val)| {
                label.to_ascii_lowercase().contains(&q) || val.to_string().contains(&q)
            })
            .cloned()
            .collect()
    }

    fn ensure_highlight_visible(&mut self, len: usize) {
        if len == 0 {
            self.highlight_idx = 0;
            self.scroll = 0;
            return;
        }
        self.highlight_idx = self.highlight_idx.min(len - 1);
        let vis = len.min(MAX_DROPDOWN_VISIBLE);
        if self.highlight_idx < self.scroll {
            self.scroll = self.highlight_idx;
        } else if self.highlight_idx >= self.scroll + vis {
            self.scroll = self.highlight_idx + 1 - vis;
        }
        let max_scroll = len.saturating_sub(vis);
        if self.scroll > max_scroll {
            self.scroll = max_scroll;
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct ColorPickerPopover {
    pub(super) node: Option<String>,
    pub(super) name: String,
    pub(super) anchor: Rect,
    pub(super) has_alpha: bool,
    pub(super) is_double: bool,
    pub(super) original_rgba: [f32; 4],
    pub(super) h: f32,
    pub(super) s: f32,
    pub(super) v: f32,
    pub(super) a: f32,
    pub(super) drag: Option<ColorDragZone>,
    pub(super) hex_editing: bool,
    pub(super) hex_input: String,
    pub(super) hex_cursor: usize,
    pub(super) panel_rect: Rect,
    pub(super) sv_rect: Rect,
    pub(super) hue_rect: Rect,
    pub(super) alpha_rect: Option<Rect>,
    pub(super) orig_rect: Rect,
    pub(super) hex_rect: Rect,
    pub(super) swatch_rects: Vec<(Rect, [u8; 3])>,
}

impl ColorPickerPopover {
    pub(super) fn current_rgba(&self) -> [f32; 4] {
        let [r, g, b] = hsv_to_rgb(self.h, self.s, self.v);
        [r, g, b, self.a]
    }

    pub(super) fn current_value(&self) -> Value {
        rgba_to_value(self.current_rgba(), self.has_alpha, self.is_double)
    }

    fn set_from_rgba(&mut self, rgba: [f32; 4]) {
        let (h, s, v) = rgb_to_hsv(rgba[0], rgba[1], rgba[2]);
        if s > 0.002 {
            self.h = h;
        }
        self.s = s;
        self.v = v;
        self.a = rgba[3].clamp(0.0, 1.0);
        if !self.hex_editing {
            self.hex_input = format_hex_rgba(self.current_rgba(), self.has_alpha);
            self.hex_cursor = self.hex_input.chars().count();
        }
    }

    fn sync_hex_text(&mut self) {
        self.hex_input = format_hex_rgba(self.current_rgba(), self.has_alpha);
        self.hex_cursor = self.hex_input.chars().count();
    }
}

#[derive(Clone, Debug)]
pub(super) enum ParamPopover {
    Dropdown(DropdownPopover),
    Color(ColorPickerPopover),
    XyPad(XyPadPopover),
    DirSphere(DirSpherePopover),
    Matrix(MatrixPopover),
}

pub(super) fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let r = r.clamp(0.0, 1.0);
    let g = g.clamp(0.0, 1.0);
    let b = b.clamp(0.0, 1.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let h = if delta < 1e-5 {
        0.0
    } else if (max - r).abs() < 1e-5 {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if (max - g).abs() < 1e-5 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };
    let s = if max < 1e-5 { 0.0 } else { delta / max };
    (h.rem_euclid(360.0), s.clamp(0.0, 1.0), max.clamp(0.0, 1.0))
}

pub(super) fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(360.0);
    let s = s.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0).rem_euclid(2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = if h < 60.0 {
        (c, x, 0.0)
    } else if h < 120.0 {
        (x, c, 0.0)
    } else if h < 180.0 {
        (0.0, c, x)
    } else if h < 240.0 {
        (0.0, x, c)
    } else if h < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    [
        (r + m).clamp(0.0, 1.0),
        (g + m).clamp(0.0, 1.0),
        (b + m).clamp(0.0, 1.0),
    ]
}

#[inline]
fn rgb_to_argb_u32(r: f32, g: f32, b: f32) -> u32 {
    let rb = (r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let gb = (g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let bb = (b.clamp(0.0, 1.0) * 255.0).round() as u32;
    0xFF00_0000 | (rb << 16) | (gb << 8) | bb
}

impl Inspector {
    pub(super) fn popover_wants_keyboard(&self) -> bool {
        self.open && self.tab == super::InspectorTab::Graph && self.graph_ui.param_popover.is_some()
    }

    pub(super) fn popover_is_dragging(&self) -> bool {
        matches!(
            &self.graph_ui.param_popover,
            Some(ParamPopover::Color(cp)) if cp.drag.is_some()
        ) || matches!(
            &self.graph_ui.param_popover,
            Some(ParamPopover::XyPad(xy)) if xy.dragging
        ) || matches!(
            &self.graph_ui.param_popover,
            Some(ParamPopover::DirSphere(ds)) if ds.dragging
        ) || matches!(
            &self.graph_ui.param_popover,
            Some(ParamPopover::Matrix(mp)) if mp.drag.is_some()
        )
    }

    pub(super) fn popover_cursor_hint(&self, hx: u32, hy: u32) -> Option<InspectorCursor> {
        let pop = self.graph_ui.param_popover.as_ref()?;
        match pop {
            ParamPopover::Dropdown(dd) => dd
                .panel_rect
                .contains(hx, hy)
                .then_some(InspectorCursor::Default),
            ParamPopover::Color(cp) => {
                if cp.drag.is_some() {
                    return Some(InspectorCursor::Crosshair);
                }
                if cp.sv_rect.contains(hx, hy)
                    || cp.hue_rect.contains(hx, hy)
                    || cp.alpha_rect.is_some_and(|r| r.contains(hx, hy))
                {
                    return Some(InspectorCursor::Crosshair);
                }
                cp.panel_rect
                    .contains(hx, hy)
                    .then_some(InspectorCursor::Default)
            }
            ParamPopover::XyPad(_) | ParamPopover::DirSphere(_) | ParamPopover::Matrix(_) => {
                self.math_popover_cursor_hint(hx, hy)
            }
        }
    }

    pub(super) fn popover_hover_hint(&self, hx: u32, hy: u32) -> Option<FooterHint> {
        let pop = self.graph_ui.param_popover.as_ref()?;
        match pop {
            ParamPopover::Dropdown(dd) => {
                if !dd.panel_rect.contains(hx, hy) {
                    return None;
                }
                Some(FooterHint::active(
                    dd.name.to_ascii_uppercase(),
                    "click or Enter to pick · Up/Down/wheel · type to filter · Esc close",
                ))
            }
            ParamPopover::Color(cp) => {
                if !cp.panel_rect.contains(hx, hy) && cp.drag.is_none() {
                    return None;
                }
                if cp.orig_rect.contains(hx, hy) {
                    return Some(FooterHint::active(
                        "REVERT",
                        "click to restore color before opening picker",
                    ));
                }
                if cp.hex_rect.contains(hx, hy) || cp.hex_editing {
                    return Some(FooterHint::active(
                        "HEX COLOR",
                        "click to type #RRGGBB (or #RRGGBBAA) · Enter apply",
                    ));
                }
                Some(FooterHint::active(
                    cp.name.to_ascii_uppercase(),
                    "drag SV / Hue / Alpha live · click swatch · Esc close",
                ))
            }
            ParamPopover::XyPad(_) | ParamPopover::DirSphere(_) | ParamPopover::Matrix(_) => {
                self.math_popover_hover_hint(hx, hy)
            }
        }
    }

    /// Returns live node-local popover preview value while a Color / XY / Dir / Matrix
    /// popover is actively open for `(node_id, name)`.
    pub(super) fn active_popover_node_preview(&self, node_id: &str, name: &str) -> Option<Value> {
        match &self.graph_ui.param_popover {
            Some(ParamPopover::Color(cp))
                if cp.node.as_deref() == Some(node_id) && cp.name == name =>
            {
                Some(cp.current_value())
            }
            Some(ParamPopover::XyPad(xy))
                if xy.node.as_deref() == Some(node_id) && xy.name == name =>
            {
                Some(xy.current_value())
            }
            Some(ParamPopover::DirSphere(ds))
                if ds.node.as_deref() == Some(node_id) && ds.name == name =>
            {
                Some(ds.current_value())
            }
            Some(ParamPopover::Matrix(mp))
                if mp.node.as_deref() == Some(node_id) && mp.name == name =>
            {
                mp.current_value()
            }
            _ => None,
        }
    }

    /// Whether a dropdown popover is currently open for `(node, name)`.
    pub(super) fn is_dropdown_open_for(&self, node: Option<&str>, name: &str) -> bool {
        matches!(
            &self.graph_ui.param_popover,
            Some(ParamPopover::Dropdown(dd)) if dd.node.as_deref() == node && dd.name == name
        )
    }

    /// Whether a color picker popover is currently open for `(node, name)`.
    pub(super) fn is_color_popover_open_for(&self, node: Option<&str>, name: &str) -> bool {
        matches!(
            &self.graph_ui.param_popover,
            Some(ParamPopover::Color(cp)) if cp.node.as_deref() == node && cp.name == name
        )
    }

    pub(super) fn open_dropdown_popover(
        &mut self,
        node: Option<String>,
        name: String,
        options: Vec<(String, i32)>,
        anchor: Rect,
        session: &Session,
    ) {
        if self.is_dropdown_open_for(node.as_deref(), &name) {
            self.graph_ui.param_popover = None;
            self.bump();
            return;
        }
        let cur_val = match node.as_deref() {
            Some(nid) => current_node_param_value(session, nid, &name),
            None => current_param_value(session, &name),
        };
        let selected_value = match cur_val {
            Some(Value::Int(i)) => i,
            Some(Value::Long(l)) => l.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
            _ => options.first().map(|(_, v)| *v).unwrap_or(0),
        };
        let highlight_idx = options
            .iter()
            .position(|(_, v)| *v == selected_value)
            .unwrap_or(0);
        let mut dd = DropdownPopover {
            node,
            name,
            anchor,
            options,
            selected_value,
            highlight_idx,
            scroll: 0,
            filter: String::new(),
            panel_rect: Rect::default(),
            item_rects: Vec::new(),
        };
        let len = dd.options.len();
        dd.ensure_highlight_visible(len);
        self.graph_ui.param_edit = None;
        self.graph_ui.scrub = None;
        self.session_ui.cmd_focused = false;
        self.search.focused = false;
        self.graph_ui.param_popover = Some(ParamPopover::Dropdown(dd));
        self.bump();
    }

    pub(super) fn open_color_popover(
        &mut self,
        node: Option<String>,
        name: String,
        anchor: Rect,
        session: &Session,
    ) {
        if self.is_color_popover_open_for(node.as_deref(), &name) {
            self.graph_ui.param_popover = None;
            self.bump();
            return;
        }
        let cur_val = match node.as_deref() {
            Some(nid) => current_node_param_value(session, nid, &name),
            None => current_param_value(session, &name),
        };
        let Some((rgba, has_alpha, is_double)) = cur_val.as_ref().and_then(value_to_rgba) else {
            return;
        };
        let (h, s, v) = rgb_to_hsv(rgba[0], rgba[1], rgba[2]);
        let hex_input = format_hex_rgba(rgba, has_alpha);
        let hex_cursor = hex_input.chars().count();
        self.graph_ui.param_edit = None;
        self.graph_ui.scrub = None;
        self.session_ui.cmd_focused = false;
        self.search.focused = false;
        self.graph_ui.param_popover = Some(ParamPopover::Color(ColorPickerPopover {
            node,
            name,
            anchor,
            has_alpha,
            is_double,
            original_rgba: rgba,
            h,
            s,
            v,
            a: rgba[3].clamp(0.0, 1.0),
            drag: None,
            hex_editing: false,
            hex_input,
            hex_cursor,
            panel_rect: Rect::default(),
            sv_rect: Rect::default(),
            hue_rect: Rect::default(),
            alpha_rect: None,
            orig_rect: Rect::default(),
            hex_rect: Rect::default(),
            swatch_rects: Vec::new(),
        }));
        self.bump();
    }

    fn apply_int_choice(
        &mut self,
        node: Option<&str>,
        name: &str,
        value: i32,
        session: &mut Session,
    ) -> InspectorAction {
        let cur = match node {
            Some(nid) => current_node_param_value(session, nid, name),
            None => current_param_value(session, name),
        };
        let next = match cur {
            Some(Value::Long(_)) => Value::Long(i64::from(value)),
            _ => Value::Int(value),
        };
        if let Some(nid) = node {
            let out = self.graph.set_node_literal_param(session, nid, name, next);
            self.finish_graph_edit(out)
        } else if session.set_param(name, next.clone()).is_ok() {
            self.bump();
            InspectorAction::ParamChanged {
                name: name.to_owned(),
                value: next,
            }
        } else {
            self.bump();
            InspectorAction::Consumed
        }
    }

    pub(super) fn apply_popover_value(
        &mut self,
        node: Option<&str>,
        name: &str,
        val: Value,
        commit_node: bool,
        session: &mut Session,
    ) -> InspectorAction {
        if let Some(nid) = node {
            if commit_node {
                let out = self.graph.set_node_literal_param(session, nid, name, val);
                self.finish_graph_edit(out)
            } else {
                self.bump();
                InspectorAction::Consumed
            }
        } else if session.set_param(name, val.clone()).is_ok() {
            self.bump();
            InspectorAction::ParamChanged {
                name: name.to_owned(),
                value: val,
            }
        } else {
            self.bump();
            InspectorAction::Consumed
        }
    }

    fn apply_color_value(
        &mut self,
        node: Option<&str>,
        name: &str,
        val: Value,
        commit_node: bool,
        session: &mut Session,
    ) -> InspectorAction {
        self.apply_popover_value(node, name, val, commit_node, session)
    }

    /// Renders the active floating glass Parameter Popover on top of the drawer body.
    pub(super) fn render_active_param_popover(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        s: u32,
    ) {
        if self.tab != super::InspectorTab::Graph
            || self.graph_ui.pane_mode != super::GraphPaneMode::Params
            || self.graph_ui.params_collapsed
            || self.graph_ui.param_popover.is_none()
        {
            return;
        }
        let Some(mut pop) = self.graph_ui.param_popover.take() else {
            return;
        };
        match &mut pop {
            ParamPopover::Dropdown(dd) => {
                self.render_dropdown_popover(panel, ox, oy, s, dd);
            }
            ParamPopover::Color(cp) => {
                self.render_color_popover(panel, ox, oy, s, cp);
            }
            ParamPopover::XyPad(xy) => {
                self.render_xy_popover(panel, ox, oy, s, xy);
            }
            ParamPopover::DirSphere(ds) => {
                self.render_dir_popover(panel, ox, oy, s, ds);
            }
            ParamPopover::Matrix(mp) => {
                self.render_matrix_popover(panel, ox, oy, s, mp);
            }
        }
        self.graph_ui.param_popover = Some(pop);
    }

    pub(super) fn popover_surface_bg(&self) -> u32 {
        let pal = self.theme.palette();
        // Maintain floating readability over 0% sheer glass while still breathing
        // with translucent glass character.
        let alpha = self.glass_opacity.clamp(0.82, 0.96);
        crate::theme::scale_alpha_f32(pal.glass_bg, alpha)
    }

    fn render_dropdown_popover(
        &self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        s: u32,
        dd: &mut DropdownPopover,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let filtered = dd.filtered();
        dd.ensure_highlight_visible(filtered.len());

        let vis_rows = filtered.len().clamp(1, MAX_DROPDOWN_VISIBLE) as u32;
        let row_h = 16 * s;
        let filter_h = if dd.filter.is_empty() { 0 } else { 15 * s };
        let pad = 3 * s;

        let longest_chars = filtered
            .iter()
            .map(|(lbl, v)| lbl.chars().count() + v.to_string().len() + 3)
            .max()
            .unwrap_or(10) as u32;
        let ideal_w = (longest_chars * char_w + 22 * s)
            .max(dd.anchor.w)
            .max(120 * s);
        let max_w = panel.width.saturating_sub(8 * s).max(60 * s);
        let pop_w = ideal_w.min(max_w);
        let pop_h = (filter_h + vis_rows * row_h + pad * 2)
            .min(panel.height.saturating_sub(8 * s).max(24 * s));

        let (px, py) = place_popover(
            dd.anchor,
            (ox, oy),
            (pop_w, pop_h),
            (panel.width, panel.height),
            s,
        );

        dd.panel_rect = Rect {
            x: ox + px,
            y: oy + py,
            w: pop_w,
            h: pop_h,
        };
        dd.item_rects.clear();

        // Soft floating ambient halo + translucent glass body + tapered accent filaments.
        let halo = 2 * s;
        blend_rect_argb(
            panel,
            px.saturating_sub(halo),
            py.saturating_sub(halo),
            pop_w + halo * 2,
            pop_h + halo * 2,
            0x3600_0000,
        );
        let bg = self.popover_surface_bg();
        blend_rect_argb(panel, px, py, pop_w, pop_h, bg);
        feather_rect_edges(panel, px, py, pop_w, pop_h, 2 * s, 0x0000_0000);
        draw_tapered_h(
            panel,
            px + 3 * s,
            py,
            pop_w.saturating_sub(6 * s),
            s,
            crate::theme::scale_alpha(pal.accent, 3, 5),
        );
        draw_tapered_h(
            panel,
            px + 3 * s,
            py + pop_h.saturating_sub(s),
            pop_w.saturating_sub(6 * s),
            s,
            crate::theme::scale_alpha(pal.accent, 2, 5),
        );

        let mut cy = py + pad;
        if !dd.filter.is_empty() {
            let ftxt = format!("/{}", dd.filter);
            let fcols = (pop_w.saturating_sub(12 * s) / char_w).max(4) as usize;
            hud::draw_text_argb(panel, &ftxt, px + 6 * s, cy + 3 * s, s, fcols, pal.accent);
            draw_tapered_h(
                panel,
                px + 5 * s,
                cy + filter_h.saturating_sub(s),
                pop_w.saturating_sub(10 * s),
                s,
                crate::theme::scale_alpha(pal.accent, 1, 3),
            );
            cy += filter_h;
        }

        if filtered.is_empty() {
            let cols = (pop_w.saturating_sub(12 * s) / char_w).max(4) as usize;
            hud::draw_text_argb(
                panel,
                "no match",
                px + 6 * s,
                cy + 4 * s,
                s,
                cols,
                pal.muted,
            );
            return;
        }

        let has_scroll = filtered.len() > MAX_DROPDOWN_VISIBLE;
        let inner_w = if has_scroll {
            pop_w.saturating_sub(10 * s)
        } else {
            pop_w.saturating_sub(6 * s)
        };
        let end = (dd.scroll + MAX_DROPDOWN_VISIBLE).min(filtered.len());
        for (vis_i, (label, val)) in filtered[dd.scroll..end].iter().enumerate() {
            let abs_i = dd.scroll + vis_i;
            if cy + row_h > py + pop_h {
                break;
            }
            let ix = px + 3 * s;
            let row_rect = Rect {
                x: ox + ix,
                y: oy + cy,
                w: inner_w,
                h: row_h,
            };
            let is_selected = *val == dd.selected_value;
            let is_hot = abs_i == dd.highlight_idx
                || self
                    .hover_pos
                    .is_some_and(|(hx, hy)| row_rect.contains(hx, hy));

            if is_selected {
                blend_rect_argb(
                    panel,
                    ix,
                    cy,
                    inner_w,
                    row_h,
                    crate::theme::scale_alpha(pal.row_sel_bg, 3, 4),
                );
                draw_tapered_v(
                    panel,
                    ix,
                    cy + 2 * s,
                    2 * s,
                    row_h.saturating_sub(4 * s),
                    pal.accent,
                );
            } else if is_hot {
                blend_rect_argb(
                    panel,
                    ix,
                    cy,
                    inner_w,
                    row_h,
                    crate::theme::scale_alpha(pal.row_hover_bg, 3, 4),
                );
                draw_tapered_v(
                    panel,
                    ix,
                    cy + 3 * s,
                    s,
                    row_h.saturating_sub(6 * s),
                    crate::theme::scale_alpha(pal.accent, 2, 3),
                );
            }

            let val_txt = format!("{val}");
            let val_w = (val_txt.len() as u32) * char_w;
            let show_val = inner_w >= val_w + 38 * s;
            let text_right = if show_val {
                ix + inner_w.saturating_sub(val_w + 7 * s)
            } else {
                ix + inner_w.saturating_sub(4 * s)
            };
            let tx = ix + 6 * s;
            let ty = cy + row_h.saturating_sub(7 * s) / 2;
            let cols = (text_right.saturating_sub(tx) / char_w).max(2) as usize;
            let ink = if is_selected {
                pal.accent
            } else if is_hot {
                pal.ivory
            } else {
                pal.text
            };
            hud::draw_text_argb(panel, label, tx, ty, s, cols, ink);
            if show_val {
                let vx = ix + inner_w.saturating_sub(val_w + 4 * s);
                hud::draw_text_argb(
                    panel,
                    &val_txt,
                    vx,
                    ty,
                    s,
                    val_txt.len(),
                    crate::theme::scale_alpha(pal.muted, 3, 4),
                );
            }
            dd.item_rects.push((row_rect, *val));
            cy += row_h;
        }

        if has_scroll {
            let track_y = py + pad + filter_h;
            let track_h = (vis_rows * row_h).max(12 * s);
            let thumb_h = ((track_h as usize * MAX_DROPDOWN_VISIBLE) / filtered.len())
                .max((12 * s) as usize) as u32;
            let max_scroll = filtered.len().saturating_sub(MAX_DROPDOWN_VISIBLE).max(1);
            let travel = track_h.saturating_sub(thumb_h);
            let thumb_y = track_y + ((travel as usize * dd.scroll) / max_scroll) as u32;
            draw_tapered_v(
                panel,
                px + pop_w.saturating_sub(4 * s),
                thumb_y,
                2 * s,
                thumb_h,
                crate::theme::scale_alpha(pal.accent, 2, 3),
            );
        }
    }

    fn render_color_popover(
        &self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        s: u32,
        cp: &mut ColorPickerPopover,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;

        let pad = 6 * s;
        let gap = 5 * s;
        let pop_w = (168 * s).min(panel.width.saturating_sub(8 * s).max(116 * s));
        let inner_w = pop_w.saturating_sub(pad * 2);
        let hue_h = 10 * s;
        let alpha_band = if cp.has_alpha { hue_h + gap } else { 0 };
        let swatch_h = 10 * s;
        let footer_h = 15 * s;
        let chrome_h = pad * 2 + hue_h + alpha_band + swatch_h + footer_h + gap * 3;
        let max_pop_h = panel.height.saturating_sub(8 * s).max(80 * s);
        let sv_h = (74 * s).min(max_pop_h.saturating_sub(chrome_h).max(28 * s));
        let pop_h = (chrome_h + sv_h).min(max_pop_h);

        let (px, py) = place_popover(
            cp.anchor,
            (ox, oy),
            (pop_w, pop_h),
            (panel.width, panel.height),
            s,
        );

        cp.panel_rect = Rect {
            x: ox + px,
            y: oy + py,
            w: pop_w,
            h: pop_h,
        };

        // Floating glass shell + subtle soft halo + tapered accent hairlines.
        let halo = 2 * s;
        blend_rect_argb(
            panel,
            px.saturating_sub(halo),
            py.saturating_sub(halo),
            pop_w + halo * 2,
            pop_h + halo * 2,
            0x3A00_0000,
        );
        blend_rect_argb(panel, px, py, pop_w, pop_h, self.popover_surface_bg());
        feather_rect_edges(panel, px, py, pop_w, pop_h, 2 * s, 0x0000_0000);
        draw_tapered_h(
            panel,
            px + 4 * s,
            py,
            pop_w.saturating_sub(8 * s),
            s,
            crate::theme::scale_alpha(pal.accent, 3, 5),
        );
        draw_tapered_h(
            panel,
            px + 4 * s,
            py + pop_h.saturating_sub(s),
            pop_w.saturating_sub(8 * s),
            s,
            crate::theme::scale_alpha(pal.accent, 2, 5),
        );

        let ix = px + pad;
        let mut cy = py + pad;

        // 1. 2D Saturation × Value (SV) field — fast branch-free hue interpolation.
        let [hr, hg, hb] = hsv_to_rgb(cp.h, 1.0, 1.0);
        let sv_x0 = ix.min(panel.width) as usize;
        let sv_y0 = cy.min(panel.height) as usize;
        let sv_x1 = ix.saturating_add(inner_w).min(panel.width) as usize;
        let sv_y1 = cy.saturating_add(sv_h).min(panel.height) as usize;
        let rw = sv_x1.saturating_sub(sv_x0);
        let rh = sv_y1.saturating_sub(sv_y0);
        let stride = panel.width as usize;
        if rw > 0 && rh > 0 {
            let inv_w = 1.0 / (rw.saturating_sub(1).max(1) as f32);
            let inv_h = 1.0 / (rh.saturating_sub(1).max(1) as f32);
            for ly in 0..rh {
                let v_scaled = (1.0 - ly as f32 * inv_h) * 255.0;
                let row_base = (sv_y0 + ly) * stride + sv_x0;
                for lx in 0..rw {
                    let sat = lx as f32 * inv_w;
                    let inv_s = 1.0 - sat;
                    let r = ((inv_s + sat * hr) * v_scaled).round() as u32;
                    let g = ((inv_s + sat * hg) * v_scaled).round() as u32;
                    let b = ((inv_s + sat * hb) * v_scaled).round() as u32;
                    panel.pixels[row_base + lx] = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                }
            }
        }
        cp.sv_rect = Rect {
            x: ox + ix,
            y: oy + cy,
            w: inner_w,
            h: sv_h,
        };
        // Double-ring SV reticle crosshair.
        let rx = ix + ((inner_w.saturating_sub(1) as f32) * cp.s).round() as u32;
        let ry = cy + ((sv_h.saturating_sub(1) as f32) * (1.0 - cp.v)).round() as u32;
        let half = 3 * s;
        hud::stroke_rect_argb(
            panel,
            rx.saturating_sub(half),
            ry.saturating_sub(half),
            half * 2 + s,
            half * 2 + s,
            s,
            0xDD08_0810,
        );
        hud::stroke_rect_argb(
            panel,
            rx.saturating_sub(half.saturating_sub(s)),
            ry.saturating_sub(half.saturating_sub(s)),
            half.saturating_sub(s) * 2 + s,
            half.saturating_sub(s) * 2 + s,
            s,
            0xFFFF_FFFF,
        );
        cy += sv_h + gap;

        // 2. Smooth Rainbow Hue Strip (cache-linear row 0 render + memcpy rows 1..h).
        let hx0 = ix.min(panel.width) as usize;
        let hx1 = ix.saturating_add(inner_w).min(panel.width) as usize;
        let hy0 = cy.min(panel.height) as usize;
        let hy1 = cy.saturating_add(hue_h).min(panel.height) as usize;
        let hw = hx1.saturating_sub(hx0);
        if hw > 0 && hy1 > hy0 {
            let inv_hw = 360.0 / (hw.saturating_sub(1).max(1) as f32);
            let src_start = hy0 * stride + hx0;
            for lx in 0..hw {
                let [r, g, b] = hsv_to_rgb(lx as f32 * inv_hw, 1.0, 1.0);
                panel.pixels[src_start + lx] = rgb_to_argb_u32(r, g, b);
            }
            let src_end = src_start + hw;
            for y in (hy0 + 1)..hy1 {
                panel
                    .pixels
                    .copy_within(src_start..src_end, y * stride + hx0);
            }
        }
        let h_pip_x = ix
            + ((inner_w.saturating_sub(2 * s) as f32) * (cp.h / 360.0).clamp(0.0, 1.0)).round()
                as u32;
        hud::fill_rect_argb(
            panel,
            h_pip_x.saturating_sub(s),
            cy.saturating_sub(s),
            4 * s,
            hue_h + 2 * s,
            0xCC0A_0A14,
        );
        hud::fill_rect_argb(panel, h_pip_x, cy, 2 * s, hue_h, 0xFFFF_FFFF);
        cp.hue_rect = Rect {
            x: ox + ix,
            y: oy + cy,
            w: inner_w,
            h: hue_h,
        };
        cy += hue_h + gap;

        // 3. Optional Alpha Strip (`Vec4` / `DVec4` colors): precompute the two
        // checkerboard row patterns once across `hw` instead of per-pixel float math.
        let curr_rgba = cp.current_rgba();
        if cp.has_alpha {
            let ay0 = cy.min(panel.height) as usize;
            let ay1 = cy.saturating_add(hue_h).min(panel.height) as usize;
            let chk = (4 * s).max(2) as usize;
            if hw > 0 && ay1 > ay0 {
                let inv_hw = 1.0 / (hw.saturating_sub(1).max(1) as f32);
                let mut even_row = Vec::with_capacity(hw);
                let mut odd_row = Vec::with_capacity(hw);
                for lx in 0..hw {
                    let alpha = lx as f32 * inv_hw;
                    let inv_a = 1.0 - alpha;
                    let cr = curr_rgba[0] * alpha;
                    let cg = curr_rgba[1] * alpha;
                    let cb = curr_rgba[2] * alpha;
                    let light =
                        rgb_to_argb_u32(cr + 0.36 * inv_a, cg + 0.36 * inv_a, cb + 0.36 * inv_a);
                    let dark =
                        rgb_to_argb_u32(cr + 0.18 * inv_a, cg + 0.18 * inv_a, cb + 0.18 * inv_a);
                    if (lx / chk).is_multiple_of(2) {
                        even_row.push(light);
                        odd_row.push(dark);
                    } else {
                        even_row.push(dark);
                        odd_row.push(light);
                    }
                }
                for y in ay0..ay1 {
                    let src = if ((y - ay0) / chk).is_multiple_of(2) {
                        even_row.as_slice()
                    } else {
                        odd_row.as_slice()
                    };
                    let dst_start = y * stride + hx0;
                    panel.pixels[dst_start..dst_start + hw].copy_from_slice(src);
                }
            }
            let a_pip_x =
                ix + ((inner_w.saturating_sub(2 * s) as f32) * cp.a.clamp(0.0, 1.0)).round() as u32;
            hud::fill_rect_argb(
                panel,
                a_pip_x.saturating_sub(s),
                cy.saturating_sub(s),
                4 * s,
                hue_h + 2 * s,
                0xCC0A_0A14,
            );
            hud::fill_rect_argb(panel, a_pip_x, cy, 2 * s, hue_h, 0xFFFF_FFFF);
            cp.alpha_rect = Some(Rect {
                x: ox + ix,
                y: oy + cy,
                w: inner_w,
                h: hue_h,
            });
            cy += hue_h + gap;
        } else {
            cp.alpha_rect = None;
        }

        // 4. 12-Color Studio Swatch Strip.
        cp.swatch_rects.clear();
        let sw_count = TOOL_SWATCHES.len() as u32;
        let sw_gap = 2 * s;
        let sw_w = inner_w
            .saturating_sub(sw_gap * (sw_count - 1))
            .checked_div(sw_count)
            .unwrap_or(8 * s)
            .max(4 * s);
        for (idx, rgb) in TOOL_SWATCHES.iter().enumerate() {
            let sx = ix + idx as u32 * (sw_w + sw_gap);
            if sx + sw_w > ix + inner_w + s {
                break;
            }
            let col = 0xFF00_0000
                | (u32::from(rgb[0]) << 16)
                | (u32::from(rgb[1]) << 8)
                | u32::from(rgb[2]);
            hud::fill_rect_argb(panel, sx, cy, sw_w, swatch_h, col);
            let sw_rect = Rect {
                x: ox + sx,
                y: oy + cy,
                w: sw_w,
                h: swatch_h,
            };
            let matches = (curr_rgba[0] - f32::from(rgb[0]) / 255.0).abs() < 0.03
                && (curr_rgba[1] - f32::from(rgb[1]) / 255.0).abs() < 0.03
                && (curr_rgba[2] - f32::from(rgb[2]) / 255.0).abs() < 0.03;
            let hovered = self
                .hover_pos
                .is_some_and(|(hx, hy)| sw_rect.contains(hx, hy));
            if matches || hovered {
                hud::stroke_rect_argb(panel, sx, cy, sw_w, swatch_h, s, 0xFFFF_FFFF);
            }
            cp.swatch_rects.push((sw_rect, *rgb));
        }
        cy += swatch_h + gap;

        // 5. Bottom Footer: [ orig | curr ] preview pill + clickable `#HEX` input capsule.
        let prev_half = 18 * s;
        let orig_col = rgb_to_argb_u32(
            cp.original_rgba[0],
            cp.original_rgba[1],
            cp.original_rgba[2],
        );
        let curr_col = rgb_to_argb_u32(curr_rgba[0], curr_rgba[1], curr_rgba[2]);
        hud::fill_rect_argb(panel, ix, cy, prev_half, footer_h, orig_col);
        hud::fill_rect_argb(panel, ix + prev_half, cy, prev_half, footer_h, curr_col);
        cp.orig_rect = Rect {
            x: ox + ix,
            y: oy + cy,
            w: prev_half,
            h: footer_h,
        };
        if self
            .hover_pos
            .is_some_and(|(hx, hy)| cp.orig_rect.contains(hx, hy))
        {
            hud::stroke_rect_argb(panel, ix, cy, prev_half, footer_h, s, pal.ivory);
        }

        let hex_x = ix + prev_half * 2 + 6 * s;
        let hex_w = (ix + inner_w).saturating_sub(hex_x).max(40 * s);
        cp.hex_rect = Rect {
            x: ox + hex_x,
            y: oy + cy,
            w: hex_w,
            h: footer_h,
        };
        let hex_hov = self
            .hover_pos
            .is_some_and(|(hx, hy)| cp.hex_rect.contains(hx, hy));
        blend_rect_argb(
            panel,
            hex_x,
            cy,
            hex_w,
            footer_h,
            if cp.hex_editing {
                crate::theme::scale_alpha(pal.input_bg, 5, 6)
            } else if hex_hov {
                crate::theme::scale_alpha(pal.row_hover_bg, 2, 3)
            } else {
                crate::theme::scale_alpha(pal.track_bg, 1, 2)
            },
        );
        draw_tapered_h(
            panel,
            hex_x,
            cy + footer_h.saturating_sub(s),
            hex_w,
            s,
            if cp.hex_editing || hex_hov {
                pal.accent
            } else {
                0x28FF_FFFF
            },
        );
        let hex_txt = if cp.hex_editing {
            cp.hex_input.clone()
        } else {
            format_hex_rgba(curr_rgba, cp.has_alpha)
        };
        let max_cols = (hex_w.saturating_sub(8 * s) / char_w).max(4) as usize;
        let ty = cy + footer_h.saturating_sub(7 * s) / 2;
        hud::draw_text_argb(
            panel,
            &hex_txt,
            hex_x + 4 * s,
            ty,
            s,
            max_cols,
            if cp.hex_editing { pal.ivory } else { pal.text },
        );
        if cp.hex_editing {
            let caret_col = cp.hex_cursor.min(max_cols);
            let caret_x = hex_x + 4 * s + caret_col as u32 * char_w;
            if caret_x + 2 * s < hex_x + hex_w {
                hud::fill_rect_argb(
                    panel,
                    caret_x,
                    cy + 2 * s,
                    2 * s,
                    footer_h.saturating_sub(4 * s).max(7 * s),
                    pal.accent,
                );
            }
        }
    }

    pub(super) fn popover_on_cursor_moved(
        &mut self,
        px: f64,
        py: f64,
        shift: bool,
        session: &mut Session,
    ) -> Option<InspectorAction> {
        let is_math = matches!(
            self.graph_ui.param_popover,
            Some(ParamPopover::XyPad(_) | ParamPopover::DirSphere(_) | ParamPopover::Matrix(_))
        );
        if is_math {
            return self.math_popover_on_cursor_moved(px, py, shift, session);
        }
        let pop = self.graph_ui.param_popover.as_mut()?;
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;
        match pop {
            ParamPopover::Dropdown(dd) => {
                if !dd.panel_rect.contains(ux, uy) {
                    return None;
                }
                self.hover_pos = Some((ux, uy));
                if let Some(pos) = dd.item_rects.iter().position(|(r, _)| r.contains(ux, uy)) {
                    let next_hi = dd.scroll + pos;
                    if dd.highlight_idx != next_hi {
                        dd.highlight_idx = next_hi;
                        self.bump();
                    }
                }
                Some(InspectorAction::Consumed)
            }
            ParamPopover::Color(cp) => {
                let drag = cp.drag?;
                self.hover_pos = Some((ux, uy));
                match drag {
                    ColorDragZone::Sv => {
                        let w = cp.sv_rect.w.saturating_sub(1).max(1) as f64;
                        let h = cp.sv_rect.h.saturating_sub(1).max(1) as f64;
                        cp.s = ((px - f64::from(cp.sv_rect.x)) / w).clamp(0.0, 1.0) as f32;
                        cp.v = (1.0 - (py - f64::from(cp.sv_rect.y)) / h).clamp(0.0, 1.0) as f32;
                    }
                    ColorDragZone::Hue => {
                        let w = cp.hue_rect.w.saturating_sub(1).max(1) as f64;
                        let t = ((px - f64::from(cp.hue_rect.x)) / w).clamp(0.0, 1.0) as f32;
                        cp.h = (t * 360.0).min(359.9);
                    }
                    ColorDragZone::Alpha => {
                        if let Some(ar) = cp.alpha_rect {
                            let w = ar.w.saturating_sub(1).max(1) as f64;
                            cp.a = ((px - f64::from(ar.x)) / w).clamp(0.0, 1.0) as f32;
                        }
                    }
                }
                cp.hex_editing = false;
                cp.sync_hex_text();
                let node = cp.node.clone();
                let name = cp.name.clone();
                let val = cp.current_value();
                Some(self.apply_color_value(node.as_deref(), &name, val, false, session))
            }
            _ => None,
        }
    }

    pub(super) fn popover_on_mouse_button(
        &mut self,
        px: f64,
        py: f64,
        pressed: bool,
        button: InspectorMouseButton,
        session: &mut Session,
    ) -> Option<InspectorAction> {
        self.graph_ui.param_popover.as_ref()?;
        if matches!(
            self.graph_ui.param_popover,
            Some(ParamPopover::XyPad(_) | ParamPopover::DirSphere(_) | ParamPopover::Matrix(_))
        ) {
            return self.math_popover_on_mouse_button(px, py, pressed, button, session);
        }
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;

        if !pressed {
            if let Some(ParamPopover::Color(cp)) = self.graph_ui.param_popover.as_mut()
                && cp.drag.take().is_some()
            {
                let node = cp.node.clone();
                let name = cp.name.clone();
                let val = cp.current_value();
                return Some(self.apply_color_value(node.as_deref(), &name, val, true, session));
            }
            return None;
        }

        if button == InspectorMouseButton::Right {
            self.graph_ui.param_popover = None;
            self.bump();
            return Some(InspectorAction::Consumed);
        }
        if button != InspectorMouseButton::Left {
            return Some(InspectorAction::Consumed);
        }

        let pop = self.graph_ui.param_popover.take()?;
        match pop {
            ParamPopover::Dropdown(dd) => {
                if let Some((_, val)) = dd.item_rects.iter().find(|(r, _)| r.contains(ux, uy)) {
                    let chosen = *val;
                    return Some(self.apply_int_choice(
                        dd.node.as_deref(),
                        &dd.name,
                        chosen,
                        session,
                    ));
                }
                if dd.panel_rect.contains(ux, uy) {
                    self.graph_ui.param_popover = Some(ParamPopover::Dropdown(dd));
                    self.bump();
                    return Some(InspectorAction::Consumed);
                }
                // Click outside closes the dropdown without leaking to widgets behind it.
                self.bump();
                Some(InspectorAction::Consumed)
            }
            ParamPopover::Color(mut cp) => {
                if !cp.panel_rect.contains(ux, uy) {
                    self.bump();
                    return Some(InspectorAction::Consumed);
                }
                if cp.sv_rect.contains(ux, uy) {
                    let w = cp.sv_rect.w.saturating_sub(1).max(1) as f64;
                    let h = cp.sv_rect.h.saturating_sub(1).max(1) as f64;
                    cp.s = ((px - f64::from(cp.sv_rect.x)) / w).clamp(0.0, 1.0) as f32;
                    cp.v = (1.0 - (py - f64::from(cp.sv_rect.y)) / h).clamp(0.0, 1.0) as f32;
                    cp.drag = Some(ColorDragZone::Sv);
                    cp.hex_editing = false;
                    cp.sync_hex_text();
                    let node = cp.node.clone();
                    let name = cp.name.clone();
                    let val = cp.current_value();
                    self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                    return Some(self.apply_color_value(
                        node.as_deref(),
                        &name,
                        val,
                        false,
                        session,
                    ));
                }
                if cp.hue_rect.contains(ux, uy) {
                    let w = cp.hue_rect.w.saturating_sub(1).max(1) as f64;
                    let t = ((px - f64::from(cp.hue_rect.x)) / w).clamp(0.0, 1.0) as f32;
                    cp.h = (t * 360.0).min(359.9);
                    cp.drag = Some(ColorDragZone::Hue);
                    cp.hex_editing = false;
                    cp.sync_hex_text();
                    let node = cp.node.clone();
                    let name = cp.name.clone();
                    let val = cp.current_value();
                    self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                    return Some(self.apply_color_value(
                        node.as_deref(),
                        &name,
                        val,
                        false,
                        session,
                    ));
                }
                if let Some(ar) = cp.alpha_rect
                    && ar.contains(ux, uy)
                {
                    let w = ar.w.saturating_sub(1).max(1) as f64;
                    cp.a = ((px - f64::from(ar.x)) / w).clamp(0.0, 1.0) as f32;
                    cp.drag = Some(ColorDragZone::Alpha);
                    cp.hex_editing = false;
                    cp.sync_hex_text();
                    let node = cp.node.clone();
                    let name = cp.name.clone();
                    let val = cp.current_value();
                    self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                    return Some(self.apply_color_value(
                        node.as_deref(),
                        &name,
                        val,
                        false,
                        session,
                    ));
                }
                if let Some((_, rgb)) = cp.swatch_rects.iter().find(|(r, _)| r.contains(ux, uy)) {
                    let rgba = [
                        f32::from(rgb[0]) / 255.0,
                        f32::from(rgb[1]) / 255.0,
                        f32::from(rgb[2]) / 255.0,
                        cp.a,
                    ];
                    cp.hex_editing = false;
                    cp.set_from_rgba(rgba);
                    let node = cp.node.clone();
                    let name = cp.name.clone();
                    let val = cp.current_value();
                    self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                    return Some(self.apply_color_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                if cp.orig_rect.contains(ux, uy) {
                    let orig = cp.original_rgba;
                    cp.hex_editing = false;
                    cp.set_from_rgba(orig);
                    let node = cp.node.clone();
                    let name = cp.name.clone();
                    let val = cp.current_value();
                    self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                    return Some(self.apply_color_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                if cp.hex_rect.contains(ux, uy) {
                    cp.hex_editing = true;
                    cp.sync_hex_text();
                    self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                    self.bump();
                    return Some(InspectorAction::Consumed);
                }
                cp.hex_editing = false;
                self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                self.bump();
                Some(InspectorAction::Consumed)
            }
            other => {
                self.graph_ui.param_popover = Some(other);
                None
            }
        }
    }

    pub(super) fn popover_on_wheel(
        &mut self,
        px: f64,
        py: f64,
        steps: i32,
        shift: bool,
        session: &mut Session,
    ) -> Option<InspectorAction> {
        if matches!(
            self.graph_ui.param_popover,
            Some(ParamPopover::XyPad(_) | ParamPopover::DirSphere(_) | ParamPopover::Matrix(_))
        ) {
            return self.math_popover_on_wheel(px, py, steps, shift, session);
        }
        let pop = self.graph_ui.param_popover.as_mut()?;
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;
        match pop {
            ParamPopover::Dropdown(dd) => {
                if !dd.panel_rect.contains(ux, uy) {
                    self.graph_ui.param_popover = None;
                    self.bump();
                    return None;
                }
                let len = dd.filtered().len();
                let max_scroll = len.saturating_sub(MAX_DROPDOWN_VISIBLE);
                let next = if steps > 0 {
                    dd.scroll.saturating_sub(1)
                } else {
                    (dd.scroll + 1).min(max_scroll)
                };
                if next != dd.scroll {
                    dd.scroll = next;
                    self.bump();
                }
                Some(InspectorAction::Consumed)
            }
            ParamPopover::Color(cp) => {
                if !cp.panel_rect.contains(ux, uy) {
                    self.graph_ui.param_popover = None;
                    self.bump();
                    return None;
                }
                if cp.hue_rect.contains(ux, uy) {
                    let delta = if shift { 1.0 } else { 5.0 } * steps as f32;
                    cp.h = (cp.h + delta).rem_euclid(360.0);
                    cp.hex_editing = false;
                    cp.sync_hex_text();
                    let node = cp.node.clone();
                    let name = cp.name.clone();
                    let val = cp.current_value();
                    return Some(self.apply_color_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                if cp.alpha_rect.is_some_and(|r| r.contains(ux, uy)) {
                    let delta = if shift { 0.01 } else { 0.05 } * steps as f32;
                    cp.a = (cp.a + delta).clamp(0.0, 1.0);
                    cp.hex_editing = false;
                    cp.sync_hex_text();
                    let node = cp.node.clone();
                    let name = cp.name.clone();
                    let val = cp.current_value();
                    return Some(self.apply_color_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                Some(InspectorAction::Consumed)
            }
            _ => None,
        }
    }

    /// Synchronizes an open floating popover in place when its backing parameter
    /// is reset or mutated externally, keeping its controls visually in lockstep.
    pub(super) fn sync_popover_value(&mut self, node: Option<&str>, name: &str, value: &Value) {
        let Some(pop) = self.graph_ui.param_popover.as_mut() else {
            return;
        };
        match pop {
            ParamPopover::Dropdown(dd) if dd.node.as_deref() == node && dd.name == name => {
                let v = match value {
                    Value::Int(i) => *i,
                    Value::Long(l) => (*l).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
                    _ => return,
                };
                dd.selected_value = v;
                let filtered = dd.filtered();
                if let Some(pos) = filtered.iter().position(|(_, iv)| *iv == v) {
                    dd.highlight_idx = pos;
                    dd.ensure_highlight_visible(filtered.len());
                }
            }
            ParamPopover::Color(cp) if cp.node.as_deref() == node && cp.name == name => {
                if let Some((rgba, _, _)) = value_to_rgba(value) {
                    cp.hex_editing = false;
                    cp.set_from_rgba(rgba);
                }
            }
            ParamPopover::XyPad(xy) if xy.node.as_deref() == node && xy.name == name => {
                if let Some((x, y)) = value_to_xy(value) {
                    xy.x = x;
                    xy.y = y;
                }
            }
            ParamPopover::DirSphere(ds) if ds.node.as_deref() == node && ds.name == name => {
                if let Some((dir, _)) = value_to_dir3(value) {
                    ds.dir = dir;
                    ds.back_hemi = dir[2] < 0.0;
                }
            }
            ParamPopover::Matrix(mp) if mp.node.as_deref() == node && mp.name == name => {
                if let Some((dim, _, cells)) = matrix_cells(value)
                    && dim == mp.dim
                {
                    mp.editing = None;
                    mp.cells = cells;
                }
            }
            _ => {}
        }
    }

    pub(super) fn popover_on_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        session: &mut Session,
        clipboard_text: Option<String>,
    ) -> Option<InspectorAction> {
        if matches!(
            self.graph_ui.param_popover,
            Some(ParamPopover::XyPad(_) | ParamPopover::DirSphere(_) | ParamPopover::Matrix(_))
        ) {
            return self.math_popover_on_key(key_name, text, shortcut, session, clipboard_text);
        }
        let pop = self.graph_ui.param_popover.take()?;
        match pop {
            ParamPopover::Dropdown(mut dd) => {
                let filtered = dd.filtered();
                match key_name {
                    "Escape" => {
                        if !dd.filter.is_empty() {
                            dd.filter.clear();
                            let len = dd.options.len();
                            dd.highlight_idx = dd
                                .options
                                .iter()
                                .position(|(_, v)| *v == dd.selected_value)
                                .unwrap_or(0);
                            dd.ensure_highlight_visible(len);
                            self.graph_ui.param_popover = Some(ParamPopover::Dropdown(dd));
                        }
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "Enter" => {
                        if let Some((_, val)) = filtered.get(dd.highlight_idx) {
                            let chosen = *val;
                            return Some(self.apply_int_choice(
                                dd.node.as_deref(),
                                &dd.name,
                                chosen,
                                session,
                            ));
                        }
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "ArrowUp" => {
                        if !filtered.is_empty() {
                            dd.highlight_idx = if dd.highlight_idx == 0 {
                                filtered.len() - 1
                            } else {
                                dd.highlight_idx - 1
                            };
                            dd.ensure_highlight_visible(filtered.len());
                        }
                        self.graph_ui.param_popover = Some(ParamPopover::Dropdown(dd));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "ArrowDown" => {
                        if !filtered.is_empty() {
                            dd.highlight_idx = (dd.highlight_idx + 1) % filtered.len();
                            dd.ensure_highlight_visible(filtered.len());
                        }
                        self.graph_ui.param_popover = Some(ParamPopover::Dropdown(dd));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "Home" => {
                        dd.highlight_idx = 0;
                        dd.ensure_highlight_visible(filtered.len());
                        self.graph_ui.param_popover = Some(ParamPopover::Dropdown(dd));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "End" => {
                        dd.highlight_idx = filtered.len().saturating_sub(1);
                        dd.ensure_highlight_visible(filtered.len());
                        self.graph_ui.param_popover = Some(ParamPopover::Dropdown(dd));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "Backspace" => {
                        dd.filter.pop();
                        let len = dd.filtered().len();
                        dd.highlight_idx = 0;
                        dd.scroll = 0;
                        dd.ensure_highlight_visible(len);
                        self.graph_ui.param_popover = Some(ParamPopover::Dropdown(dd));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    _ if !shortcut => {
                        if let Some(typed) = text {
                            let clean: String = typed.chars().filter(|c| !c.is_control()).collect();
                            if !clean.is_empty() {
                                dd.filter.push_str(&clean);
                                let len = dd.filtered().len();
                                dd.highlight_idx = 0;
                                dd.scroll = 0;
                                dd.ensure_highlight_visible(len);
                            }
                        }
                        self.graph_ui.param_popover = Some(ParamPopover::Dropdown(dd));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    _ => {
                        self.graph_ui.param_popover = Some(ParamPopover::Dropdown(dd));
                        Some(InspectorAction::Consumed)
                    }
                }
            }
            ParamPopover::Color(mut cp) => {
                if !cp.hex_editing {
                    if key_name == "Escape" {
                        self.bump();
                        return Some(InspectorAction::Consumed);
                    }
                    if key_name == "Enter" {
                        self.bump();
                        return Some(InspectorAction::Consumed);
                    }
                    self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                    return Some(InspectorAction::Consumed);
                }
                match key_name {
                    "Escape" => {
                        cp.hex_editing = false;
                        cp.sync_hex_text();
                        self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "Enter" => {
                        let raw = cp.hex_input.trim().to_owned();
                        let normalized = if raw.starts_with('#') {
                            raw
                        } else {
                            format!("#{raw}")
                        };
                        if let Some(mut rgba) = parse_hex_rgba(&normalized) {
                            if normalized.len() <= 7 {
                                rgba[3] = cp.a;
                            }
                            cp.hex_editing = false;
                            cp.set_from_rgba(rgba);
                            let node = cp.node.clone();
                            let name = cp.name.clone();
                            let val = cp.current_value();
                            self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                            return Some(self.apply_color_value(
                                node.as_deref(),
                                &name,
                                val,
                                true,
                                session,
                            ));
                        }
                        cp.hex_editing = false;
                        cp.sync_hex_text();
                        self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "Backspace" => {
                        backspace_at(&mut cp.hex_input, &mut cp.hex_cursor);
                        self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "Delete" => {
                        delete_at(&mut cp.hex_input, cp.hex_cursor);
                        self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "ArrowLeft" => {
                        cp.hex_cursor = cp.hex_cursor.saturating_sub(1);
                        self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "ArrowRight" => {
                        cp.hex_cursor = (cp.hex_cursor + 1).min(cp.hex_input.chars().count());
                        self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                        if let Some(clip) = clipboard_text {
                            let clean: String = clip
                                .chars()
                                .filter(|c| *c == '#' || c.is_ascii_hexdigit())
                                .take(9)
                                .collect();
                            if !clean.is_empty() {
                                cp.hex_input = clean;
                                cp.hex_cursor = cp.hex_input.chars().count();
                            }
                        }
                        self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                        cp.hex_input.clear();
                        cp.hex_cursor = 0;
                        self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    _ if !shortcut => {
                        if let Some(typed) = text {
                            let clean: String = typed
                                .chars()
                                .filter(|c| *c == '#' || c.is_ascii_hexdigit())
                                .collect();
                            if !clean.is_empty() && cp.hex_input.len() + clean.len() <= 9 {
                                insert_at(&mut cp.hex_input, &mut cp.hex_cursor, &clean);
                            }
                        }
                        self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    _ => {
                        self.graph_ui.param_popover = Some(ParamPopover::Color(cp));
                        Some(InspectorAction::Consumed)
                    }
                }
            }
            other => {
                self.graph_ui.param_popover = Some(other);
                None
            }
        }
    }

    pub(super) fn popover_insert_ime(&mut self, text: &str) -> bool {
        let Some(pop) = self.graph_ui.param_popover.as_mut() else {
            return false;
        };
        match pop {
            ParamPopover::Dropdown(dd) => {
                let clean: String = text.chars().filter(|c| !c.is_control()).collect();
                if clean.is_empty() {
                    return false;
                }
                dd.filter.push_str(&clean);
                let len = dd.filtered().len();
                dd.highlight_idx = 0;
                dd.scroll = 0;
                dd.ensure_highlight_visible(len);
                self.bump();
                true
            }
            ParamPopover::Color(cp) if cp.hex_editing => {
                let clean: String = text
                    .chars()
                    .filter(|c| *c == '#' || c.is_ascii_hexdigit())
                    .collect();
                if clean.is_empty() || cp.hex_input.len() + clean.len() > 9 {
                    return false;
                }
                insert_at(&mut cp.hex_input, &mut cp.hex_cursor, &clean);
                self.bump();
                true
            }
            ParamPopover::Matrix(mp) if mp.editing.is_some() => {
                if let Some(ed) = &mut mp.editing {
                    let clean: String = text
                        .chars()
                        .filter(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
                        .collect();
                    if !clean.is_empty() && ed.input.len() + clean.len() <= 14 {
                        insert_at(&mut ed.input, &mut ed.cursor, &clean);
                        self.bump();
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }
}
