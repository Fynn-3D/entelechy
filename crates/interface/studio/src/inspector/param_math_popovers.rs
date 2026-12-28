//! Geometric & algebraic floating glass popovers for the Studio Parameter Pane:
//! - 2D XY Touchpad (`Vec2`/`DVec2`/`IVec2`/`LVec2` with `@param(widget = "xy" | "pad")`)
//! - 3D Unit Direction / Normal Sphere (`Vec3`/`DVec3` with `@param(widget = "dir" | "normal")`)
//! - Interactive N×N Matrix Grid (`Mat2/3/4` & `DMat2/3/4` with drag-scrub, click-type,
//!   `Tab` cell advance, and one-click identity/revert).

use entelechy_kernel::Value;
use entelechy_session::Session;
use entelechy_stage::hud;

use super::helpers::{
    backspace_at, current_node_param_value, current_param_value, delete_at, dir3_to_value,
    format_f64, format_float, insert_at, matrix_cells, matrix_from_cells, value_to_dir3,
    value_to_xy, xy_to_value_like,
};
use super::hints::FooterHint;
use super::param_popovers::ParamPopover;
use super::render::{
    blend_rect_argb, blend_word_argb, draw_tapered_h, draw_tapered_v, feather_rect_edges,
};
use super::{Inspector, InspectorAction, InspectorCursor, InspectorMouseButton, Rect};

#[derive(Clone, Debug)]
pub(super) struct XyPadPopover {
    pub(super) node: Option<String>,
    pub(super) name: String,
    pub(super) anchor: Rect,
    pub(super) template: Value,
    pub(super) original: (f64, f64),
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) min_v: f64,
    pub(super) max_v: f64,
    pub(super) dragging: bool,
    pub(super) panel_rect: Rect,
    pub(super) pad_rect: Rect,
    pub(super) zero_rect: Rect,
    pub(super) orig_rect: Rect,
}

impl XyPadPopover {
    pub(super) fn current_value(&self) -> Value {
        xy_to_value_like(self.x, self.y, &self.template).unwrap_or_else(|| self.template.clone())
    }
}

#[derive(Clone, Debug)]
pub(super) struct DirSpherePopover {
    pub(super) node: Option<String>,
    pub(super) name: String,
    pub(super) anchor: Rect,
    pub(super) is_double: bool,
    pub(super) original: [f32; 3],
    pub(super) dir: [f32; 3],
    pub(super) back_hemi: bool,
    pub(super) dragging: bool,
    pub(super) panel_rect: Rect,
    pub(super) sphere_rect: Rect,
    pub(super) hemi_rect: Rect,
    pub(super) orig_rect: Rect,
}

impl DirSpherePopover {
    pub(super) fn current_value(&self) -> Value {
        dir3_to_value(self.dir, self.is_double)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MatrixCellDrag {
    pub(super) cell_idx: usize,
    pub(super) start_x: f64,
    pub(super) start_val: f64,
    pub(super) moved: bool,
}

#[derive(Clone, Debug)]
pub(super) struct MatrixCellEdit {
    pub(super) cell_idx: usize,
    pub(super) input: String,
    pub(super) cursor: usize,
}

#[derive(Clone, Debug)]
pub(super) struct MatrixPopover {
    pub(super) node: Option<String>,
    pub(super) name: String,
    pub(super) anchor: Rect,
    pub(super) dim: usize,
    pub(super) is_double: bool,
    pub(super) original: Vec<f64>,
    pub(super) cells: Vec<f64>,
    pub(super) drag: Option<MatrixCellDrag>,
    pub(super) editing: Option<MatrixCellEdit>,
    pub(super) panel_rect: Rect,
    pub(super) id_rect: Rect,
    pub(super) orig_rect: Rect,
    pub(super) cell_rects: Vec<(Rect, usize)>,
}

impl MatrixPopover {
    pub(super) fn current_value(&self) -> Option<Value> {
        matrix_from_cells(self.dim, self.is_double, &self.cells)
    }

    fn set_identity(&mut self) {
        let d = self.dim;
        self.cells.fill(0.0);
        for i in 0..d {
            self.cells[i * d + i] = 1.0;
        }
    }
}

fn draw_glass_shell(panel: &mut hud::Panel, rect: Rect, bg: u32, accent: u32, s: u32) {
    let (px, py, pop_w, pop_h) = (rect.x, rect.y, rect.w, rect.h);
    let halo = 2 * s;
    blend_rect_argb(
        panel,
        px.saturating_sub(halo),
        py.saturating_sub(halo),
        pop_w + halo * 2,
        pop_h + halo * 2,
        0x3A00_0000,
    );
    blend_rect_argb(panel, px, py, pop_w, pop_h, bg);
    feather_rect_edges(panel, px, py, pop_w, pop_h, 2 * s, 0x0000_0000);
    draw_tapered_h(
        panel,
        px + 4 * s,
        py,
        pop_w.saturating_sub(8 * s),
        s,
        crate::theme::scale_alpha(accent, 3, 5),
    );
    draw_tapered_h(
        panel,
        px + 4 * s,
        py + pop_h.saturating_sub(s),
        pop_w.saturating_sub(8 * s),
        s,
        crate::theme::scale_alpha(accent, 2, 5),
    );
}

pub(super) fn place_popover(
    anchor: Rect,
    origin: (u32, u32),
    pop_size: (u32, u32),
    panel_size: (u32, u32),
    s: u32,
) -> (u32, u32) {
    let (ox, oy) = origin;
    let (pop_w, pop_h) = pop_size;
    let (panel_w, panel_h) = panel_size;
    let margin = 4 * s;
    let anchor_lx = anchor.x.saturating_sub(ox);
    let anchor_ly = anchor.y.saturating_sub(oy);
    let clamped_x = anchor_lx
        .min(panel_w.saturating_sub(pop_w + margin))
        .max(margin);
    let below_y = anchor_ly.saturating_add(anchor.h + 3 * s);
    if below_y.saturating_add(pop_h + margin) <= panel_h {
        return (clamped_x, below_y);
    }
    if anchor_ly >= pop_h + margin {
        return (clamped_x, anchor_ly.saturating_sub(pop_h + 3 * s));
    }
    let anchor_cy = anchor_ly.saturating_add(anchor.h / 2);
    let side_y = anchor_cy
        .saturating_sub(pop_h / 2)
        .min(panel_h.saturating_sub(pop_h + margin))
        .max(margin);
    let right_x = anchor_lx.saturating_add(anchor.w + 6 * s);
    if anchor_lx >= pop_w + 6 * s + margin {
        return (anchor_lx.saturating_sub(pop_w + 6 * s), side_y);
    }
    if right_x.saturating_add(pop_w + margin) <= panel_w {
        return (right_x, side_y);
    }
    (
        clamped_x,
        panel_h.saturating_sub(pop_h + margin).max(margin),
    )
}

#[inline]
fn argb_from_rgba_f32(r: f32, g: f32, b: f32, a: f32) -> u32 {
    let ab = (a.clamp(0.0, 1.0) * 255.0).round() as u32;
    let rb = (r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let gb = (g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let bb = (b.clamp(0.0, 1.0) * 255.0).round() as u32;
    (ab << 24) | (rb << 16) | (gb << 8) | bb
}

impl Inspector {
    pub(super) fn is_xy_popover_open_for(&self, node: Option<&str>, name: &str) -> bool {
        matches!(
            &self.graph_ui.param_popover,
            Some(ParamPopover::XyPad(p)) if p.node.as_deref() == node && p.name == name
        )
    }

    pub(super) fn is_dir_popover_open_for(&self, node: Option<&str>, name: &str) -> bool {
        matches!(
            &self.graph_ui.param_popover,
            Some(ParamPopover::DirSphere(p)) if p.node.as_deref() == node && p.name == name
        )
    }

    pub(super) fn is_matrix_popover_open_for(&self, node: Option<&str>, name: &str) -> bool {
        matches!(
            &self.graph_ui.param_popover,
            Some(ParamPopover::Matrix(p)) if p.node.as_deref() == node && p.name == name
        )
    }

    pub(super) fn open_xy_popover(
        &mut self,
        node: Option<String>,
        name: String,
        anchor: Rect,
        session: &Session,
    ) {
        if self.is_xy_popover_open_for(node.as_deref(), &name) {
            self.graph_ui.param_popover = None;
            self.bump();
            return;
        }
        let cur_val = match node.as_deref() {
            Some(nid) => current_node_param_value(session, nid, &name),
            None => current_param_value(session, &name),
        };
        let Some(template) = cur_val else {
            return;
        };
        let Some((x, y)) = value_to_xy(&template) else {
            return;
        };
        let meta = self.lookup_param_ui_meta(session, node.as_deref(), &name);
        let (min_v, max_v) = if let Some(m) = meta
            && let (Some(lo), Some(hi)) = (m.min, m.max)
            && hi > lo
        {
            (lo, hi)
        } else {
            let extent = x.abs().max(y.abs()).max(1.0);
            let span = if extent <= 1.0 {
                1.0
            } else {
                (extent * 1.5).ceil()
            };
            (-span, span)
        };
        self.graph_ui.param_edit = None;
        self.graph_ui.scrub = None;
        self.session_ui.cmd_focused = false;
        self.search.focused = false;
        self.graph_ui.param_popover = Some(ParamPopover::XyPad(XyPadPopover {
            node,
            name,
            anchor,
            template,
            original: (x, y),
            x,
            y,
            min_v,
            max_v,
            dragging: false,
            panel_rect: Rect::default(),
            pad_rect: Rect::default(),
            zero_rect: Rect::default(),
            orig_rect: Rect::default(),
        }));
        self.bump();
    }

    pub(super) fn open_dir_popover(
        &mut self,
        node: Option<String>,
        name: String,
        anchor: Rect,
        session: &Session,
    ) {
        if self.is_dir_popover_open_for(node.as_deref(), &name) {
            self.graph_ui.param_popover = None;
            self.bump();
            return;
        }
        let cur_val = match node.as_deref() {
            Some(nid) => current_node_param_value(session, nid, &name),
            None => current_param_value(session, &name),
        };
        let Some((dir, is_double)) = cur_val.as_ref().and_then(value_to_dir3) else {
            return;
        };
        self.graph_ui.param_edit = None;
        self.graph_ui.scrub = None;
        self.session_ui.cmd_focused = false;
        self.search.focused = false;
        self.graph_ui.param_popover = Some(ParamPopover::DirSphere(DirSpherePopover {
            node,
            name,
            anchor,
            is_double,
            original: dir,
            dir,
            back_hemi: dir[2] < 0.0,
            dragging: false,
            panel_rect: Rect::default(),
            sphere_rect: Rect::default(),
            hemi_rect: Rect::default(),
            orig_rect: Rect::default(),
        }));
        self.bump();
    }

    pub(super) fn open_matrix_popover(
        &mut self,
        node: Option<String>,
        name: String,
        anchor: Rect,
        session: &Session,
    ) {
        if self.is_matrix_popover_open_for(node.as_deref(), &name) {
            self.graph_ui.param_popover = None;
            self.bump();
            return;
        }
        let cur_val = match node.as_deref() {
            Some(nid) => current_node_param_value(session, nid, &name),
            None => current_param_value(session, &name),
        };
        let Some((dim, is_double, cells)) = cur_val.as_ref().and_then(matrix_cells) else {
            return;
        };
        self.graph_ui.param_edit = None;
        self.graph_ui.scrub = None;
        self.session_ui.cmd_focused = false;
        self.search.focused = false;
        self.graph_ui.param_popover = Some(ParamPopover::Matrix(MatrixPopover {
            node,
            name,
            anchor,
            dim,
            is_double,
            original: cells.clone(),
            cells,
            drag: None,
            editing: None,
            panel_rect: Rect::default(),
            id_rect: Rect::default(),
            orig_rect: Rect::default(),
            cell_rects: Vec::new(),
        }));
        self.bump();
    }

    pub(super) fn render_xy_popover(
        &self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        s: u32,
        xy: &mut XyPadPopover,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad = 6 * s;
        let gap = 5 * s;
        let footer_h = 14 * s;
        let pop_w = (158 * s).min(panel.width.saturating_sub(8 * s).max(112 * s));
        let inner_w = pop_w.saturating_sub(pad * 2);
        let max_pop_h = panel.height.saturating_sub(8 * s).max(80 * s);
        let pad_h = (114 * s).min(
            max_pop_h
                .saturating_sub(pad * 2 + gap + footer_h)
                .max(40 * s),
        );
        let pop_h = (pad * 2 + pad_h + gap + footer_h).min(max_pop_h);
        let (px, py) = place_popover(
            xy.anchor,
            (ox, oy),
            (pop_w, pop_h),
            (panel.width, panel.height),
            s,
        );

        xy.panel_rect = Rect {
            x: ox + px,
            y: oy + py,
            w: pop_w,
            h: pop_h,
        };
        draw_glass_shell(
            panel,
            Rect {
                x: px,
                y: py,
                w: pop_w,
                h: pop_h,
            },
            self.popover_surface_bg(),
            pal.accent,
            s,
        );

        let gx = px + pad;
        let gy = py + pad;
        xy.pad_rect = Rect {
            x: ox + gx,
            y: oy + gy,
            w: inner_w,
            h: pad_h,
        };

        // Recessed translucent 2D Cartesian grid.
        blend_rect_argb(
            panel,
            gx,
            gy,
            inner_w,
            pad_h,
            crate::theme::scale_alpha(pal.track_bg, 2, 3),
        );
        for q in 1..4u32 {
            let vx = gx + (inner_w * q) / 4;
            let hy = gy + (pad_h * q) / 4;
            blend_rect_argb(panel, vx, gy, s, pad_h, 0x18FF_FFFF);
            blend_rect_argb(panel, gx, hy, inner_w, s, 0x18FF_FFFF);
        }

        let span = (xy.max_v - xy.min_v).max(1e-5);
        // Origin axes (when 0 lies within range).
        if xy.min_v <= 0.0 && xy.max_v >= 0.0 {
            let ox_t = ((0.0 - xy.min_v) / span).clamp(0.0, 1.0);
            let oy_t = (1.0 - (0.0 - xy.min_v) / span).clamp(0.0, 1.0);
            let ax_x = gx + ((inner_w.saturating_sub(1) as f64) * ox_t).round() as u32;
            let ax_y = gy + ((pad_h.saturating_sub(1) as f64) * oy_t).round() as u32;
            blend_rect_argb(panel, ax_x, gy, s, pad_h, 0x36FF_FFFF);
            blend_rect_argb(panel, gx, ax_y, inner_w, s, 0x36FF_FFFF);
        }

        // Delicate corner range telemetry (`+max` top-left, `min` bottom-left).
        let bound_ink = crate::theme::scale_alpha(pal.muted, 2, 3);
        let hi_lbl = format_float(xy.max_v as f32);
        let lo_lbl = format_float(xy.min_v as f32);
        hud::draw_text_argb(panel, &hi_lbl, gx + 3 * s, gy + 2 * s, s, 7, bound_ink);
        if pad_h >= 24 * s {
            hud::draw_text_argb(
                panel,
                &lo_lbl,
                gx + 3 * s,
                gy + pad_h.saturating_sub(9 * s),
                s,
                7,
                bound_ink,
            );
        }

        // Current coordinate crosshair filaments + luminous jewel reticle.
        let tx = ((xy.x - xy.min_v) / span).clamp(0.0, 1.0);
        let ty = (1.0 - (xy.y - xy.min_v) / span).clamp(0.0, 1.0);
        let cx = gx + ((inner_w.saturating_sub(1) as f64) * tx).round() as u32;
        let cy = gy + ((pad_h.saturating_sub(1) as f64) * ty).round() as u32;
        draw_tapered_v(
            panel,
            cx,
            gy,
            s,
            pad_h,
            crate::theme::scale_alpha(pal.accent, 1, 3),
        );
        draw_tapered_h(
            panel,
            gx,
            cy,
            inner_w,
            s,
            crate::theme::scale_alpha(pal.accent, 1, 3),
        );
        let half = 3 * s;
        hud::fill_rect_argb(
            panel,
            cx.saturating_sub(half),
            cy.saturating_sub(half),
            half * 2 + s,
            half * 2 + s,
            0xDD0A_0A14,
        );
        hud::fill_rect_argb(
            panel,
            cx.saturating_sub(2 * s),
            cy.saturating_sub(2 * s),
            4 * s + s,
            4 * s + s,
            pal.accent,
        );
        hud::fill_rect_argb(panel, cx, cy, s, s, pal.ivory);

        // Footer: tabular coordinate readout + [0] + [orig].
        let fy = gy + pad_h + gap;
        let btn_h = footer_h;
        let orig_w = 28 * s;
        let zero_w = 16 * s;
        let orig_x = gx + inner_w.saturating_sub(orig_w);
        let zero_x = orig_x.saturating_sub(zero_w + 3 * s);
        xy.orig_rect = Rect {
            x: ox + orig_x,
            y: oy + fy,
            w: orig_w,
            h: btn_h,
        };
        xy.zero_rect = Rect {
            x: ox + zero_x,
            y: oy + fy,
            w: zero_w,
            h: btn_h,
        };
        let draw_mini = |panel: &mut hud::Panel, r: Rect, lx: u32, lbl: &str| {
            let hov = self.hover_pos.is_some_and(|(hx, hy)| r.contains(hx, hy));
            blend_rect_argb(
                panel,
                lx,
                fy,
                r.w,
                r.h,
                if hov {
                    crate::theme::scale_alpha(pal.btn_hover_bg, 3, 4)
                } else {
                    crate::theme::scale_alpha(pal.track_bg, 1, 2)
                },
            );
            let tw = (lbl.len() as u32) * char_w;
            hud::draw_text_argb(
                panel,
                lbl,
                lx + r.w.saturating_sub(tw) / 2,
                fy + r.h.saturating_sub(7 * s) / 2,
                s,
                lbl.len(),
                if hov { pal.ivory } else { pal.muted },
            );
        };
        draw_mini(panel, xy.zero_rect, zero_x, "0");
        draw_mini(panel, xy.orig_rect, orig_x, "orig");

        let readout = if matches!(xy.template, Value::DVec2(_)) {
            format!("{} {}", format_f64(xy.x), format_f64(xy.y))
        } else {
            format!(
                "{} {}",
                format_float(xy.x as f32),
                format_float(xy.y as f32)
            )
        };
        let max_cols = (zero_x.saturating_sub(gx + 3 * s) / char_w).max(3) as usize;
        hud::draw_text_argb(
            panel,
            &readout,
            gx,
            fy + btn_h.saturating_sub(7 * s) / 2,
            s,
            max_cols,
            pal.ivory,
        );
    }

    pub(super) fn render_dir_popover(
        &self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        s: u32,
        ds: &mut DirSpherePopover,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad = 6 * s;
        let gap = 5 * s;
        let footer_h = 14 * s;
        let pop_w = (158 * s).min(panel.width.saturating_sub(8 * s).max(112 * s));
        let inner_w = pop_w.saturating_sub(pad * 2);
        let max_pop_h = panel.height.saturating_sub(8 * s).max(88 * s);
        let max_d = max_pop_h
            .saturating_sub(pad * 2 + gap + footer_h)
            .max(48 * s);
        let diam = (116 * s).min(inner_w).min(max_d);
        let pop_h = (pad * 2 + diam + gap + footer_h).min(max_pop_h);
        let (px, py) = place_popover(
            ds.anchor,
            (ox, oy),
            (pop_w, pop_h),
            (panel.width, panel.height),
            s,
        );

        ds.panel_rect = Rect {
            x: ox + px,
            y: oy + py,
            w: pop_w,
            h: pop_h,
        };
        draw_glass_shell(
            panel,
            Rect {
                x: px,
                y: py,
                w: pop_w,
                h: pop_h,
            },
            self.popover_surface_bg(),
            pal.accent,
            s,
        );

        let sx = px + pad + inner_w.saturating_sub(diam) / 2;
        let sy = py + pad;
        ds.sphere_rect = Rect {
            x: ox + sx,
            y: oy + sy,
            w: diam,
            h: diam,
        };

        // True software-shaded 3D glass normal sphere.
        let tint_rgb = if ds.back_hemi {
            pal.secondary
        } else {
            pal.accent
        };
        let tr = ((tint_rgb >> 16) & 0xFF) as f32 / 255.0;
        let tg = ((tint_rgb >> 8) & 0xFF) as f32 / 255.0;
        let tb = (tint_rgb & 0xFF) as f32 / 255.0;
        let lx_dir = ds.dir[0];
        let ly_dir = ds.dir[1];
        let lz_dir = if ds.back_hemi {
            (-ds.dir[2]).max(0.05)
        } else {
            ds.dir[2].max(0.05)
        };

        let x0 = sx.min(panel.width) as usize;
        let y0 = sy.min(panel.height) as usize;
        let x1 = sx.saturating_add(diam).min(panel.width) as usize;
        let y1 = sy.saturating_add(diam).min(panel.height) as usize;
        let rw = x1.saturating_sub(x0);
        let rh = y1.saturating_sub(y0);
        let stride = panel.width as usize;
        if rw > 2 && rh > 2 {
            let half_w = (rw as f32 - 1.0) * 0.5;
            let half_h = (rh as f32 - 1.0) * 0.5;
            let inv_r = 1.0 / half_w.min(half_h).max(1.0);
            let aa_band = 1.45 * inv_r;
            let inner_r = (1.0 - aa_band * 0.5).max(0.0);
            let inner_r2 = inner_r * inner_r;
            let outer_r = 1.0 + aa_band * 0.5;
            let outer_r2 = outer_r * outer_r;
            for ly in 0..rh {
                let ny = -(ly as f32 - half_h) * inv_r;
                let ny2 = ny * ny;
                let row_base = (y0 + ly) * stride + x0;
                for lx in 0..rw {
                    let nx = (lx as f32 - half_w) * inv_r;
                    let r2 = nx * nx + ny2;
                    if r2 >= outer_r2 {
                        continue;
                    }
                    let cov = if r2 <= inner_r2 {
                        1.0
                    } else {
                        ((1.0 - r2.sqrt()) / aa_band + 0.5).clamp(0.0, 1.0)
                    };
                    if cov <= 0.001 {
                        continue;
                    }
                    let nz = (1.0 - r2.min(1.0)).sqrt();
                    let ndl = (nx * lx_dir + ny * ly_dir + nz * lz_dir).max(0.0);
                    let omz = 1.0 - nz;
                    let fres = omz * omz * omz;
                    let s2 = ndl * ndl;
                    let s4 = s2 * s2;
                    let spec = s4 * s4 * s4;
                    let grid = if nx.abs() < 0.022 || ny.abs() < 0.022 {
                        0.07
                    } else if (r2 - 0.3364).abs() < 0.018 {
                        0.05
                    } else {
                        0.0
                    };
                    let rim_ring = if r2 > 0.85 { 0.16 } else { 0.0 };
                    let base = 0.09 + 0.54 * ndl;
                    let r = (base * (0.35 + 0.65 * tr)
                        + (fres * 0.55 + rim_ring) * tr
                        + spec * 0.70
                        + grid)
                        .min(1.0);
                    let g = (base * (0.35 + 0.65 * tg)
                        + (fres * 0.55 + rim_ring) * tg
                        + spec * 0.70
                        + grid)
                        .min(1.0);
                    let b = (base * (0.35 + 0.65 * tb)
                        + (fres * 0.55 + rim_ring) * tb
                        + spec * 0.70
                        + grid)
                        .min(1.0);
                    let src = argb_from_rgba_f32(r, g, b, cov);
                    let slot = &mut panel.pixels[row_base + lx];
                    *slot = if (src >> 24) >= 255 {
                        src
                    } else {
                        blend_word_argb(*slot, src)
                    };
                }
            }
        }

        // Direction pin jewel at projected `(dir.x, -dir.y)`.
        let r_px = (diam as f32) * 0.48;
        let center_x = sx as f32 + diam as f32 * 0.5;
        let center_y = sy as f32 + diam as f32 * 0.5;
        let pin_x = (center_x + ds.dir[0] * r_px).round().max(0.0) as u32;
        let pin_y = (center_y - ds.dir[1] * r_px).round().max(0.0) as u32;
        let half = 3 * s;
        hud::fill_rect_argb(
            panel,
            pin_x.saturating_sub(half),
            pin_y.saturating_sub(half),
            half * 2 + s,
            half * 2 + s,
            0xDD08_0812,
        );
        hud::fill_rect_argb(
            panel,
            pin_x.saturating_sub(2 * s),
            pin_y.saturating_sub(2 * s),
            4 * s + s,
            4 * s + s,
            if ds.back_hemi {
                pal.secondary
            } else {
                pal.ivory
            },
        );

        // Footer: compact normalized vector + [+Z/-Z] hemisphere flip + [orig].
        let gx = px + pad;
        let fy = sy + diam + gap;
        let orig_w = 28 * s;
        let hemi_w = 20 * s;
        let orig_x = gx + inner_w.saturating_sub(orig_w);
        let hemi_x = orig_x.saturating_sub(hemi_w + 3 * s);
        ds.orig_rect = Rect {
            x: ox + orig_x,
            y: oy + fy,
            w: orig_w,
            h: footer_h,
        };
        ds.hemi_rect = Rect {
            x: ox + hemi_x,
            y: oy + fy,
            w: hemi_w,
            h: footer_h,
        };
        let hemi_lbl = if ds.back_hemi { "-Z" } else { "+Z" };
        let hemi_hov = self
            .hover_pos
            .is_some_and(|(hx, hy)| ds.hemi_rect.contains(hx, hy));
        blend_rect_argb(
            panel,
            hemi_x,
            fy,
            hemi_w,
            footer_h,
            if ds.back_hemi || hemi_hov {
                crate::theme::scale_alpha(pal.row_sel_bg, 3, 4)
            } else {
                crate::theme::scale_alpha(pal.track_bg, 1, 2)
            },
        );
        hud::draw_text_argb(
            panel,
            hemi_lbl,
            hemi_x + hemi_w.saturating_sub(2 * char_w) / 2,
            fy + footer_h.saturating_sub(7 * s) / 2,
            s,
            2,
            if ds.back_hemi {
                pal.secondary
            } else {
                pal.accent
            },
        );
        let orig_hov = self
            .hover_pos
            .is_some_and(|(hx, hy)| ds.orig_rect.contains(hx, hy));
        blend_rect_argb(
            panel,
            orig_x,
            fy,
            orig_w,
            footer_h,
            if orig_hov {
                crate::theme::scale_alpha(pal.btn_hover_bg, 3, 4)
            } else {
                crate::theme::scale_alpha(pal.track_bg, 1, 2)
            },
        );
        hud::draw_text_argb(
            panel,
            "orig",
            orig_x + orig_w.saturating_sub(4 * char_w) / 2,
            fy + footer_h.saturating_sub(7 * s) / 2,
            s,
            4,
            if orig_hov { pal.ivory } else { pal.muted },
        );

        let readout = format!("{:.2},{:.2},{:.2}", ds.dir[0], ds.dir[1], ds.dir[2]);
        let max_cols = (hemi_x.saturating_sub(gx + 3 * s) / char_w).max(4) as usize;
        hud::draw_text_argb(
            panel,
            &readout,
            gx,
            fy + footer_h.saturating_sub(7 * s) / 2,
            s,
            max_cols,
            pal.ivory,
        );
    }

    pub(super) fn render_matrix_popover(
        &self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        s: u32,
        mp: &mut MatrixPopover,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let d = mp.dim as u32;
        let pad = 6 * s;
        let gap = 3 * s;
        let hdr_h = 14 * s;
        let cell_h = 16 * s;
        let cell_box_w = 44 * s;
        let grid_w = d * cell_box_w + d.saturating_sub(1) * gap;
        let pop_w = (grid_w + pad * 2).min(panel.width.saturating_sub(8 * s).max(100 * s));
        let inner_w = pop_w.saturating_sub(pad * 2);
        let actual_cell_w = inner_w
            .saturating_sub(d.saturating_sub(1) * gap)
            .checked_div(d)
            .unwrap_or(28 * s)
            .max(20 * s);
        let grid_h = d * cell_h + d.saturating_sub(1) * gap;
        let pop_h =
            (pad * 2 + hdr_h + 5 * s + grid_h).min(panel.height.saturating_sub(8 * s).max(60 * s));
        let (px, py) = place_popover(
            mp.anchor,
            (ox, oy),
            (pop_w, pop_h),
            (panel.width, panel.height),
            s,
        );

        mp.panel_rect = Rect {
            x: ox + px,
            y: oy + py,
            w: pop_w,
            h: pop_h,
        };
        mp.cell_rects.clear();
        draw_glass_shell(
            panel,
            Rect {
                x: px,
                y: py,
                w: pop_w,
                h: pop_h,
            },
            self.popover_surface_bg(),
            pal.accent,
            s,
        );

        let gx = px + pad;
        let hy = py + pad;
        let prefix = if mp.is_double { "dmat" } else { "mat" };
        let title = format!("{prefix}{d} · {}", mp.name);
        let orig_w = 28 * s;
        let id_w = 18 * s;
        let orig_x = gx + inner_w.saturating_sub(orig_w);
        let id_x = orig_x.saturating_sub(id_w + 3 * s);
        mp.orig_rect = Rect {
            x: ox + orig_x,
            y: oy + hy,
            w: orig_w,
            h: hdr_h,
        };
        mp.id_rect = Rect {
            x: ox + id_x,
            y: oy + hy,
            w: id_w,
            h: hdr_h,
        };
        let max_tcols = (id_x.saturating_sub(gx + 3 * s) / char_w).max(4) as usize;
        hud::draw_text_argb(
            panel,
            &title,
            gx,
            hy + hdr_h.saturating_sub(7 * s) / 2,
            s,
            max_tcols,
            pal.accent,
        );
        for (r, lx, lbl) in [(mp.id_rect, id_x, "id"), (mp.orig_rect, orig_x, "orig")] {
            let hov = self.hover_pos.is_some_and(|(hx, hy)| r.contains(hx, hy));
            blend_rect_argb(
                panel,
                lx,
                hy,
                r.w,
                r.h,
                if hov {
                    crate::theme::scale_alpha(pal.btn_hover_bg, 3, 4)
                } else {
                    crate::theme::scale_alpha(pal.track_bg, 1, 2)
                },
            );
            let tw = (lbl.len() as u32) * char_w;
            hud::draw_text_argb(
                panel,
                lbl,
                lx + r.w.saturating_sub(tw) / 2,
                hy + r.h.saturating_sub(7 * s) / 2,
                s,
                lbl.len(),
                if hov { pal.ivory } else { pal.muted },
            );
        }

        let grid_y = hy + hdr_h + 5 * s;
        for row in 0..mp.dim {
            for col in 0..mp.dim {
                let idx = col * mp.dim + row;
                let cx = gx + col as u32 * (actual_cell_w + gap);
                let cy = grid_y + row as u32 * (cell_h + gap);
                if cy + cell_h > py + pop_h {
                    continue;
                }
                let rect = Rect {
                    x: ox + cx,
                    y: oy + cy,
                    w: actual_cell_w,
                    h: cell_h,
                };
                let is_edit = mp.editing.as_ref().is_some_and(|e| e.cell_idx == idx);
                let is_drag = mp.drag.is_some_and(|dr| dr.cell_idx == idx);
                let hov = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                let is_diag = row == col;
                let bg = if is_edit {
                    crate::theme::scale_alpha(pal.input_bg, 5, 6)
                } else if is_drag {
                    crate::theme::scale_alpha(pal.row_sel_bg, 3, 4)
                } else if hov {
                    crate::theme::scale_alpha(pal.row_hover_bg, 3, 4)
                } else if is_diag {
                    crate::theme::scale_alpha(pal.row_sel_bg, 1, 3)
                } else {
                    crate::theme::scale_alpha(pal.track_bg, 1, 2)
                };
                blend_rect_argb(panel, cx, cy, actual_cell_w, cell_h, bg);
                if is_diag {
                    draw_tapered_v(
                        panel,
                        cx,
                        cy + 2 * s,
                        2 * s,
                        cell_h.saturating_sub(4 * s),
                        crate::theme::scale_alpha(pal.accent, 3, 5),
                    );
                }
                if is_edit || is_drag || hov {
                    draw_tapered_h(
                        panel,
                        cx,
                        cy + cell_h.saturating_sub(s),
                        actual_cell_w,
                        s,
                        pal.accent,
                    );
                }

                let val_txt = if let Some(ed) = &mp.editing
                    && ed.cell_idx == idx
                {
                    ed.input.clone()
                } else if mp.is_double {
                    format_f64(mp.cells[idx])
                } else {
                    format_float(mp.cells[idx] as f32)
                };
                let max_cols = (actual_cell_w.saturating_sub(6 * s) / char_w).max(2) as usize;
                let ty = cy + cell_h.saturating_sub(7 * s) / 2;
                let ink = if is_edit || is_drag {
                    pal.accent
                } else if is_diag || hov {
                    pal.ivory
                } else {
                    pal.text
                };
                if let Some(ed) = &mp.editing
                    && ed.cell_idx == idx
                {
                    hud::draw_text_argb(panel, &val_txt, cx + 3 * s, ty, s, max_cols, pal.ivory);
                    let caret_col = ed.cursor.min(max_cols);
                    let caret_x = cx + 3 * s + caret_col as u32 * char_w;
                    if caret_x + 2 * s < cx + actual_cell_w {
                        hud::fill_rect_argb(
                            panel,
                            caret_x,
                            cy + 2 * s,
                            2 * s,
                            cell_h.saturating_sub(4 * s).max(7 * s),
                            pal.accent,
                        );
                    }
                } else {
                    let shown_len = val_txt.chars().count().min(max_cols) as u32;
                    let tx = cx
                        + actual_cell_w
                            .saturating_sub(shown_len * char_w + 3 * s)
                            .max(3 * s);
                    hud::draw_text_argb(panel, &val_txt, tx, ty, s, max_cols, ink);
                }
                mp.cell_rects.push((rect, idx));
            }
        }
    }

    pub(super) fn math_popover_cursor_hint(&self, hx: u32, hy: u32) -> Option<InspectorCursor> {
        match self.graph_ui.param_popover.as_ref()? {
            ParamPopover::XyPad(xy) => {
                if xy.dragging || xy.pad_rect.contains(hx, hy) {
                    Some(InspectorCursor::Crosshair)
                } else {
                    xy.panel_rect
                        .contains(hx, hy)
                        .then_some(InspectorCursor::Default)
                }
            }
            ParamPopover::DirSphere(ds) => {
                if ds.dragging || ds.sphere_rect.contains(hx, hy) {
                    Some(InspectorCursor::Crosshair)
                } else {
                    ds.panel_rect
                        .contains(hx, hy)
                        .then_some(InspectorCursor::Default)
                }
            }
            ParamPopover::Matrix(mp) => {
                if mp.drag.is_some() || mp.cell_rects.iter().any(|(r, _)| r.contains(hx, hy)) {
                    Some(InspectorCursor::ResizeEW)
                } else {
                    mp.panel_rect
                        .contains(hx, hy)
                        .then_some(InspectorCursor::Default)
                }
            }
            _ => None,
        }
    }

    pub(super) fn math_popover_hover_hint(&self, hx: u32, hy: u32) -> Option<FooterHint> {
        match self.graph_ui.param_popover.as_ref()? {
            ParamPopover::XyPad(xy) => {
                if !xy.panel_rect.contains(hx, hy) && !xy.dragging {
                    return None;
                }
                Some(FooterHint::active(
                    xy.name.to_ascii_uppercase(),
                    "drag 2D pad (Shift fine) · wheel zoom range · [0] center · [orig] revert · Esc",
                ))
            }
            ParamPopover::DirSphere(ds) => {
                if !ds.panel_rect.contains(hx, hy) && !ds.dragging {
                    return None;
                }
                Some(FooterHint::active(
                    ds.name.to_ascii_uppercase(),
                    "drag normal orb live · [+Z/-Z] flip hemisphere · [orig] revert · Esc close",
                ))
            }
            ParamPopover::Matrix(mp) => {
                if !mp.panel_rect.contains(hx, hy) && mp.drag.is_none() {
                    return None;
                }
                Some(FooterHint::active(
                    mp.name.to_ascii_uppercase(),
                    "drag cell L/R · click to type · Tab next cell · [id] identity · Esc close",
                ))
            }
            _ => None,
        }
    }

    pub(super) fn update_xy_from_pointer(
        &mut self,
        px: f64,
        py: f64,
        shift: bool,
        commit_node: bool,
        session: &mut Session,
    ) -> InspectorAction {
        let Some(ParamPopover::XyPad(xy)) = self.graph_ui.param_popover.as_mut() else {
            return InspectorAction::Consumed;
        };
        let w = xy.pad_rect.w.saturating_sub(1).max(1) as f64;
        let h = xy.pad_rect.h.saturating_sub(1).max(1) as f64;
        let tx = ((px - f64::from(xy.pad_rect.x)) / w).clamp(0.0, 1.0);
        let ty = (1.0 - (py - f64::from(xy.pad_rect.y)) / h).clamp(0.0, 1.0);
        let target_x = xy.min_v + tx * (xy.max_v - xy.min_v);
        let target_y = xy.min_v + ty * (xy.max_v - xy.min_v);
        if shift {
            xy.x += (target_x - xy.x) * 0.15;
            xy.y += (target_y - xy.y) * 0.15;
        } else {
            xy.x = target_x;
            xy.y = target_y;
        }
        let node = xy.node.clone();
        let name = xy.name.clone();
        let val = xy.current_value();
        self.apply_popover_value(node.as_deref(), &name, val, commit_node, session)
    }

    pub(super) fn update_dir_from_pointer(
        &mut self,
        px: f64,
        py: f64,
        commit_node: bool,
        session: &mut Session,
    ) -> InspectorAction {
        let Some(ParamPopover::DirSphere(ds)) = self.graph_ui.param_popover.as_mut() else {
            return InspectorAction::Consumed;
        };
        let cx = f64::from(ds.sphere_rect.x) + f64::from(ds.sphere_rect.w) * 0.5;
        let cy = f64::from(ds.sphere_rect.y) + f64::from(ds.sphere_rect.h) * 0.5;
        let rad = (f64::from(ds.sphere_rect.w.min(ds.sphere_rect.h)) * 0.48).max(1.0);
        let mut nx = ((px - cx) / rad) as f32;
        let mut ny = (-(py - cy) / rad) as f32;
        let r2 = nx * nx + ny * ny;
        let nz = if r2 >= 1.0 {
            let inv = 1.0 / r2.sqrt();
            nx *= inv;
            ny *= inv;
            0.0
        } else {
            let mag = (1.0 - r2).sqrt();
            if ds.back_hemi { -mag } else { mag }
        };
        ds.dir = [nx, ny, nz];
        let node = ds.node.clone();
        let name = ds.name.clone();
        let val = ds.current_value();
        self.apply_popover_value(node.as_deref(), &name, val, commit_node, session)
    }

    pub(super) fn math_popover_on_cursor_moved(
        &mut self,
        px: f64,
        py: f64,
        shift: bool,
        session: &mut Session,
    ) -> Option<InspectorAction> {
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;
        match self.graph_ui.param_popover.as_mut()? {
            ParamPopover::XyPad(xy) => {
                if !xy.dragging {
                    return None;
                }
                self.hover_pos = Some((ux, uy));
                Some(self.update_xy_from_pointer(px, py, shift, false, session))
            }
            ParamPopover::DirSphere(ds) => {
                if !ds.dragging {
                    return None;
                }
                self.hover_pos = Some((ux, uy));
                Some(self.update_dir_from_pointer(px, py, false, session))
            }
            ParamPopover::Matrix(mp) => {
                let mut drag = mp.drag?;
                self.hover_pos = Some((ux, uy));
                let scale = self.layout.scale.max(1) as f64;
                let dx = (px - drag.start_x) / scale;
                if dx.abs() >= 3.0 {
                    drag.moved = true;
                }
                if drag.moved {
                    let base = drag.start_val.abs().max(1.0) * 0.006;
                    let speed = if shift { base * 0.1 } else { base };
                    let next = ((drag.start_val + dx * speed) * 1000.0).round() / 1000.0;
                    mp.cells[drag.cell_idx] = next;
                }
                mp.drag = Some(drag);
                if drag.moved {
                    let node = mp.node.clone();
                    let name = mp.name.clone();
                    let val = mp.current_value()?;
                    Some(self.apply_popover_value(node.as_deref(), &name, val, false, session))
                } else {
                    Some(InspectorAction::Consumed)
                }
            }
            _ => None,
        }
    }

    pub(super) fn math_popover_on_mouse_button(
        &mut self,
        px: f64,
        py: f64,
        pressed: bool,
        button: InspectorMouseButton,
        session: &mut Session,
    ) -> Option<InspectorAction> {
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;

        if !pressed {
            match self.graph_ui.param_popover.as_mut()? {
                ParamPopover::XyPad(xy) if xy.dragging => {
                    xy.dragging = false;
                    let node = xy.node.clone();
                    let name = xy.name.clone();
                    let val = xy.current_value();
                    return Some(self.apply_popover_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                ParamPopover::DirSphere(ds) if ds.dragging => {
                    ds.dragging = false;
                    let node = ds.node.clone();
                    let name = ds.name.clone();
                    let val = ds.current_value();
                    return Some(self.apply_popover_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                ParamPopover::Matrix(mp) if mp.drag.is_some() => {
                    let drag = mp.drag.take()?;
                    if !drag.moved {
                        let txt = if mp.is_double {
                            format_f64(mp.cells[drag.cell_idx])
                        } else {
                            format_float(mp.cells[drag.cell_idx] as f32)
                        };
                        let cursor = txt.chars().count();
                        mp.editing = Some(MatrixCellEdit {
                            cell_idx: drag.cell_idx,
                            input: txt,
                            cursor,
                        });
                        self.bump();
                        return Some(InspectorAction::Consumed);
                    }
                    let node = mp.node.clone();
                    let name = mp.name.clone();
                    let val = mp.current_value()?;
                    return Some(self.apply_popover_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                _ => return None,
            }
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
            ParamPopover::XyPad(mut xy) => {
                if !xy.panel_rect.contains(ux, uy) {
                    self.bump();
                    return Some(InspectorAction::Consumed);
                }
                if xy.pad_rect.contains(ux, uy) {
                    xy.dragging = true;
                    self.graph_ui.param_popover = Some(ParamPopover::XyPad(xy));
                    return Some(self.update_xy_from_pointer(
                        px,
                        py,
                        self.shift_held,
                        false,
                        session,
                    ));
                }
                if xy.zero_rect.contains(ux, uy) {
                    xy.x = 0.0_f64.clamp(xy.min_v, xy.max_v);
                    xy.y = 0.0_f64.clamp(xy.min_v, xy.max_v);
                    let node = xy.node.clone();
                    let name = xy.name.clone();
                    let val = xy.current_value();
                    self.graph_ui.param_popover = Some(ParamPopover::XyPad(xy));
                    return Some(self.apply_popover_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                if xy.orig_rect.contains(ux, uy) {
                    xy.x = xy.original.0;
                    xy.y = xy.original.1;
                    let node = xy.node.clone();
                    let name = xy.name.clone();
                    let val = xy.current_value();
                    self.graph_ui.param_popover = Some(ParamPopover::XyPad(xy));
                    return Some(self.apply_popover_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                self.graph_ui.param_popover = Some(ParamPopover::XyPad(xy));
                Some(InspectorAction::Consumed)
            }
            ParamPopover::DirSphere(mut ds) => {
                if !ds.panel_rect.contains(ux, uy) {
                    self.bump();
                    return Some(InspectorAction::Consumed);
                }
                if ds.sphere_rect.contains(ux, uy) {
                    ds.dragging = true;
                    self.graph_ui.param_popover = Some(ParamPopover::DirSphere(ds));
                    return Some(self.update_dir_from_pointer(px, py, false, session));
                }
                if ds.hemi_rect.contains(ux, uy) {
                    ds.back_hemi = !ds.back_hemi;
                    let z_mag = ds.dir[2].abs().max(0.08);
                    ds.dir[2] = if ds.back_hemi { -z_mag } else { z_mag };
                    let len =
                        (ds.dir[0] * ds.dir[0] + ds.dir[1] * ds.dir[1] + ds.dir[2] * ds.dir[2])
                            .sqrt();
                    if len > 1e-5 {
                        ds.dir[0] /= len;
                        ds.dir[1] /= len;
                        ds.dir[2] /= len;
                    }
                    let node = ds.node.clone();
                    let name = ds.name.clone();
                    let val = ds.current_value();
                    self.graph_ui.param_popover = Some(ParamPopover::DirSphere(ds));
                    return Some(self.apply_popover_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                if ds.orig_rect.contains(ux, uy) {
                    ds.dir = ds.original;
                    ds.back_hemi = ds.dir[2] < 0.0;
                    let node = ds.node.clone();
                    let name = ds.name.clone();
                    let val = ds.current_value();
                    self.graph_ui.param_popover = Some(ParamPopover::DirSphere(ds));
                    return Some(self.apply_popover_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                self.graph_ui.param_popover = Some(ParamPopover::DirSphere(ds));
                Some(InspectorAction::Consumed)
            }
            ParamPopover::Matrix(mut mp) => {
                if !mp.panel_rect.contains(ux, uy) {
                    self.bump();
                    return Some(InspectorAction::Consumed);
                }
                if mp.id_rect.contains(ux, uy) {
                    mp.editing = None;
                    mp.set_identity();
                    let node = mp.node.clone();
                    let name = mp.name.clone();
                    let val = mp.current_value()?;
                    self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                    return Some(self.apply_popover_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                if mp.orig_rect.contains(ux, uy) {
                    mp.editing = None;
                    mp.cells = mp.original.clone();
                    let node = mp.node.clone();
                    let name = mp.name.clone();
                    let val = mp.current_value()?;
                    self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                    return Some(self.apply_popover_value(
                        node.as_deref(),
                        &name,
                        val,
                        true,
                        session,
                    ));
                }
                if let Some(&(_, idx)) = mp.cell_rects.iter().find(|(r, _)| r.contains(ux, uy)) {
                    mp.editing = None;
                    mp.drag = Some(MatrixCellDrag {
                        cell_idx: idx,
                        start_x: px,
                        start_val: mp.cells[idx],
                        moved: false,
                    });
                    self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                    self.bump();
                    return Some(InspectorAction::Consumed);
                }
                mp.editing = None;
                self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                self.bump();
                Some(InspectorAction::Consumed)
            }
            other => {
                self.graph_ui.param_popover = Some(other);
                None
            }
        }
    }

    pub(super) fn math_popover_on_wheel(
        &mut self,
        px: f64,
        py: f64,
        steps: i32,
        shift: bool,
        session: &mut Session,
    ) -> Option<InspectorAction> {
        let ux = px.max(0.0) as u32;
        let uy = py.max(0.0) as u32;
        match self.graph_ui.param_popover.as_mut()? {
            ParamPopover::XyPad(xy) => {
                if !xy.panel_rect.contains(ux, uy) {
                    self.graph_ui.param_popover = None;
                    self.bump();
                    return None;
                }
                if xy.pad_rect.contains(ux, uy) {
                    let mid = (xy.min_v + xy.max_v) * 0.5;
                    let half = ((xy.max_v - xy.min_v) * 0.5).max(0.02);
                    let factor = if steps > 0 { 0.5 } else { 2.0 };
                    let next_half = (half * factor).clamp(0.02, 10_000.0);
                    xy.min_v = mid - next_half;
                    xy.max_v = mid + next_half;
                    self.bump();
                }
                Some(InspectorAction::Consumed)
            }
            ParamPopover::DirSphere(ds) => {
                if !ds.panel_rect.contains(ux, uy) {
                    self.graph_ui.param_popover = None;
                    self.bump();
                    return None;
                }
                Some(InspectorAction::Consumed)
            }
            ParamPopover::Matrix(mp) => {
                if !mp.panel_rect.contains(ux, uy) {
                    self.graph_ui.param_popover = None;
                    self.bump();
                    return None;
                }
                if let Some(&(_, idx)) = mp.cell_rects.iter().find(|(r, _)| r.contains(ux, uy)) {
                    let step = if shift { 0.01 } else { 0.1 };
                    let next =
                        ((mp.cells[idx] + f64::from(steps) * step) * 1000.0).round() / 1000.0;
                    mp.cells[idx] = next;
                    let node = mp.node.clone();
                    let name = mp.name.clone();
                    let val = mp.current_value()?;
                    return Some(self.apply_popover_value(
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

    pub(super) fn math_popover_on_key(
        &mut self,
        key_name: &str,
        text: Option<&str>,
        shortcut: bool,
        session: &mut Session,
        clipboard_text: Option<String>,
    ) -> Option<InspectorAction> {
        let pop = self.graph_ui.param_popover.take()?;
        match pop {
            ParamPopover::XyPad(xy) => {
                if key_name == "Escape" || key_name == "Enter" {
                    self.bump();
                } else {
                    self.graph_ui.param_popover = Some(ParamPopover::XyPad(xy));
                }
                Some(InspectorAction::Consumed)
            }
            ParamPopover::DirSphere(ds) => {
                if key_name == "Escape" || key_name == "Enter" {
                    self.bump();
                } else {
                    self.graph_ui.param_popover = Some(ParamPopover::DirSphere(ds));
                }
                Some(InspectorAction::Consumed)
            }
            ParamPopover::Matrix(mut mp) => {
                let Some(mut ed) = mp.editing.take() else {
                    if key_name == "Escape" || key_name == "Enter" {
                        self.bump();
                    } else {
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                    }
                    return Some(InspectorAction::Consumed);
                };
                match key_name {
                    "Escape" => {
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "Enter" | "Tab" => {
                        let advance_tab = key_name == "Tab";
                        let mut changed = false;
                        if let Ok(parsed) = ed.input.trim().parse::<f64>()
                            && parsed.is_finite()
                        {
                            mp.cells[ed.cell_idx] = parsed;
                            changed = true;
                        }
                        if advance_tab {
                            // Step across visual row-major cells (`row * dim + col` -> col-major idx).
                            let d = mp.dim;
                            let cur_col = ed.cell_idx / d;
                            let cur_row = ed.cell_idx % d;
                            let next_visual = (cur_row * d + cur_col + 1) % (d * d);
                            let next_row = next_visual / d;
                            let next_col = next_visual % d;
                            let next_idx = next_col * d + next_row;
                            let txt = if mp.is_double {
                                format_f64(mp.cells[next_idx])
                            } else {
                                format_float(mp.cells[next_idx] as f32)
                            };
                            let cursor = txt.chars().count();
                            mp.editing = Some(MatrixCellEdit {
                                cell_idx: next_idx,
                                input: txt,
                                cursor,
                            });
                        }
                        let node = mp.node.clone();
                        let name = mp.name.clone();
                        let val_opt = changed.then(|| mp.current_value()).flatten();
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        if let Some(val) = val_opt {
                            Some(self.apply_popover_value(
                                node.as_deref(),
                                &name,
                                val,
                                true,
                                session,
                            ))
                        } else {
                            self.bump();
                            Some(InspectorAction::Consumed)
                        }
                    }
                    "Backspace" => {
                        backspace_at(&mut ed.input, &mut ed.cursor);
                        mp.editing = Some(ed);
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "Delete" => {
                        delete_at(&mut ed.input, ed.cursor);
                        mp.editing = Some(ed);
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "ArrowLeft" => {
                        ed.cursor = ed.cursor.saturating_sub(1);
                        mp.editing = Some(ed);
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "ArrowRight" => {
                        ed.cursor = (ed.cursor + 1).min(ed.input.chars().count());
                        mp.editing = Some(ed);
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "Home" => {
                        ed.cursor = 0;
                        mp.editing = Some(ed);
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    "End" => {
                        ed.cursor = ed.input.chars().count();
                        mp.editing = Some(ed);
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    _ if shortcut && key_name.eq_ignore_ascii_case("v") => {
                        if let Some(pasted) = clipboard_text {
                            let clean: String = pasted
                                .chars()
                                .filter(|c| {
                                    c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')
                                })
                                .collect();
                            if !clean.is_empty() && ed.input.len() + clean.len() <= 22 {
                                insert_at(&mut ed.input, &mut ed.cursor, &clean);
                            }
                        }
                        mp.editing = Some(ed);
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    _ if shortcut && key_name.eq_ignore_ascii_case("u") => {
                        ed.input.clear();
                        ed.cursor = 0;
                        mp.editing = Some(ed);
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    _ if !shortcut => {
                        if let Some(typed) = text {
                            let clean: String = typed
                                .chars()
                                .filter(|c| {
                                    c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')
                                })
                                .collect();
                            if !clean.is_empty() && ed.input.len() + clean.len() <= 22 {
                                insert_at(&mut ed.input, &mut ed.cursor, &clean);
                            }
                        }
                        mp.editing = Some(ed);
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
                        self.bump();
                        Some(InspectorAction::Consumed)
                    }
                    _ => {
                        mp.editing = Some(ed);
                        self.graph_ui.param_popover = Some(ParamPopover::Matrix(mp));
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
}
