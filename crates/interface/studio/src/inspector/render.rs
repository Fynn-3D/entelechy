//! Studio Inspector frame chrome, collapsed pill, docked/floating drawer shell,
//! header controls (theme skin swatch, 4-way dock selector, maximize), and
//! shared scrollbar/button rendering primitives.

use entelechy_session::Session;
use entelechy_stage::hud;

use super::icons::{StudioIcon, draw_icon};
use super::{
    CollapsedEdgeSide, DockBlend, FooterMetrics, HitTarget, Inspector, InspectorDock,
    InspectorFrameInfo, InspectorTab, PEN_SWATCH_RGB, PaneCollapse, Rect, ResizeEdge, ScrollKind,
    ScrollbarMetrics, SplitterKind,
};

#[inline]
const fn div255(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

/// Fixed-point reciprocals `round(65536 / oa)` for `oa in 1..=255`, replacing
/// 3 per-pixel integer divisions in straight-alpha Porter-Duff blending.
const RECIP_U16: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 1usize;
    while i < 256 {
        t[i] = ((1u32 << 16) + (i as u32) / 2) / (i as u32);
        i += 1;
    }
    t
};

/// Porter-Duff straight-alpha blend of `src` (`0xAARRGGBB`) over `dst`,
/// preserving the glass surface's backdrop alpha smoothly without punching holes
/// or dark-fringing transparent (`alpha = 0`) pixels.
#[inline]
pub(super) const fn blend_word_argb(dst: u32, src: u32) -> u32 {
    let sa = src >> 24;
    if sa == 0 {
        return dst;
    }
    if sa == 255 {
        return src;
    }
    let da = dst >> 24;
    if da == 0 {
        return src;
    }
    let inv = 255 - sa;
    if da == 255 {
        let r = div255(((src >> 16) & 0xFF) * sa + ((dst >> 16) & 0xFF) * inv);
        let g = div255(((src >> 8) & 0xFF) * sa + ((dst >> 8) & 0xFF) * inv);
        let b = div255((src & 0xFF) * sa + (dst & 0xFF) * inv);
        return 0xFF00_0000 | (r << 16) | (g << 8) | b;
    }
    let w_dst = div255(da * inv);
    let oa = sa + w_dst;
    let oa_c = if oa > 255 { 255 } else { oa };
    let recip = RECIP_U16[oa_c as usize];
    let r = ((((src >> 16) & 0xFF) * sa + ((dst >> 16) & 0xFF) * w_dst) * recip + 32768) >> 16;
    let g = ((((src >> 8) & 0xFF) * sa + ((dst >> 8) & 0xFF) * w_dst) * recip + 32768) >> 16;
    let b = (((src & 0xFF) * sa + (dst & 0xFF) * w_dst) * recip + 32768) >> 16;
    let r = if r > 255 { 255 } else { r };
    let g = if g > 255 { 255 } else { g };
    let b = if b > 255 { 255 } else { b };
    (oa_c << 24) | (r << 16) | (g << 8) | b
}

/// Alpha-blends a translucent rectangle onto `panel` without overwriting the
/// underlying glass surface's opacity.
pub(crate) fn blend_rect_argb(panel: &mut hud::Panel, x: u32, y: u32, w: u32, h: u32, src: u32) {
    if w == 0 || h == 0 || (src >> 24) == 0 || panel.width == 0 || panel.height == 0 {
        return;
    }
    if (src >> 24) == 255 {
        hud::fill_rect_argb(panel, x, y, w, h, src);
        return;
    }
    let x0 = x.min(panel.width) as usize;
    let y0 = y.min(panel.height) as usize;
    let x1 = x.saturating_add(w).min(panel.width) as usize;
    let y1 = y.saturating_add(h).min(panel.height) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let stride = panel.width as usize;
    let first_dst = panel.pixels[y0 * stride + x0];
    let mut last_dst = first_dst;
    let mut last_out = blend_word_argb(first_dst, src);
    for row in y0..y1 {
        let base = row * stride;
        for px in &mut panel.pixels[base + x0..base + x1] {
            let d = *px;
            if d == last_dst {
                *px = last_out;
            } else {
                last_dst = d;
                last_out = blend_word_argb(d, src);
                *px = last_out;
            }
        }
    }
}

/// Draws a vertical soft-tapered glow line whose alpha dissolves smoothly
/// (`0 -> peak -> 0`) at its top and bottom ends using smoothstep.
pub(crate) fn draw_tapered_v(
    panel: &mut hud::Panel,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    peak_argb: u32,
) {
    let peak_a = (peak_argb >> 24) & 0xFF;
    if w == 0 || h == 0 || peak_a == 0 || panel.width == 0 || panel.height == 0 {
        return;
    }
    let x0 = x.min(panel.width) as usize;
    let x1 = x.saturating_add(w).min(panel.width) as usize;
    let y0 = y.min(panel.height);
    let y1 = y.saturating_add(h).min(panel.height);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let span = y1 - y0;
    let taper = ((span * 3) / 10).clamp(2, 18).min((span / 2).max(1));
    let rgb = peak_argb & 0x00FF_FFFF;
    let stride = panel.width as usize;
    for i in 0..span {
        let dist = i.min(span - 1 - i);
        let factor = if dist < taper {
            let u = (dist + 1) as f32 / (taper + 1) as f32;
            u * u * (3.0 - 2.0 * u)
        } else {
            1.0
        };
        let a = ((peak_a as f32) * factor).round().clamp(0.0, 255.0) as u32;
        if a == 0 {
            continue;
        }
        let src = (a << 24) | rgb;
        let base = ((y0 + i) as usize) * stride;
        for px in &mut panel.pixels[base + x0..base + x1] {
            *px = blend_word_argb(*px, src);
        }
    }
}

/// Draws a horizontal soft-tapered glow line whose alpha dissolves smoothly
/// (`0 -> peak -> 0`) at its left and right ends using smoothstep.
pub(crate) fn draw_tapered_h(
    panel: &mut hud::Panel,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    peak_argb: u32,
) {
    let peak_a = (peak_argb >> 24) & 0xFF;
    if w == 0 || h == 0 || peak_a == 0 || panel.width == 0 || panel.height == 0 {
        return;
    }
    let x0 = x.min(panel.width);
    let x1 = x.saturating_add(w).min(panel.width);
    let y0 = y.min(panel.height) as usize;
    let y1 = y.saturating_add(h).min(panel.height) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let span = x1 - x0;
    let taper = ((span * 3) / 10).clamp(2, 18).min((span / 2).max(1));
    let rgb = peak_argb & 0x00FF_FFFF;
    let stride = panel.width as usize;
    for i in 0..span {
        let dist = i.min(span - 1 - i);
        let factor = if dist < taper {
            let u = (dist + 1) as f32 / (taper + 1) as f32;
            u * u * (3.0 - 2.0 * u)
        } else {
            1.0
        };
        let a = ((peak_a as f32) * factor).round().clamp(0.0, 255.0) as u32;
        if a == 0 {
            continue;
        }
        let src = (a << 24) | rgb;
        let col = (x0 + i) as usize;
        for row in y0..y1 {
            let idx = row * stride + col;
            panel.pixels[idx] = blend_word_argb(panel.pixels[idx], src);
        }
    }
}

/// Draws a crisp geometric micro-triangle centered at `(cx, cy)` pointing
/// inward away from `edge` (`Left` -> `▸`, `Right` -> `◂`, `Top` -> `▾`, `Bottom` -> `▴`).
pub(super) fn draw_micro_triangle(
    panel: &mut hud::Panel,
    cx: u32,
    cy: u32,
    half_base: u32,
    edge: CollapsedEdgeSide,
    col: u32,
) {
    let depth = half_base.max(1);
    match edge {
        CollapsedEdgeSide::Left => {
            // Points Right (`▸`)
            let x0 = cx.saturating_sub(depth / 2);
            for i in 0..=depth {
                let half = depth - i;
                let y0 = cy.saturating_sub(half);
                let h = half * 2 + 1;
                blend_rect_argb(panel, x0 + i, y0, 1, h, col);
            }
        }
        CollapsedEdgeSide::Right => {
            // Points Left (`◂`)
            let tip_x = cx.saturating_sub(depth / 2);
            for i in 0..=depth {
                let half = i;
                let y0 = cy.saturating_sub(half);
                let h = half * 2 + 1;
                blend_rect_argb(panel, tip_x + i, y0, 1, h, col);
            }
        }
        CollapsedEdgeSide::Top => {
            // Points Down (`▾`)
            let y0 = cy.saturating_sub(depth / 2);
            for i in 0..=depth {
                let half = depth - i;
                let x0 = cx.saturating_sub(half);
                let w = half * 2 + 1;
                blend_rect_argb(panel, x0, y0 + i, w, 1, col);
            }
        }
        CollapsedEdgeSide::Bottom => {
            // Points Up (`▴`)
            let tip_y = cy.saturating_sub(depth / 2);
            for i in 0..=depth {
                let half = i;
                let x0 = cx.saturating_sub(half);
                let w = half * 2 + 1;
                blend_rect_argb(panel, x0, tip_y + i, w, 1, col);
            }
        }
    }
}

#[inline]
const fn lerp_word_argb(
    dst: u32,
    out_a: u32,
    out_r: u32,
    out_g: u32,
    out_b: u32,
    keep: u32,
) -> u32 {
    let mix = 255 - keep;
    let a = div255(((dst >> 24) & 0xFF) * keep + out_a * mix);
    let r = div255(((dst >> 16) & 0xFF) * keep + out_r * mix);
    let g = div255(((dst >> 8) & 0xFF) * keep + out_g * mix);
    let b = div255((dst & 0xFF) * keep + out_b * mix);
    (a << 24) | (r << 16) | (g << 8) | b
}

/// Smoothly feathers the 4 inner edges of an embedded viewport rectangle into
/// `outer_argb` so the Node Graph canvas melts seamlessly into Studio glass.
pub(crate) fn feather_rect_edges(
    panel: &mut hud::Panel,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    feather: u32,
    outer_argb: u32,
) {
    if feather == 0 || w < 4 || h < 4 || panel.width == 0 || panel.height == 0 {
        return;
    }
    let x0 = x.min(panel.width);
    let y0 = y.min(panel.height);
    let x1 = x.saturating_add(w).min(panel.width);
    let y1 = y.saturating_add(h).min(panel.height);
    let rw = x1.saturating_sub(x0) as usize;
    let rh = y1.saturating_sub(y0) as usize;
    if rw < 4 || rh < 4 {
        return;
    }
    let f = (feather as usize).min(rw / 4).min(rh / 4).clamp(1, 64);
    let mut ramp = [0u32; 64];
    let inv = 1.0 / (f + 1) as f32;
    for (i, slot) in ramp.iter_mut().take(f).enumerate() {
        let u = (i + 1) as f32 * inv;
        let s = u * u * (3.0 - 2.0 * u);
        *slot = (s * 255.0).round().clamp(0.0, 255.0) as u32;
    }
    let out_a = (outer_argb >> 24) & 0xFF;
    let out_r = (outer_argb >> 16) & 0xFF;
    let out_g = (outer_argb >> 8) & 0xFF;
    let out_b = outer_argb & 0xFF;
    let stride = panel.width as usize;

    for ly in 0..rh {
        let dy = ly.min(rh - 1 - ly);
        let row_base = ((y0 as usize) + ly) * stride + (x0 as usize);
        let row = &mut panel.pixels[row_base..row_base + rw];
        if dy < f {
            let sy = ramp[dy];
            for lx in 0..f {
                let keep = ramp[lx].min(sy);
                row[lx] = lerp_word_argb(row[lx], out_a, out_r, out_g, out_b, keep);
                let rx = rw - 1 - lx;
                row[rx] = lerp_word_argb(row[rx], out_a, out_r, out_g, out_b, keep);
            }
            for px in &mut row[f..rw - f] {
                *px = lerp_word_argb(*px, out_a, out_r, out_g, out_b, sy);
            }
        } else {
            // Only left and right `f` columns need feathering on interior rows.
            for (lx, &keep) in ramp.iter().take(f).enumerate() {
                row[lx] = lerp_word_argb(row[lx], out_a, out_r, out_g, out_b, keep);
                let rx = rw - 1 - lx;
                row[rx] = lerp_word_argb(row[rx], out_a, out_r, out_g, out_b, keep);
            }
        }
    }
}

/// Smoothly feathers the outer 4-sided perimeter of a floating panel or pill
/// from 0% alpha into its glass fill for a borderless flat transition.
pub(super) fn feather_panel_perimeter(panel: &mut hud::Panel, fx: u32, fy: u32) {
    let w = panel.width as usize;
    let h = panel.height as usize;
    if w < 4 || h < 4 || (fx == 0 && fy == 0) {
        return;
    }
    let fx = (fx as usize).min(w / 4).min(64);
    let fy = (fy as usize).min(h / 4).min(64);
    let mut rx_ramp = [255u32; 64];
    let mut ry_ramp = [255u32; 64];
    if fx > 0 {
        let inv = 1.0 / (fx + 1) as f32;
        for (i, slot) in rx_ramp.iter_mut().take(fx).enumerate() {
            let u = (i + 1) as f32 * inv;
            *slot = (u * u * (3.0 - 2.0 * u) * 255.0).round().clamp(0.0, 255.0) as u32;
        }
    }
    if fy > 0 {
        let inv = 1.0 / (fy + 1) as f32;
        for (i, slot) in ry_ramp.iter_mut().take(fy).enumerate() {
            let u = (i + 1) as f32 * inv;
            *slot = (u * u * (3.0 - 2.0 * u) * 255.0).round().clamp(0.0, 255.0) as u32;
        }
    }
    for y in 0..h {
        let dy = y.min(h - 1 - y);
        let row = &mut panel.pixels[y * w..(y + 1) * w];
        if fy > 0 && dy < fy {
            let sy = ry_ramp[dy];
            for x in 0..fx {
                let s_xy = div255(rx_ramp[x] * sy);
                let l = row[x];
                row[x] = (div255((l >> 24) * s_xy) << 24) | (l & 0x00FF_FFFF);
                let r_idx = w - 1 - x;
                let r = row[r_idx];
                row[r_idx] = (div255((r >> 24) * s_xy) << 24) | (r & 0x00FF_FFFF);
            }
            for px in &mut row[fx..w - fx] {
                let word = *px;
                *px = (div255((word >> 24) * sy) << 24) | (word & 0x00FF_FFFF);
            }
        } else if fx > 0 {
            for (x, &sx) in rx_ramp.iter().take(fx).enumerate() {
                let l = row[x];
                row[x] = (div255((l >> 24) * sx) << 24) | (l & 0x00FF_FFFF);
                let r_idx = w - 1 - x;
                let r = row[r_idx];
                row[r_idx] = (div255((r >> 24) * sx) << 24) | (r & 0x00FF_FFFF);
            }
        }
    }
}

/// Highlights a docked resize edge on hover/drag (or AI co-creation pulse)
/// with a smooth 2D gradient (cubic fade across the feathered edge band and
/// smoothstep taper toward both ends), replacing any hard border line or
/// short centered grip pill.
fn draw_dock_edge_glow(
    panel: &mut hud::Panel,
    dock: InspectorDock,
    feather: u32,
    s: u32,
    accent: u32,
    intensity: f32,
) {
    let intensity = intensity.clamp(0.0, 1.5);
    if feather == 0 || panel.width == 0 || panel.height == 0 || intensity < 0.01 {
        return;
    }
    let w = panel.width as usize;
    let h = panel.height as usize;
    let rgb = accent & 0x00FF_FFFF;
    let peak_a = (152.0_f32 * intensity).min(220.0);
    let inner_spill = (3 * s) as usize;
    let f_us = feather as usize;

    let smoothstep = |t: f32| {
        let c = t.clamp(0.0, 1.0);
        c * c * (3.0 - 2.0 * c)
    };

    match dock {
        InspectorDock::Bottom => {
            let taper = (w / 8).clamp(1, (72 * s) as usize).min(w / 2);
            let inv_taper = 1.0 / taper.max(1) as f32;
            let max_y = (f_us + inner_spill).min(h);
            for y in 0..max_y {
                let cross = if y < f_us {
                    let u = (y + 1) as f32 / f_us as f32;
                    u * u * u
                } else {
                    let v = 1.0 - (y - f_us + 1) as f32 / (inner_spill + 1) as f32;
                    v * v
                };
                let full_a = (peak_a * cross).round().clamp(0.0, 255.0) as u32;
                if full_a == 0 {
                    continue;
                }
                let row = &mut panel.pixels[y * w..(y + 1) * w];
                for x in 0..taper {
                    let along = smoothstep((x + 1) as f32 * inv_taper);
                    let a = ((full_a as f32) * along).round().clamp(0.0, 255.0) as u32;
                    if a > 0 {
                        let src = (a << 24) | rgb;
                        row[x] = blend_word_argb(row[x], src);
                        let rx = w - 1 - x;
                        row[rx] = blend_word_argb(row[rx], src);
                    }
                }
                if taper < w - taper {
                    let src = (full_a << 24) | rgb;
                    let mut last_d = row[taper];
                    let mut last_o = blend_word_argb(last_d, src);
                    for px in &mut row[taper..w - taper] {
                        let d = *px;
                        if d == last_d {
                            *px = last_o;
                        } else {
                            last_d = d;
                            last_o = blend_word_argb(d, src);
                            *px = last_o;
                        }
                    }
                }
            }
        }
        InspectorDock::Right | InspectorDock::Left => {
            let taper = (h / 8).clamp(1, (72 * s) as usize).min(h / 2);
            let inv_taper = 1.0 / taper.max(1) as f32;
            let band = (f_us + inner_spill).min(w).min(64);
            let mut cross_a = [0u32; 64];
            for (k, slot) in cross_a.iter_mut().take(band).enumerate() {
                let cross = if k < f_us {
                    let u = (k + 1) as f32 / f_us as f32;
                    u * u * u
                } else {
                    let v = 1.0 - (k - f_us + 1) as f32 / (inner_spill + 1) as f32;
                    v * v
                };
                *slot = (peak_a * cross).round().clamp(0.0, 255.0) as u32;
            }
            let right_dock = dock == InspectorDock::Right;
            for y in 0..h {
                let d = (y + 1).min(h - y);
                let along_255 = if d < taper {
                    (smoothstep(d as f32 * inv_taper) * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as u32
                } else {
                    255
                };
                if along_255 == 0 {
                    continue;
                }
                let row = &mut panel.pixels[y * w..(y + 1) * w];
                for (k, &ca) in cross_a.iter().take(band).enumerate() {
                    let a = if along_255 == 255 {
                        ca
                    } else {
                        div255(ca * along_255)
                    };
                    if a > 0 {
                        let col = if right_dock { k } else { w - 1 - k };
                        row[col] = blend_word_argb(row[col], (a << 24) | rgb);
                    }
                }
            }
        }
        InspectorDock::Float => {}
    }
}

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
        let s = scale.max(1);
        self.layout.scale = s;
        self.last_win = (win_w, win_h);
        self.last_preview_node = info.preview_node.clone();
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
            && !self.portrait_auto_folded
            && self.tab == InspectorTab::Graph
            && !self.graph_canvas_collapsed
            && win_w < 480 * s
            && win_h > win_w
        {
            self.graph_params_collapsed = true;
            self.portrait_auto_folded = true;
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
            || self.graph_canvas_collapsed
            || self.param_popover.is_some()
        {
            return None;
        }
        let (cy0, cy1) = self.graph.render_cached_viewport(
            panel,
            session,
            info.preview_node.as_deref(),
            &info.stats.busiest_nodes,
            info.anim_time,
            self.theme,
        )?;
        if let Some((fy0, fy1)) = self.draw_footer_bar(panel, session, info, true) {
            Some((cy0.min(fy0), cy1.max(fy1)))
        } else {
            Some((cy0, cy1))
        }
    }

    /// Fast-path 24 Hz living dataflow update: when only `anim_time` changed
    /// on the active `GRAPH` tab, repaints solely the cached graph canvas
    /// animation layer in place without re-rendering chrome, buttons, text, or
    /// parameters. Returns the dirty panel row band `(y0, y1)` for partial GPU
    /// upload, or `None` when a full [`Self::render_into_panel`] pass is needed.
    pub fn render_graph_animation_only(
        &mut self,
        panel: &mut hud::Panel,
        anim_time: f32,
    ) -> Option<(u32, u32)> {
        if !self.open
            || self.tab != InspectorTab::Graph
            || self.graph_canvas_collapsed
            || self.param_popover.is_some()
        {
            return None;
        }
        self.graph.render_animation_only(panel, anim_time)
    }

    fn render_collapsed_pill(
        &mut self,
        out_panel: &mut hud::Panel,
        info: &InspectorFrameInfo,
        win_w: u32,
        win_h: u32,
        s: u32,
    ) {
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
            match &info.protocol.listen_addr {
                Some(addr) => {
                    let port = addr.rsplit(':').next().unwrap_or(addr.as_str());
                    format!(":{port} · {ms_tag}")
                }
                None if info.protocol.serving => format!("live · {ms_tag}"),
                None if info.pen_active => format!("pen · {ms_tag}"),
                None => ms_tag,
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
                8 * s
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

        // Register resize handles FIRST (highest hit-test priority).
        if active_drag.is_none() && !is_max {
            let edge_t = if docked {
                if visual_dock == InspectorDock::Bottom {
                    top_feather.max(10 * s)
                } else {
                    side_feather.max(10 * s)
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
        let capsule_lbl = if self.capsule_count_cache > 0 {
            format!("capsule({})", self.capsule_count_cache)
        } else {
            "capsule".to_owned()
        };
        let node_count = session.graph().map(|g| g.nodes.len()).unwrap_or(0);
        let graph_lbl = if node_count > 0 {
            format!("graph({node_count})")
        } else {
            "graph".to_owned()
        };
        let session_lbl = if self.protocol_seq > 0 {
            format!("session({})", self.protocol_seq)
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
            self.search_open,
            HitTarget::ToggleSearch,
        );

        // ---- Optional single-row contextual Search Bar (slides cleanly below tabs) ----
        let search_bar_y = tab_y + tab_h;
        let search_bar_h = if self.search_open { 18 * s } else { 0 };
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
        if self.search_open {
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
                let feather = if visual_dock == InspectorDock::Bottom {
                    top_feather
                } else {
                    side_feather
                };
                let edge_intensity = if self.motion.ticked_by_host {
                    self.motion.edge_hover + 0.42 * self.motion.edge_drag
                } else if resize_hot {
                    if self.panel_resize.is_some() {
                        1.42
                    } else {
                        1.0
                    }
                } else {
                    0.0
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

        let has_query = !self.search_query.trim().is_empty();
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
        if self.search_focused {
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
        if self.search_query.is_empty() {
            let placeholder = match self.tab {
                InspectorTab::Capsule => "find in capsule...",
                InspectorTab::Graph if self.graph_pane_mode == super::GraphPaneMode::Kernel => {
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
            if self.search_focused {
                hud::fill_rect_argb(panel, text_x, btn_y + 2 * s, s, 8 * s, pal.accent);
            }
        } else {
            let chars: Vec<char> = self.search_query.chars().collect();
            let cur = self.search_cursor.min(chars.len());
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
            if self.search_focused {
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_pane_splitter(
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
        let glow_t = if hot {
            if self.motion.ticked_by_host {
                self.motion.splitter_hot.max(0.18)
            } else {
                1.0
            }
        } else {
            0.0
        };
        if wide {
            let div_x = x + w / 2;
            if glow_t > 0.02 {
                draw_tapered_v(
                    panel,
                    div_x.saturating_sub(2 * s),
                    y + 2 * s,
                    (4 * s).max(2),
                    h.saturating_sub(4 * s),
                    crate::theme::scale_alpha_f32(pal.accent, 0.22 * glow_t),
                );
                draw_tapered_v(
                    panel,
                    div_x.saturating_sub(s / 2),
                    y + 4 * s,
                    (2 * s).max(1),
                    h.saturating_sub(8 * s),
                    crate::theme::scale_alpha_f32(pal.accent, 0.78 * glow_t),
                );
            } else {
                draw_tapered_v(
                    panel,
                    div_x,
                    y + 8 * s,
                    s,
                    h.saturating_sub(16 * s),
                    crate::theme::scale_alpha(pal.muted, 1, 6),
                );
            }
            // Hover-only whisper bidirectional fold chevrons flanking the center grab zone
            // (never covering the exact center so drag and double-click stay unobstructed).
            if hovered && !dragging && h >= 56 * s {
                let mid_y = y + h / 2;
                let btn_w = w.max(8 * s);
                let btn_h = 12 * s;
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
                    if b_hov {
                        blend_rect_argb(
                            panel,
                            bx,
                            by,
                            btn_w,
                            btn_h,
                            crate::theme::scale_alpha_f32(
                                pal.row_sel_bg,
                                self.mist_alpha(0.45, 0.80),
                            ),
                        );
                    }
                    let tri_col = if b_hov {
                        pal.ivory
                    } else {
                        crate::theme::scale_alpha(pal.ivory, 3, 4)
                    };
                    draw_micro_triangle(panel, bx + btn_w / 2, by + btn_h / 2, 2 * s, dir, tri_col);
                    self.layout
                        .hits
                        .push((b_rect, HitTarget::SplitterFold { kind, side }));
                }
            }
        } else {
            let div_y = y + h / 2;
            if glow_t > 0.02 {
                draw_tapered_h(
                    panel,
                    x + 2 * s,
                    div_y.saturating_sub(2 * s),
                    w.saturating_sub(4 * s),
                    (4 * s).max(2),
                    crate::theme::scale_alpha_f32(pal.accent, 0.22 * glow_t),
                );
                draw_tapered_h(
                    panel,
                    x + 4 * s,
                    div_y.saturating_sub(s / 2),
                    w.saturating_sub(8 * s),
                    (2 * s).max(1),
                    crate::theme::scale_alpha_f32(pal.accent, 0.78 * glow_t),
                );
            } else {
                draw_tapered_h(
                    panel,
                    x + 8 * s,
                    div_y,
                    w.saturating_sub(16 * s),
                    s,
                    crate::theme::scale_alpha(pal.muted, 1, 6),
                );
            }
            if hovered && !dragging && w >= 56 * s {
                let mid_x = x + w / 2;
                let btn_w = 12 * s;
                let btn_h = h.max(8 * s);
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
                    if b_hov {
                        blend_rect_argb(
                            panel,
                            bx,
                            by,
                            btn_w,
                            btn_h,
                            crate::theme::scale_alpha_f32(
                                pal.row_sel_bg,
                                self.mist_alpha(0.45, 0.80),
                            ),
                        );
                    }
                    let tri_col = if b_hov {
                        pal.ivory
                    } else {
                        crate::theme::scale_alpha(pal.ivory, 3, 4)
                    };
                    draw_micro_triangle(panel, bx + btn_w / 2, by + btn_h / 2, 2 * s, dir, tri_col);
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

    /// Renders a razor-slim, box-free seamless collapsed pane edge handle:
    /// zero rectangular strip and zero stacked vertical letters — only a
    /// gossamer full-length tapered light filament and a minimalist centered
    /// floating micro-triangle pointing inward (matching the minimized Studio
    /// corner triangle). On hover, a soft directional accent aura dissolves
    /// inward from the edge.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_collapsed_pane_edge(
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

        // 1. Hover-only directional inward light aura (0 -> peak -> 0, zero hard box).
        if hovered {
            let rgb = pal.accent & 0x00FF_FFFF;
            let peak_a = 46.0_f32;
            match side {
                CollapsedEdgeSide::Left | CollapsedEdgeSide::Right => {
                    let span = w.max(1);
                    for dx in 0..span {
                        let t = if side == CollapsedEdgeSide::Left {
                            1.0 - (dx as f32 / span as f32)
                        } else {
                            (dx + 1) as f32 / span as f32
                        };
                        let a = (peak_a * t * t).round().clamp(0.0, 255.0) as u32;
                        if a > 0 {
                            blend_rect_argb(panel, x + dx, y, 1, h, (a << 24) | rgb);
                        }
                    }
                }
                CollapsedEdgeSide::Top | CollapsedEdgeSide::Bottom => {
                    let span = h.max(1);
                    for dy in 0..span {
                        let t = if side == CollapsedEdgeSide::Top {
                            1.0 - (dy as f32 / span as f32)
                        } else {
                            (dy + 1) as f32 / span as f32
                        };
                        let a = (peak_a * t * t).round().clamp(0.0, 255.0) as u32;
                        if a > 0 {
                            blend_rect_argb(panel, x, y + dy, w, 1, (a << 24) | rgb);
                        }
                    }
                }
            }
        }

        // 2. Gossamer tapered light filament running gracefully along the collapsed border.
        let line_col = if hovered {
            crate::theme::scale_alpha(pal.accent, 4, 5)
        } else if has_status {
            crate::theme::scale_alpha(pal.accent, 2, 5)
        } else {
            crate::theme::scale_alpha(pal.muted, 1, 4)
        };
        let line_t = if hovered { (2 * s).max(1) } else { s };
        match side {
            CollapsedEdgeSide::Left => {
                draw_tapered_v(
                    panel,
                    x,
                    y + 6 * s,
                    line_t,
                    h.saturating_sub(12 * s),
                    line_col,
                );
            }
            CollapsedEdgeSide::Right => {
                draw_tapered_v(
                    panel,
                    x + w.saturating_sub(line_t),
                    y + 6 * s,
                    line_t,
                    h.saturating_sub(12 * s),
                    line_col,
                );
            }
            CollapsedEdgeSide::Top => {
                draw_tapered_h(
                    panel,
                    x + 6 * s,
                    y,
                    w.saturating_sub(12 * s),
                    line_t,
                    line_col,
                );
            }
            CollapsedEdgeSide::Bottom => {
                draw_tapered_h(
                    panel,
                    x + 6 * s,
                    y + h.saturating_sub(line_t),
                    w.saturating_sub(12 * s),
                    line_t,
                    line_col,
                );
            }
        }

        // 3. Minimalist floating inward-pointing micro-triangle at the center.
        let nudge = if hovered { s } else { 0 };
        let (cx, cy) = match side {
            CollapsedEdgeSide::Left => (x + w / 2 + nudge, y + h / 2),
            CollapsedEdgeSide::Right => (x + w / 2 - nudge.min(w / 2), y + h / 2),
            CollapsedEdgeSide::Top => (x + w / 2, y + h / 2 + nudge),
            CollapsedEdgeSide::Bottom => (x + w / 2, y + h / 2 - nudge.min(h / 2)),
        };
        let tri_col = if hovered {
            pal.ivory
        } else if has_status {
            pal.accent
        } else {
            crate::theme::scale_alpha(pal.ivory, 3, 5)
        };
        draw_micro_triangle(panel, cx, cy, 2 * s, side, tri_col);
        self.layout.hits.push((rect, target));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_scrollbar(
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
    fn draw_theme_button(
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
    fn draw_opacity_slider(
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
    fn draw_maximize_button(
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
    fn draw_dock_button(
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
    fn draw_dock_blend_button(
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
    pub(super) fn draw_button(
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
