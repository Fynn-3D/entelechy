//! Hardware-independent glass, feathering, tapered-divider, chevron, and
//! breathing-seam raster primitives shared across all Studio Inspector panels.

use entelechy_stage::hud;

use super::super::{BreathingSeamKind, CollapsedEdgeSide, InspectorDock};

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
pub(crate) const fn blend_word_argb(dst: u32, src: u32) -> u32 {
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
pub(in crate::inspector) fn draw_micro_triangle(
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
pub(in crate::inspector) fn feather_panel_perimeter(panel: &mut hud::Panel, fx: u32, fy: u32) {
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

/// Smooth 0..1 serene ambient breathing wave (4.0s period; exact 0.0 at t=0
/// so deterministic headless snapshots stay stable).
#[inline]
pub(in crate::inspector) fn seam_breath(anim_time: f32) -> f32 {
    if !anim_time.is_finite() {
        return 0.0;
    }
    0.5 - 0.5 * (anim_time * (std::f32::consts::TAU / 4.0)).cos()
}

#[inline]
fn point_seg_dist_t(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
    let abx = bx - ax;
    let aby = by - ay;
    let len_sq = abx * abx + aby * aby;
    let t = if len_sq > 1e-6 {
        (((px - ax) * abx + (py - ay) * aby) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - (ax + abx * t);
    let dy = py - (ay + aby * t);
    (dx.hypot(dy), t)
}

/// Draws a soft feathered radial mist halo + anti-aliased tapered open chevron
/// (`›`, `‹`, `⌄`, `⌃`) matching the outer dock seam's silky aurora aesthetic
/// (zero hard rectangular hover box, zero stepped blocky triangle).
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_soft_chevron(
    panel: &mut hud::Panel,
    cx: u32,
    cy: u32,
    half_size: f32,
    edge: CollapsedEdgeSide,
    accent: u32,
    ivory: u32,
    intensity: f32,
    s: u32,
) {
    if panel.width == 0 || panel.height == 0 || intensity < 0.01 {
        return;
    }
    let intensity = intensity.clamp(0.0, 1.25);
    let sf = s.max(1) as f32;
    let sz = half_size.max(2.0 * sf);
    let fcx = cx as f32 + 0.5;
    let fcy = cy as f32 + 0.5;
    let (tip, arm_a, arm_b) = match edge {
        CollapsedEdgeSide::Left => (
            (fcx + sz * 0.45, fcy),
            (fcx - sz * 0.55, fcy - sz),
            (fcx - sz * 0.55, fcy + sz),
        ),
        CollapsedEdgeSide::Right => (
            (fcx - sz * 0.45, fcy),
            (fcx + sz * 0.55, fcy - sz),
            (fcx + sz * 0.55, fcy + sz),
        ),
        CollapsedEdgeSide::Top => (
            (fcx, fcy + sz * 0.45),
            (fcx - sz, fcy - sz * 0.55),
            (fcx + sz, fcy - sz * 0.55),
        ),
        CollapsedEdgeSide::Bottom => (
            (fcx, fcy - sz * 0.45),
            (fcx - sz, fcy + sz * 0.55),
            (fcx + sz, fcy + sz * 0.55),
        ),
    };

    let halo_r = sz * 2.45;
    let pad = halo_r.ceil() as i32 + 1;
    let x0 = (cx as i32 - pad).max(0) as u32;
    let y0 = (cy as i32 - pad).max(0) as u32;
    let x1 = (cx as i32 + pad + 1).min(panel.width as i32).max(0) as u32;
    let y1 = (cy as i32 + pad + 1).min(panel.height as i32).max(0) as u32;
    let stride = panel.width as usize;

    let acc_r = ((accent >> 16) & 0xFF) as f32;
    let acc_g = ((accent >> 8) & 0xFF) as f32;
    let acc_b = (accent & 0xFF) as f32;
    let iv_r = ((ivory >> 16) & 0xFF) as f32;
    let iv_g = ((ivory >> 8) & 0xFF) as f32;
    let iv_b = (ivory & 0xFF) as f32;
    let acc_rgb = accent & 0x00FF_FFFF;
    let core_mix = (0.30 + 0.55 * intensity).clamp(0.0, 0.92);

    for py in y0..y1 {
        let fy = py as f32 + 0.5;
        let row = (py as usize) * stride;
        for px in x0..x1 {
            let fx = px as f32 + 0.5;
            let dc = (fx - fcx).hypot(fy - fcy);
            if dc > halo_r {
                continue;
            }
            let u = (1.0 - dc / halo_r).clamp(0.0, 1.0);
            let halo_a = (0.34 * intensity * u * u * u * 255.0).round() as u32;
            let mut dst = panel.pixels[row + px as usize];
            if halo_a > 0 {
                dst = blend_word_argb(dst, (halo_a.min(255) << 24) | acc_rgb);
            }

            let (da, ta) = point_seg_dist_t(fx, fy, tip.0, tip.1, arm_a.0, arm_a.1);
            let (db, tb) = point_seg_dist_t(fx, fy, tip.0, tip.1, arm_b.0, arm_b.1);
            let (d, t) = if da <= db { (da, ta) } else { (db, tb) };
            let hw = (0.64 * sf) * (1.0 - 0.34 * t);
            let aa = (1.0 - (d - hw * 0.42).max(0.0) / (hw * 0.85 + 0.72)).clamp(0.0, 1.0);
            if aa > 0.01 {
                let tail_fade = 1.0 - 0.34 * t * t;
                let core_a = (aa * tail_fade * (0.28 + 0.68 * intensity) * 255.0)
                    .round()
                    .clamp(0.0, 245.0) as u32;
                if core_a > 0 {
                    let mix = core_mix * (1.0 - 0.35 * t);
                    let r = (acc_r + (iv_r - acc_r) * mix).round().clamp(0.0, 255.0) as u32;
                    let g = (acc_g + (iv_g - acc_g) * mix).round().clamp(0.0, 255.0) as u32;
                    let b = (acc_b + (iv_b - acc_b) * mix).round().clamp(0.0, 255.0) as u32;
                    dst = blend_word_argb(dst, (core_a << 24) | (r << 16) | (g << 8) | b);
                }
            }
            panel.pixels[row + px as usize] = dst;
        }
    }
}

/// Secondary feathered aurora seam for internal 2-pane splitters: slimmer and
/// gentler than the primary outer dock edge (`draw_dock_edge_glow`) with the
/// exact same smooth cubic-bell falloff and end-taper (zero sharp 1px line).
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_feathered_splitter_seam(
    panel: &mut hud::Panel,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    wide: bool,
    accent: u32,
    intensity: f32,
    hot_t: f32,
    s: u32,
) {
    let intensity = intensity.clamp(0.0, 1.4);
    if panel.width == 0 || panel.height == 0 || intensity < 0.01 {
        return;
    }
    let rgb = accent & 0x00FF_FFFF;
    let peak_a = (108.0_f32 * intensity).min(176.0);
    let half_r = (2.6 + 1.8 * hot_t.clamp(0.0, 1.0)) * (s.max(1) as f32);
    let pad = half_r.ceil() as i32;
    let stride = panel.width as usize;
    let smoothstep = |t: f32| {
        let c = t.clamp(0.0, 1.0);
        c * c * (3.0 - 2.0 * c)
    };

    if wide {
        let y0 = (y + 2 * s).min(panel.height);
        let y1 = y.saturating_add(h).saturating_sub(2 * s).min(panel.height);
        if y1 <= y0 {
            return;
        }
        let span = (y1 - y0) as usize;
        let taper = (span / 7).clamp(1, (44 * s) as usize).min(span / 2);
        let inv_taper = 1.0 / taper.max(1) as f32;
        let center_x = (x + w / 2) as i32;
        let x0 = (center_x - pad).max(0) as u32;
        let x1 = (center_x + pad + 1).min(panel.width as i32).max(0) as u32;
        let mut cross_a = [0u32; 48];
        let cols = ((x1 - x0) as usize).min(48);
        for (i, slot) in cross_a.iter_mut().take(cols).enumerate() {
            let d = ((x0 as i32 + i as i32) - center_x).abs() as f32;
            let u = (1.0 - d / half_r).clamp(0.0, 1.0);
            let cross = u * u * (0.45 + 0.55 * u);
            *slot = (peak_a * cross).round().clamp(0.0, 255.0) as u32;
        }
        for row_i in 0..span {
            let d_end = (row_i + 1).min(span - row_i);
            let along_255 = if d_end < taper {
                (smoothstep(d_end as f32 * inv_taper) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u32
            } else {
                255
            };
            if along_255 == 0 {
                continue;
            }
            let row = ((y0 as usize) + row_i) * stride;
            for (i, &ca) in cross_a.iter().take(cols).enumerate() {
                let a = if along_255 == 255 {
                    ca
                } else {
                    div255(ca * along_255)
                };
                if a > 0 {
                    let idx = row + (x0 as usize) + i;
                    panel.pixels[idx] = blend_word_argb(panel.pixels[idx], (a << 24) | rgb);
                }
            }
        }
    } else {
        let x0 = (x + 2 * s).min(panel.width);
        let x1 = x.saturating_add(w).saturating_sub(2 * s).min(panel.width);
        if x1 <= x0 {
            return;
        }
        let span = (x1 - x0) as usize;
        let taper = (span / 7).clamp(1, (44 * s) as usize).min(span / 2);
        let inv_taper = 1.0 / taper.max(1) as f32;
        let center_y = (y + h / 2) as i32;
        let y0 = (center_y - pad).max(0) as u32;
        let y1 = (center_y + pad + 1).min(panel.height as i32).max(0) as u32;
        for py in y0..y1 {
            let d = (py as i32 - center_y).abs() as f32;
            let u = (1.0 - d / half_r).clamp(0.0, 1.0);
            let cross = u * u * (0.45 + 0.55 * u);
            let full_a = (peak_a * cross).round().clamp(0.0, 255.0) as u32;
            if full_a == 0 {
                continue;
            }
            let row = &mut panel.pixels
                [(py as usize) * stride + (x0 as usize)..(py as usize) * stride + (x1 as usize)];
            for i in 0..taper {
                let along = smoothstep((i + 1) as f32 * inv_taper);
                let a = ((full_a as f32) * along).round().clamp(0.0, 255.0) as u32;
                if a > 0 {
                    let src = (a << 24) | rgb;
                    row[i] = blend_word_argb(row[i], src);
                    let rx = span - 1 - i;
                    row[rx] = blend_word_argb(row[rx], src);
                }
            }
            if taper < span - taper {
                let src = (full_a << 24) | rgb;
                for px in &mut row[taper..span - taper] {
                    *px = blend_word_argb(*px, src);
                }
            }
        }
    }
}

/// Slim inward-feathered aurora mist for a collapsed inner pane edge (no hard
/// 1px line — soft shoulder on the boundary + smooth quadratic-cubic inward fade
/// + smoothstep end-taper, harmonizing with the outer dock edge at Secondary scale).
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_feathered_collapsed_seam(
    panel: &mut hud::Panel,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    side: CollapsedEdgeSide,
    accent: u32,
    intensity: f32,
    hover_t: f32,
    s: u32,
) {
    let intensity = intensity.clamp(0.0, 1.3);
    if panel.width == 0 || panel.height == 0 || w == 0 || h == 0 || intensity < 0.01 {
        return;
    }
    let rgb = accent & 0x00FF_FFFF;
    let peak_a = (104.0_f32 * intensity).min(172.0);
    let sf = s.max(1) as f32;
    let raw_span = ((5.0 + 4.5 * hover_t.clamp(0.0, 1.0)) * sf)
        .round()
        .max(3.0) as usize;
    let crest = (0.85 * sf).min((raw_span as f32) * 0.35);
    let stride = panel.width as usize;
    let smoothstep = |t: f32| {
        let c = t.clamp(0.0, 1.0);
        c * c * (3.0 - 2.0 * c)
    };
    let cross_profile = |k: usize, span: usize| -> f32 {
        let fk = k as f32;
        if fk < crest {
            let u = (fk + 0.5) / (crest + 0.5);
            0.55 + 0.45 * u * u
        } else {
            let denom = ((span as f32) - crest).max(1.0);
            let v = (1.0 - (fk - crest) / denom).clamp(0.0, 1.0);
            v * v * (0.45 + 0.55 * v)
        }
    };

    match side {
        CollapsedEdgeSide::Left | CollapsedEdgeSide::Right => {
            let y0 = (y + 3 * s).min(panel.height);
            let y1 = y.saturating_add(h).saturating_sub(3 * s).min(panel.height);
            if y1 <= y0 {
                return;
            }
            let along = (y1 - y0) as usize;
            let taper = (along / 6).clamp(1, (44 * s) as usize).min(along / 2);
            let inv_taper = 1.0 / taper.max(1) as f32;
            let span = raw_span.min(w as usize).min(48);
            let mut cross_a = [0u32; 48];
            for (k, slot) in cross_a.iter_mut().take(span).enumerate() {
                *slot = (peak_a * cross_profile(k, span)).round().clamp(0.0, 255.0) as u32;
            }
            let from_left = side == CollapsedEdgeSide::Left;
            let right_edge = x.saturating_add(w).min(panel.width) as usize;
            let left_edge = x.min(panel.width) as usize;
            for row_i in 0..along {
                let d_end = (row_i + 1).min(along - row_i);
                let along_255 = if d_end < taper {
                    (smoothstep(d_end as f32 * inv_taper) * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as u32
                } else {
                    255
                };
                if along_255 == 0 {
                    continue;
                }
                let row = ((y0 as usize) + row_i) * stride;
                for (k, &ca) in cross_a.iter().take(span).enumerate() {
                    let a = if along_255 == 255 {
                        ca
                    } else {
                        div255(ca * along_255)
                    };
                    if a > 0 {
                        let col = if from_left {
                            left_edge + k
                        } else {
                            right_edge.saturating_sub(1 + k)
                        };
                        if col < panel.width as usize {
                            panel.pixels[row + col] =
                                blend_word_argb(panel.pixels[row + col], (a << 24) | rgb);
                        }
                    }
                }
            }
        }
        CollapsedEdgeSide::Top | CollapsedEdgeSide::Bottom => {
            let x0 = (x + 3 * s).min(panel.width);
            let x1 = x.saturating_add(w).saturating_sub(3 * s).min(panel.width);
            if x1 <= x0 {
                return;
            }
            let along = (x1 - x0) as usize;
            let taper = (along / 6).clamp(1, (44 * s) as usize).min(along / 2);
            let inv_taper = 1.0 / taper.max(1) as f32;
            let span = raw_span.min(h as usize).min(48);
            let from_top = side == CollapsedEdgeSide::Top;
            let top_edge = y.min(panel.height) as usize;
            let bot_edge = y.saturating_add(h).min(panel.height) as usize;
            for k in 0..span {
                let full_a = (peak_a * cross_profile(k, span)).round().clamp(0.0, 255.0) as u32;
                if full_a == 0 {
                    continue;
                }
                let py = if from_top {
                    top_edge + k
                } else {
                    bot_edge.saturating_sub(1 + k)
                };
                if py >= panel.height as usize {
                    continue;
                }
                let row =
                    &mut panel.pixels[py * stride + (x0 as usize)..py * stride + (x1 as usize)];
                for i in 0..taper {
                    let along_f = smoothstep((i + 1) as f32 * inv_taper);
                    let a = ((full_a as f32) * along_f).round().clamp(0.0, 255.0) as u32;
                    if a > 0 {
                        let src = (a << 24) | rgb;
                        row[i] = blend_word_argb(row[i], src);
                        let rx = along - 1 - i;
                        row[rx] = blend_word_argb(row[rx], src);
                    }
                }
                if taper < along - taper {
                    let src = (full_a << 24) | rgb;
                    for px in &mut row[taper..along - taper] {
                        *px = blend_word_argb(*px, src);
                    }
                }
            }
        }
    }
}

pub(super) fn snapshot_panel_rect(
    panel: &hud::Panel,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
) -> Option<(u32, u32, u32, u32, Vec<u32>)> {
    if panel.width == 0 || panel.height == 0 {
        return None;
    }
    let rx0 = x.min(panel.width);
    let ry0 = y.min(panel.height);
    let rx1 = x.saturating_add(w).min(panel.width);
    let ry1 = y.saturating_add(h).min(panel.height);
    if rx1 <= rx0 || ry1 <= ry0 {
        return None;
    }
    let rw = rx1 - rx0;
    let rh = ry1 - ry0;
    let mut buf = Vec::with_capacity((rw * rh) as usize);
    let stride = panel.width as usize;
    for row in ry0..ry1 {
        let start = (row as usize) * stride + (rx0 as usize);
        buf.extend_from_slice(&panel.pixels[start..start + rw as usize]);
    }
    Some((rx0, ry0, rw, rh, buf))
}

pub(super) fn paint_breathing_seam(
    panel: &mut hud::Panel,
    kind: BreathingSeamKind,
    anim_time: f32,
) {
    let breath = seam_breath(anim_time);
    match kind {
        BreathingSeamKind::DockEdge {
            dock,
            feather,
            scale,
            accent,
        } => {
            let intensity = 0.15 + 0.21 * breath;
            draw_dock_edge_glow(panel, dock, feather, scale, accent, intensity);
        }
        BreathingSeamKind::PaneSplitter {
            x,
            y,
            w,
            h,
            wide,
            scale,
            accent,
        } => {
            let intensity = 0.16 + 0.22 * breath;
            draw_feathered_splitter_seam(panel, x, y, w, h, wide, accent, intensity, 0.0, scale);
        }
        BreathingSeamKind::CollapsedEdge {
            x,
            y,
            w,
            h,
            side,
            scale,
            accent,
            ivory,
            has_status,
        } => {
            let seam_int = if has_status {
                0.34 + 0.24 * breath
            } else {
                0.18 + 0.22 * breath
            };
            draw_feathered_collapsed_seam(panel, x, y, w, h, side, accent, seam_int, 0.0, scale);
            let cx = x + w / 2;
            let cy = y + h / 2;
            let chev_int = if has_status {
                0.56 + 0.26 * breath
            } else {
                0.36 + 0.28 * breath
            };
            draw_soft_chevron(
                panel,
                cx,
                cy,
                2.4 * scale as f32,
                side,
                accent,
                ivory,
                chev_int,
                scale,
            );
        }
    }
}

/// Highlights a docked resize edge on hover/drag (or AI co-creation pulse)
/// with a smooth 2D gradient (cubic fade across the feathered edge band and
/// smoothstep taper toward both ends), replacing any hard border line or
/// short centered grip pill.
pub(super) fn draw_dock_edge_glow(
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
            let y_pad = ((4 * s) as usize).min(h / 8);
            let span_h = h.saturating_sub(2 * y_pad);
            if span_h == 0 {
                return;
            }
            let taper = (span_h / 8).clamp(1, (72 * s) as usize).min(span_h / 2);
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
            for i in 0..span_h {
                let y = y_pad + i;
                let d = (i + 1).min(span_h - i);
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
