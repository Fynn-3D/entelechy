//! Fast fixed-point CPU rasterizers for [`super::GraphCanvas`]: quarter-res
//! bilinear nebula clouds, celestial stars, anti-aliased Bezier wires (both
//! full-thickness capsule scans and zero-`sqrt` Xiaolin-Wu fast lines for
//! 100+ node mega-graphs), and living dataflow pulse comets.

use entelechy_stage::hud;

#[derive(Clone, Copy)]
pub(super) struct ClipRect {
    pub(super) x0: i32,
    pub(super) y0: i32,
    pub(super) x1: i32,
    pub(super) y1: i32,
}

#[inline]
pub(super) const fn div255(x: u32) -> u32 {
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

#[inline]
pub(super) const fn blend_word(dst: u32, src: u32) -> u32 {
    let a = src >> 24;
    if a == 0 {
        return dst;
    }
    if a == 255 {
        return src;
    }
    let da = dst >> 24;
    if da == 0 {
        return src;
    }
    let inv = 255 - a;
    if da == 255 {
        let r = div255(((src >> 16) & 0xFF) * a + ((dst >> 16) & 0xFF) * inv);
        let g = div255(((src >> 8) & 0xFF) * a + ((dst >> 8) & 0xFF) * inv);
        let b = div255((src & 0xFF) * a + (dst & 0xFF) * inv);
        return 0xFF00_0000 | (r << 16) | (g << 8) | b;
    }
    let w_dst = div255(da * inv);
    let oa = a + w_dst;
    let oa_c = if oa > 255 { 255 } else { oa };
    let recip = RECIP_U16[oa_c as usize];
    let r = ((((src >> 16) & 0xFF) * a + ((dst >> 16) & 0xFF) * w_dst) * recip + 32768) >> 16;
    let g = ((((src >> 8) & 0xFF) * a + ((dst >> 8) & 0xFF) * w_dst) * recip + 32768) >> 16;
    let b = (((src & 0xFF) * a + (dst & 0xFF) * w_dst) * recip + 32768) >> 16;
    let r = if r > 255 { 255 } else { r };
    let g = if g > 255 { 255 } else { g };
    let b = if b > 255 { 255 } else { b };
    (oa_c << 24) | (r << 16) | (g << 8) | b
}

#[inline]
pub(super) const fn screen_add_word(dst: u32, sr: u32, sg: u32, sb: u32) -> u32 {
    let da = dst >> 24;
    let dr = (dst >> 16) & 0xFF;
    let dg = (dst >> 8) & 0xFF;
    let db = dst & 0xFF;
    let peak = if sr >= sg {
        if sr >= sb { sr } else { sb }
    } else if sg >= sb {
        sg
    } else {
        sb
    };
    let oa = da + div255(peak * (255 - da));
    let oa_c = if oa > 255 { 255 } else { oa };
    let r = if da == 0 {
        sr
    } else {
        dr + div255(sr * (255 - dr))
    };
    let g = if da == 0 {
        sg
    } else {
        dg + div255(sg * (255 - dg))
    };
    let b = if da == 0 {
        sb
    } else {
        db + div255(sb * (255 - db))
    };
    (oa_c << 24) | (r << 16) | (g << 8) | b
}

#[inline]
pub(super) fn blend_pixel(panel: &mut hud::Panel, x: i32, y: i32, clip: ClipRect, src: u32) {
    if x < clip.x0 || y < clip.y0 || x >= clip.x1 || y >= clip.y1 {
        return;
    }
    let ux = x as u32;
    let uy = y as u32;
    if ux >= panel.width || uy >= panel.height {
        return;
    }
    let idx = (uy as usize) * (panel.width as usize) + (ux as usize);
    panel.pixels[idx] = blend_word(panel.pixels[idx], src);
}

#[inline]
pub(super) fn quad_intersects_clip(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    clip: ClipRect,
    pad: f32,
) -> bool {
    let min_x = p0.0.min(p1.0).min(p2.0) - pad;
    let max_x = p0.0.max(p1.0).max(p2.0) + pad;
    let min_y = p0.1.min(p1.1).min(p2.1) - pad;
    let max_y = p0.1.max(p1.1).max(p2.1) + pad;
    max_x >= clip.x0 as f32
        && min_x <= clip.x1 as f32
        && max_y >= clip.y0 as f32
        && min_y <= clip.y1 as f32
}

#[inline]
pub(super) fn cubic_intersects_clip(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    clip: ClipRect,
    pad: f32,
) -> bool {
    let min_x = p0.0.min(p1.0).min(p2.0).min(p3.0) - pad;
    let max_x = p0.0.max(p1.0).max(p2.0).max(p3.0) + pad;
    let min_y = p0.1.min(p1.1).min(p2.1).min(p3.1) - pad;
    let max_y = p0.1.max(p1.1).max(p2.1).max(p3.1) + pad;
    max_x >= clip.x0 as f32
        && min_x <= clip.x1 as f32
        && max_y >= clip.y0 as f32
        && min_y <= clip.y1 as f32
}

/// Draws a smooth anti-aliased circular orbital ring (optionally dashed and/or
/// adorned with 4 cardinal optical reticle ticks).
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_orbital_ring(
    panel: &mut hud::Panel,
    clip: ClipRect,
    cx: f32,
    cy: f32,
    radius: f32,
    rgb_u: u32,
    alpha: f32,
    dashed: bool,
    ticks: bool,
    sf: f32,
) {
    if radius < 2.0 || alpha <= 0.01 {
        return;
    }
    let pad = radius + 4.0 * sf;
    if cx + pad < clip.x0 as f32
        || cx - pad > clip.x1 as f32
        || cy + pad < clip.y0 as f32
        || cy - pad > clip.y1 as f32
    {
        return;
    }
    let segs = ((radius * std::f32::consts::TAU * 1.15).round() as usize).clamp(36, 360);
    let step_ang = std::f32::consts::TAU / segs as f32;
    let (ds, dc) = step_ang.sin_cos();
    let mut rx = radius;
    let mut ry = 0.0f32;
    let base_a = (alpha.clamp(0.0, 1.0) * 255.0) as u32;
    let col = (base_a << 24) | (rgb_u & 0x00FF_FFFF);
    let soft_col = ((base_a * 45 / 100) << 24) | (rgb_u & 0x00FF_FFFF);
    let dash_period = (segs / 18).max(4);
    for i in 0..segs {
        let draw = !dashed || (i % dash_period) < (dash_period * 58 / 100).max(2);
        if draw {
            let fx = cx + rx;
            let fy = cy + ry;
            let ix = fx.floor() as i32;
            let iy = fy.floor() as i32;
            blend_pixel(panel, ix, iy, clip, col);
            if sf >= 1.5 {
                let frac_x = fx - ix as f32;
                let frac_y = fy - iy as f32;
                let nx = if frac_x >= 0.5 { ix + 1 } else { ix - 1 };
                let ny = if frac_y >= 0.5 { iy + 1 } else { iy - 1 };
                blend_pixel(panel, nx, iy, clip, soft_col);
                blend_pixel(panel, ix, ny, clip, soft_col);
            }
        }
        let nx = rx * dc - ry * ds;
        let ny = rx * ds + ry * dc;
        rx = nx;
        ry = ny;
    }

    if ticks {
        let tick_len = (3.2 * sf).clamp(2.0, 7.0).ceil() as i32;
        let ix = cx.round() as i32;
        let iy = cy.round() as i32;
        let r_in = (radius - 1.0 * sf).round() as i32;
        let tick_col =
            (((alpha * 1.15).clamp(0.0, 1.0) * 255.0) as u32) << 24 | (rgb_u & 0x00FF_FFFF);
        for d in 0..=tick_len {
            let o = r_in + d;
            blend_pixel(panel, ix + o, iy, clip, tick_col);
            blend_pixel(panel, ix - o, iy, clip, tick_col);
            blend_pixel(panel, ix, iy + o, clip, tick_col);
            blend_pixel(panel, ix, iy - o, clip, tick_col);
        }
    }
}

/// Draws a luminous celestial star with HDR nebula corona, tapered optical
/// diffraction flares, incandescent multi-zone core, and optional orbital
/// rings for state loops (`<~`), subgraphs (`grp:*`), preview beacons, and focus.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_celestial_star(
    panel: &mut hud::Panel,
    clip: ClipRect,
    cx: f32,
    cy: f32,
    r: f32,
    rgb: (u8, u8, u8),
    focused: bool,
    major: bool,
    near_t: f32,
    has_memory: bool,
    is_subgraph: bool,
    is_pv: bool,
    pv_rgb_u: u32,
    state_rgb_u: u32,
    breath: f32,
    sf: f32,
) {
    let near = near_t.clamp(0.0, 1.0);
    let far_soft = 0.34 + 0.66 * near;
    let rgb_u = (u32::from(rgb.0) << 16) | (u32::from(rgb.1) << 8) | u32::from(rgb.2);

    // 1. Restrained atmospheric star corona: whisper-faint from afar so zoomed-out
    //    galaxies show delicate pinpoint night-sky stars suspended inside soft nebula clouds,
    //    blooming into a luminous photosphere when zoomed close.
    let corona_mult = if focused {
        4.4 + 1.0 * near
    } else if major {
        3.2 + 0.8 * near
    } else {
        2.3 + 0.7 * near
    };
    let corona_r = (r * corona_mult * (0.95 + 0.06 * breath)).clamp(3.2 * sf, 86.0 * sf);
    let corona_step = if corona_r > 64.0 {
        4
    } else if corona_r > 20.0 {
        2
    } else {
        1
    };
    draw_radial_glow_step(
        panel,
        clip,
        cx,
        cy,
        corona_r,
        rgb,
        (if focused {
            0.33 * (0.70 + 0.30 * near)
        } else if major {
            0.20 * far_soft
        } else {
            0.12 * far_soft
        }) * breath,
        corona_step,
    );
    // Tight inner photosphere glint (delicate jewel from afar, radiant up close).
    let inner_aura_r = (r * (1.65 + 0.35 * near)).clamp(2.0 * sf, 28.0 * sf);
    let hot_rgb = (
        rgb.0.saturating_add(46),
        rgb.1.saturating_add(46),
        rgb.2.saturating_add(46),
    );
    draw_radial_glow_step(
        panel,
        clip,
        cx,
        cy,
        inner_aura_r,
        hot_rgb,
        (if focused {
            0.36 * (0.70 + 0.30 * near)
        } else if major {
            0.20 * far_soft
        } else {
            0.12 * far_soft
        }) * breath,
        if inner_aura_r > 22.0 { 2 } else { 1 },
    );

    // 2. Delicate optical diffraction spikes: omitted on ordinary distant pinpoints
    //    so zoomed-out clusters stay clean night sky, resolving into crisp telescope rays
    //    on focused/major/close-up stars.
    let ix = cx.round() as i32;
    let iy = cy.round() as i32;
    if focused || major || near > 0.22 {
        let spike_mult = if focused {
            3.2 + 1.0 * near
        } else if major {
            2.2 + 0.8 * near
        } else {
            1.4 + 0.8 * near
        };
        let spike_len = (r * spike_mult * (0.92 + 0.10 * breath)).clamp(2.0 * sf, 60.0 * sf);
        let spike_steps = spike_len.ceil() as i32;
        let inv = 1.0 / spike_steps.max(1) as f32;
        let spike_rgb = (u32::from(rgb.0.saturating_add(44)) << 16)
            | (u32::from(rgb.1.saturating_add(44)) << 8)
            | u32::from(rgb.2.saturating_add(44));
        let spike_scale = (if focused {
            205.0 * (0.72 + 0.28 * near)
        } else if major {
            148.0 * (0.45 + 0.55 * near)
        } else {
            110.0 * ((near - 0.22) / 0.78).clamp(0.0, 1.0)
        }) * breath.clamp(0.25, 1.0);
        let show_diag = focused || (major && near > 0.22) || near > 0.52;
        let diag_scale = (if focused {
            132.0 * (0.65 + 0.35 * near)
        } else if major {
            98.0 * (0.38 + 0.62 * near)
        } else {
            76.0 * near
        }) * breath.clamp(0.25, 1.0);
        let diag_max = (spike_steps * 54 / 100).max(2);
        let shoulder_max = if near > 0.45 && (focused || major) {
            (spike_steps * 28 / 100).max(2)
        } else {
            0
        };
        for d in 1..=spike_steps {
            let t = 1.0 - d as f32 * inv;
            let t2 = t * t;
            let a = (t2 * spike_scale).min(255.0) as u32;
            if a >= 4 {
                let col = (a << 24) | spike_rgb;
                blend_pixel(panel, ix - d, iy, clip, col);
                blend_pixel(panel, ix + d, iy, clip, col);
                blend_pixel(panel, ix, iy - d, clip, col);
                blend_pixel(panel, ix, iy + d, clip, col);
                if d <= shoulder_max {
                    let sa = (a * 30 / 100).min(255);
                    if sa >= 4 {
                        let scol = (sa << 24) | rgb_u;
                        blend_pixel(panel, ix - d, iy - 1, clip, scol);
                        blend_pixel(panel, ix - d, iy + 1, clip, scol);
                        blend_pixel(panel, ix + d, iy - 1, clip, scol);
                        blend_pixel(panel, ix + d, iy + 1, clip, scol);
                        blend_pixel(panel, ix - 1, iy - d, clip, scol);
                        blend_pixel(panel, ix + 1, iy - d, clip, scol);
                        blend_pixel(panel, ix - 1, iy + d, clip, scol);
                        blend_pixel(panel, ix + 1, iy + d, clip, scol);
                    }
                }
            }
            if show_diag && d <= diag_max {
                let da = (t2 * diag_scale).min(255.0) as u32;
                if da >= 4 {
                    let diag_col = (da << 24) | rgb_u;
                    blend_pixel(panel, ix - d, iy - d, clip, diag_col);
                    blend_pixel(panel, ix + d, iy - d, clip, diag_col);
                    blend_pixel(panel, ix - d, iy + d, clip, diag_col);
                    blend_pixel(panel, ix + d, iy + d, clip, diag_col);
                }
            }
        }
    }

    // 3. Crisp incandescent core -> soft chromatic rim (true night-sky starlight).
    let disc_r = r.max(0.95 * sf);
    let core_r = (disc_r * (0.40 + 0.08 * near)).max(0.60 * sf);
    let mid_r = disc_r * 0.76;
    let outer_r = disc_r + (0.55 + 0.40 * near) * sf;
    let core_r2 = core_r * core_r;
    let outer_r2 = outer_r * outer_r;
    let inv_mid = 1.0 / (mid_r - core_r).max(0.001);
    let inv_rim = 1.0 / (outer_r - mid_r).max(0.001);
    let rad = outer_r.ceil() as i32;
    let x0 = (ix - rad).max(clip.x0).max(0);
    let x1 = (ix + rad).min(clip.x1 - 1).min(panel.width as i32 - 1);
    let y0 = (iy - rad).max(clip.y0).max(0);
    let y1 = (iy + rad).min(clip.y1 - 1).min(panel.height as i32 - 1);
    let stride = panel.width as usize;
    let alpha_mul = breath.clamp(0.24, 1.0);
    let core_brightness = if focused {
        1.0
    } else if major {
        0.78 + 0.22 * near
    } else {
        0.66 + 0.30 * near
    };
    for py in y0..=y1 {
        let dy = py as f32 - cy;
        let dy2 = dy * dy;
        let row_base = (py as usize) * stride;
        for px in x0..=x1 {
            let dx = px as f32 - cx;
            let d2 = dx * dx + dy2;
            if d2 <= core_r2 {
                let ca = (248.0 * alpha_mul * core_brightness).min(255.0) as u32;
                let core_col = (ca << 24) | 0x00F6_F1E6;
                let idx = row_base + px as usize;
                panel.pixels[idx] = blend_word(panel.pixels[idx], core_col);
            } else if d2 < outer_r2 {
                let d = d2.sqrt();
                let idx = row_base + px as usize;
                if d <= mid_r {
                    let t = ((d - core_r) * inv_mid).clamp(0.0, 1.0);
                    let rr = (246.0 * (1.0 - t) + f32::from(rgb.0) * t) as u32;
                    let gg = (241.0 * (1.0 - t) + f32::from(rgb.1) * t) as u32;
                    let bb = (230.0 * (1.0 - t) + f32::from(rgb.2) * t) as u32;
                    let a = (228.0 * alpha_mul * core_brightness).min(255.0) as u32;
                    panel.pixels[idx] =
                        blend_word(panel.pixels[idx], (a << 24) | (rr << 16) | (gg << 8) | bb);
                } else {
                    let w = ((outer_r - d) * inv_rim).clamp(0.0, 1.0);
                    let a = (w * w * 205.0 * alpha_mul * core_brightness).min(255.0) as u32;
                    if a >= 6 {
                        panel.pixels[idx] = blend_word(panel.pixels[idx], (a << 24) | rgb_u);
                    }
                }
            }
        }
    }

    // 4. Expressive celestial orbital halos (emerge on focus or up close so far-view stays pure sky).
    if is_subgraph && (near > 0.14 || focused) {
        let sub_r = (disc_r * 2.0 + 1.8 * sf).max(4.5 * sf);
        draw_orbital_ring(
            panel,
            clip,
            cx,
            cy,
            sub_r,
            rgb_u,
            (0.26 + 0.36 * near) * alpha_mul,
            false,
            false,
            sf,
        );
        if near > 0.24 || focused {
            for k in 0..3 {
                let ang = k as f32 * (std::f32::consts::TAU / 3.0) - 0.5;
                let sx = (cx + sub_r * ang.cos()).round() as i32;
                let sy = (cy + sub_r * ang.sin()).round() as i32;
                let dot = (((195.0 * alpha_mul) as u32) << 24) | 0x00F6_F1E6;
                blend_pixel(panel, sx, sy, clip, dot);
            }
        }
    }
    if has_memory && (near > 0.16 || focused) {
        let mem_r = (disc_r * (if is_subgraph { 2.45 } else { 2.05 }) + 2.0 * sf).max(5.0 * sf);
        draw_orbital_ring(
            panel,
            clip,
            cx,
            cy,
            mem_r,
            state_rgb_u,
            (0.24 + 0.42 * near) * alpha_mul,
            true,
            false,
            sf,
        );
    }
    if is_pv {
        let pv_r = (disc_r * 2.25 + 2.2 * sf).max(5.5 * sf);
        draw_orbital_ring(panel, clip, cx, cy, pv_r, pv_rgb_u, 0.72, false, false, sf);
    }
    if focused {
        let ring_r = (disc_r * (2.35 + 0.20 * near) + 2.6 * sf).max(6.0 * sf);
        draw_orbital_ring(panel, clip, cx, cy, ring_r, rgb_u, 0.76, false, true, sf);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_radial_glow_step(
    panel: &mut hud::Panel,
    clip: ClipRect,
    cx: f32,
    cy: f32,
    radius: f32,
    rgb: (u8, u8, u8),
    intensity: f32,
    step: i32,
) {
    if radius <= 2.0 || intensity <= 0.005 || panel.width == 0 || panel.height == 0 {
        return;
    }
    let pw = panel.width as i32;
    let ph = panel.height as i32;
    let x_min = clip.x0.max(0);
    let y_min = clip.y0.max(0);
    let x_max = clip.x1.min(pw);
    let y_max = clip.y1.min(ph);
    let y0 = ((cy - radius).floor() as i32).max(y_min);
    let y1 = ((cy + radius).ceil() as i32).min(y_max);
    let x0_all = ((cx - radius).floor() as i32).max(x_min);
    let x1_all = ((cx + radius).ceil() as i32).min(x_max);
    if x0_all >= x1_all || y0 >= y1 {
        return;
    }
    let r2 = radius * radius;
    let inv_r2 = 1.0 / r2;
    let br = f32::from(rgb.0) * intensity;
    let bg = f32::from(rgb.1) * intensity;
    let bb = f32::from(rgb.2) * intensity;
    let stride = panel.width as usize;
    let step = step.max(1);
    let half_step = (step as f32) * 0.5;

    let mut y = y0;
    while y < y1 {
        let dy = y as f32 + half_step - cy;
        let dy2 = dy * dy;
        let rem = r2 - dy2;
        if rem <= 0.0 {
            y += step;
            continue;
        }
        let chord = rem.sqrt();
        let rx0 = ((cx - chord).floor() as i32).max(x0_all);
        let rx1 = ((cx + chord).ceil() as i32).min(x1_all);
        if rx0 >= rx1 {
            y += step;
            continue;
        }
        if step == 1 {
            let row = &mut panel.pixels[(y as usize) * stride..];
            for x in rx0..rx1 {
                let dx = x as f32 + 0.5 - cx;
                let t = 1.0 - (dx * dx + dy2) * inv_r2;
                if t > 0.0 {
                    let w = t * t;
                    let sr = (br * w) as u32;
                    let sg = (bg * w) as u32;
                    let sb = (bb * w) as u32;
                    if (sr | sg | sb) != 0 {
                        let ux = x as usize;
                        row[ux] = screen_add_word(row[ux], sr.min(255), sg.min(255), sb.min(255));
                    }
                }
            }
        } else {
            let y_end = (y + step).min(y1);
            let mut x = rx0;
            while x < rx1 {
                let dx = x as f32 + half_step - cx;
                let t = 1.0 - (dx * dx + dy2) * inv_r2;
                if t > 0.0 {
                    let w = t * t;
                    let sr = (br * w) as u32;
                    let sg = (bg * w) as u32;
                    let sb = (bb * w) as u32;
                    if (sr | sg | sb) != 0 {
                        let sr = sr.min(255);
                        let sg = sg.min(255);
                        let sb = sb.min(255);
                        let x_end = (x + step).min(rx1);
                        for by in y..y_end {
                            let row = &mut panel.pixels[(by as usize) * stride..];
                            for bx in x..x_end {
                                let ux = bx as usize;
                                row[ux] = screen_add_word(row[ux], sr, sg, sb);
                            }
                        }
                    }
                }
                x += step;
            }
        }
        y += step;
    }
}

pub(super) fn fill_clipped_rect(
    panel: &mut hud::Panel,
    clip: ClipRect,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    col: u32,
) {
    let cx0 = x0.max(clip.x0);
    let cy0 = y0.max(clip.y0);
    let cx1 = x1.min(clip.x1);
    let cy1 = y1.min(clip.y1);
    if cx0 >= cx1 || cy0 >= cy1 {
        return;
    }
    hud::fill_rect_argb(
        panel,
        cx0 as u32,
        cy0 as u32,
        (cx1 - cx0) as u32,
        (cy1 - cy0) as u32,
        col,
    );
}

/// True Porter-Duff alpha-blended clipped rectangle for frosted-glass node
/// cards, translucent marquee boxes, and floating tooltips (never punches
/// opaque holes through underlying wires or dot-grid).
pub(super) fn blend_clipped_rect(
    panel: &mut hud::Panel,
    clip: ClipRect,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    col: u32,
) {
    let sa = col >> 24;
    if sa == 0 || panel.width == 0 || panel.height == 0 {
        return;
    }
    if sa == 255 {
        fill_clipped_rect(panel, clip, x0, y0, x1, y1, col);
        return;
    }
    let cx0 = x0.max(clip.x0).max(0);
    let cy0 = y0.max(clip.y0).max(0);
    let cx1 = x1.min(clip.x1).min(panel.width as i32);
    let cy1 = y1.min(clip.y1).min(panel.height as i32);
    if cx0 >= cx1 || cy0 >= cy1 {
        return;
    }
    let inv = 255 - sa;
    let sr_a = ((col >> 16) & 0xFF) * sa;
    let sg_a = ((col >> 8) & 0xFF) * sa;
    let sb_a = (col & 0xFF) * sa;
    let stride = panel.width as usize;
    let x0u = cx0 as usize;
    let x1u = cx1 as usize;
    for y in cy0..cy1 {
        let base = (y as usize) * stride;
        let row = &mut panel.pixels[base + x0u..base + x1u];
        for px in row {
            let dst = *px;
            let da = dst >> 24;
            if da == 255 {
                let r = div255(sr_a + ((dst >> 16) & 0xFF) * inv);
                let g = div255(sg_a + ((dst >> 8) & 0xFF) * inv);
                let b = div255(sb_a + (dst & 0xFF) * inv);
                *px = 0xFF00_0000 | (r << 16) | (g << 8) | b;
            } else if da == 0 {
                *px = col;
            } else {
                let w_dst = div255(da * inv);
                let oa = sa + w_dst;
                let oa_c = if oa > 255 { 255 } else { oa };
                let recip = RECIP_U16[oa_c as usize];
                let r = ((sr_a + ((dst >> 16) & 0xFF) * w_dst) * recip + 32768) >> 16;
                let g = ((sg_a + ((dst >> 8) & 0xFF) * w_dst) * recip + 32768) >> 16;
                let b = ((sb_a + (dst & 0xFF) * w_dst) * recip + 32768) >> 16;
                *px = (oa_c << 24)
                    | ((if r > 255 { 255 } else { r }) << 16)
                    | ((if g > 255 { 255 } else { g }) << 8)
                    | (if b > 255 { 255 } else { b });
            }
        }
    }
}

/// Draws a horizontally tapered luminous hairline clipped cleanly to `clip`
/// (fading smoothly to zero alpha at both endpoints, matching Studio's flat-chrome grammar).
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_tapered_h_clipped(
    panel: &mut hud::Panel,
    clip: ClipRect,
    x0: i32,
    y0: i32,
    x1: i32,
    h: i32,
    col: u32,
) {
    let base_a = col >> 24;
    let w = x1 - x0;
    if base_a < 4 || w <= 0 || h <= 0 || panel.width == 0 || panel.height == 0 {
        return;
    }
    let cy0 = y0.max(clip.y0).max(0);
    let cy1 = (y0 + h).min(clip.y1).min(panel.height as i32);
    let cx0 = x0.max(clip.x0).max(0);
    let cx1 = x1.min(clip.x1).min(panel.width as i32);
    if cx0 >= cx1 || cy0 >= cy1 {
        return;
    }
    let rgb = col & 0x00FF_FFFF;
    let fade = (w / 4).clamp(4, 26);
    let stride = panel.width as usize;
    for x in cx0..cx1 {
        let edge_d = (x - x0).min(x1 - 1 - x);
        let a = if edge_d < fade {
            (base_a * (edge_d as u32 + 1)) / (fade as u32 + 1)
        } else {
            base_a
        };
        if a < 4 {
            continue;
        }
        let src = (a << 24) | rgb;
        let ux = x as usize;
        for y in cy0..cy1 {
            let idx = (y as usize) * stride + ux;
            panel.pixels[idx] = blend_word(panel.pixels[idx], src);
        }
    }
}

/// Draws a vertically tapered luminous energy bar clipped cleanly to `clip`.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_tapered_v_clipped(
    panel: &mut hud::Panel,
    clip: ClipRect,
    x0: i32,
    y0: i32,
    w: i32,
    y1: i32,
    col: u32,
) {
    let base_a = col >> 24;
    let h = y1 - y0;
    if base_a < 4 || w <= 0 || h <= 0 || panel.width == 0 || panel.height == 0 {
        return;
    }
    let cx0 = x0.max(clip.x0).max(0);
    let cx1 = (x0 + w).min(clip.x1).min(panel.width as i32);
    let cy0 = y0.max(clip.y0).max(0);
    let cy1 = y1.min(clip.y1).min(panel.height as i32);
    if cx0 >= cx1 || cy0 >= cy1 {
        return;
    }
    let rgb = col & 0x00FF_FFFF;
    let fade = (h / 4).clamp(3, 18);
    let stride = panel.width as usize;
    for y in cy0..cy1 {
        let edge_d = (y - y0).min(y1 - 1 - y);
        let a = if edge_d < fade {
            (base_a * (edge_d as u32 + 1)) / (fade as u32 + 1)
        } else {
            base_a
        };
        if a < 4 {
            continue;
        }
        let src = (a << 24) | rgb;
        let base = (y as usize) * stride;
        for x in cx0..cx1 {
            let idx = base + x as usize;
            panel.pixels[idx] = blend_word(panel.pixels[idx], src);
        }
    }
}

/// Draws a crisp anti-aliased jewel status indicator dot (`pv` / `<~` / `img`)
/// with a subtle specular highlight center.
pub(super) fn draw_glow_dot(
    panel: &mut hud::Panel,
    clip: ClipRect,
    cx: f32,
    cy: f32,
    radius: f32,
    col: u32,
) {
    let base_a = ((col >> 24) & 0xFF) as f32;
    if base_a < 6.0 || radius < 0.8 || panel.width == 0 || panel.height == 0 {
        return;
    }
    let rgb = col & 0x00FF_FFFF;
    let outer = radius + 0.7;
    let outer2 = outer * outer;
    let core2 = (radius * 0.45) * (radius * 0.45);
    let x0 = (cx - outer).floor() as i32;
    let x1 = (cx + outer).ceil() as i32;
    let y0 = (cy - outer).floor() as i32;
    let y1 = (cy + outer).ceil() as i32;
    let x_min = clip.x0.max(0);
    let y_min = clip.y0.max(0);
    let x_max = clip.x1.min(panel.width as i32) - 1;
    let y_max = clip.y1.min(panel.height as i32) - 1;
    let stride = panel.width as usize;
    for y in y0.max(y_min)..=y1.min(y_max) {
        let dy = y as f32 + 0.5 - cy;
        let dy2 = dy * dy;
        let row = (y as usize) * stride;
        for x in x0.max(x_min)..=x1.min(x_max) {
            let dx = x as f32 + 0.5 - cx;
            let d2 = dx * dx + dy2;
            if d2 >= outer2 {
                continue;
            }
            let cov = if d2 <= core2 {
                1.0
            } else {
                ((outer - d2.sqrt()) / 0.85).clamp(0.0, 1.0)
            };
            let a = (cov * base_a) as u32;
            if a >= 6 {
                let src = if d2 <= core2 {
                    let hi = ((a * 35 / 100) << 24) | 0x00FF_FBF0;
                    blend_word((a << 24) | rgb, hi)
                } else {
                    (a << 24) | rgb
                };
                let idx = row + x as usize;
                panel.pixels[idx] = blend_word(panel.pixels[idx], src);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stroke_clipped_rect(
    panel: &mut hud::Panel,
    clip: ClipRect,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    t: i32,
    col: u32,
) {
    let t = t.max(1);
    fill_clipped_rect(panel, clip, x0, y0, x1, y0 + t, col);
    fill_clipped_rect(panel, clip, x0, y1 - t, x1, y1, col);
    fill_clipped_rect(panel, clip, x0, y0, x0 + t, y1, col);
    fill_clipped_rect(panel, clip, x1 - t, y0, x1, y1, col);
}

/// Fast zero-`sqrt` Xiaolin-Wu anti-aliased line segment used for dense
/// background wires on 60–200+ node games (`~5x` faster than full capsule scan).
fn draw_fast_line(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    col: u32,
    wide_px: bool,
) {
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let base_a_u = col >> 24;
    if base_a_u < 6 || (dx.abs() < 0.25 && dy.abs() < 0.25) || panel.width == 0 || panel.height == 0
    {
        return;
    }
    let x_min = clip.x0.max(0);
    let y_min = clip.y0.max(0);
    let x_max = clip.x1.min(panel.width as i32);
    let y_max = clip.y1.min(panel.height as i32);
    if p0.0.max(p1.0) < x_min as f32 - 2.0
        || p0.0.min(p1.0) > x_max as f32 + 2.0
        || p0.1.max(p1.1) < y_min as f32 - 2.0
        || p0.1.min(p1.1) > y_max as f32 + 2.0
    {
        return;
    }

    let base_a = base_a_u as f32;
    let rgb = col & 0x00FF_FFFF;
    let stride = panel.width as usize;

    if dx.abs() >= dy.abs() {
        let (ax, ay, bx, by) = if p0.0 <= p1.0 {
            (p0.0, p0.1, p1.0, p1.1)
        } else {
            (p1.0, p1.1, p0.0, p0.1)
        };
        let sdx = (bx - ax).max(1e-4);
        let slope = (by - ay) / sdx;
        let ix0 = (ax.floor() as i32).max(x_min);
        let ix1 = (bx.ceil() as i32).min(x_max - 1);
        if ix0 > ix1 {
            return;
        }
        let mut yf = ay + (ix0 as f32 - ax) * slope;
        for ix in ix0..=ix1 {
            let iy = yf.floor() as i32;
            let frac = yf - iy as f32;
            let a0 = (base_a * (1.0 - frac)) as u32;
            let a1 = (base_a * frac) as u32;
            if iy >= y_min && iy < y_max && a0 >= 6 {
                let idx = (iy as usize) * stride + (ix as usize);
                panel.pixels[idx] = blend_word(panel.pixels[idx], (a0 << 24) | rgb);
            }
            if iy + 1 >= y_min && iy + 1 < y_max {
                let a_mid = if wide_px { base_a_u } else { a1 };
                if a_mid >= 6 {
                    let idx = ((iy + 1) as usize) * stride + (ix as usize);
                    panel.pixels[idx] = blend_word(panel.pixels[idx], (a_mid << 24) | rgb);
                }
            }
            if wide_px && iy + 2 >= y_min && iy + 2 < y_max && a1 >= 6 {
                let idx = ((iy + 2) as usize) * stride + (ix as usize);
                panel.pixels[idx] = blend_word(panel.pixels[idx], (a1 << 24) | rgb);
            }
            yf += slope;
        }
    } else {
        let (ax, ay, bx, by) = if p0.1 <= p1.1 {
            (p0.0, p0.1, p1.0, p1.1)
        } else {
            (p1.0, p1.1, p0.0, p0.1)
        };
        let sdy = (by - ay).max(1e-4);
        let inv_slope = (bx - ax) / sdy;
        let iy0 = (ay.floor() as i32).max(y_min);
        let iy1 = (by.ceil() as i32).min(y_max - 1);
        if iy0 > iy1 {
            return;
        }
        let mut xf = ax + (iy0 as f32 - ay) * inv_slope;
        for iy in iy0..=iy1 {
            let ix = xf.floor() as i32;
            let frac = xf - ix as f32;
            let a0 = (base_a * (1.0 - frac)) as u32;
            let a1 = (base_a * frac) as u32;
            let row_base = (iy as usize) * stride;
            if ix >= x_min && ix < x_max && a0 >= 6 {
                let idx = row_base + (ix as usize);
                panel.pixels[idx] = blend_word(panel.pixels[idx], (a0 << 24) | rgb);
            }
            if ix + 1 >= x_min && ix + 1 < x_max {
                let a_mid = if wide_px { base_a_u } else { a1 };
                if a_mid >= 6 {
                    let idx = row_base + ((ix + 1) as usize);
                    panel.pixels[idx] = blend_word(panel.pixels[idx], (a_mid << 24) | rgb);
                }
            }
            if wide_px && ix + 2 >= x_min && ix + 2 < x_max && a1 >= 6 {
                let idx = row_base + ((ix + 2) as usize);
                panel.pixels[idx] = blend_word(panel.pixels[idx], (a1 << 24) | rgb);
            }
            xf += inv_slope;
        }
    }
}

pub(super) fn draw_aa_segment(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    col: u32,
    thickness: f32,
) {
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let len2 = dx * dx + dy * dy;
    if len2 < 0.0625 || panel.width == 0 || panel.height == 0 {
        return;
    }
    let half = (thickness * 0.5).max(0.5);
    let outer = half + 0.65;
    let x_min = clip.x0.max(0);
    let y_min = clip.y0.max(0);
    let x_max = clip.x1.min(panel.width as i32);
    let y_max = clip.y1.min(panel.height as i32);
    let bx0 = ((p0.0.min(p1.0) - outer).floor() as i32).max(x_min);
    let bx1 = ((p0.0.max(p1.0) + outer).ceil() as i32).min(x_max - 1);
    let by0 = ((p0.1.min(p1.1) - outer).floor() as i32).max(y_min);
    let by1 = ((p0.1.max(p1.1) + outer).ceil() as i32).min(y_max - 1);
    if bx0 > bx1 || by0 > by1 {
        return;
    }

    let base_a_u = col >> 24;
    if base_a_u < 6 {
        return;
    }
    let base_a = base_a_u as f32;
    let rgb = col & 0x00FF_FFFF;
    let inner = (half - 0.55).max(0.0);
    let outer2 = outer * outer;
    let inner2 = inner * inner;
    let inv_aa = 1.0 / (outer - inner).max(0.001);
    let inv_len2 = 1.0 / len2;
    let stride = panel.width as usize;

    // Scan once per pixel along the segment's major axis (zero overdraw, zero `hypot`).
    if dx.abs() >= dy.abs() {
        let (ax, ay, bx, by) = if p0.0 <= p1.0 {
            (p0.0, p0.1, p1.0, p1.1)
        } else {
            (p1.0, p1.1, p0.0, p0.1)
        };
        let sdx = bx - ax;
        let slope = if sdx > 1e-4 { (by - ay) / sdx } else { 0.0 };
        let span = (outer * (1.0 + slope * slope).sqrt()).ceil() as i32;
        for ix in bx0..=bx1 {
            let fxp = ix as f32 + 0.5;
            let yc = ay + (fxp - ax).clamp(0.0, sdx) * slope;
            let y_lo = (yc.floor() as i32 - span).max(by0);
            let y_hi = (yc.ceil() as i32 + span).min(by1);
            let px = fxp - p0.0;
            let px_dx = px * dx;
            for iy in y_lo..=y_hi {
                let py = iy as f32 + 0.5 - p0.1;
                let proj = ((px_dx + py * dy) * inv_len2).clamp(0.0, 1.0);
                let rx = px - dx * proj;
                let ry = py - dy * proj;
                let d2 = rx * rx + ry * ry;
                if d2 >= outer2 {
                    continue;
                }
                let a = if d2 <= inner2 {
                    base_a_u
                } else {
                    (((outer - d2.sqrt()) * inv_aa) * base_a) as u32
                };
                if a >= 6 {
                    let idx = (iy as usize) * stride + (ix as usize);
                    panel.pixels[idx] = blend_word(panel.pixels[idx], (a << 24) | rgb);
                }
            }
        }
    } else {
        let (ax, ay, bx, by) = if p0.1 <= p1.1 {
            (p0.0, p0.1, p1.0, p1.1)
        } else {
            (p1.0, p1.1, p0.0, p0.1)
        };
        let sdy = by - ay;
        let inv_slope = if sdy > 1e-4 { (bx - ax) / sdy } else { 0.0 };
        let span = (outer * (1.0 + inv_slope * inv_slope).sqrt()).ceil() as i32;
        for iy in by0..=by1 {
            let fyp = iy as f32 + 0.5;
            let xc = ax + (fyp - ay).clamp(0.0, sdy) * inv_slope;
            let x_lo = (xc.floor() as i32 - span).max(bx0);
            let x_hi = (xc.ceil() as i32 + span).min(bx1);
            let py = fyp - p0.1;
            let py_dy = py * dy;
            let row_base = (iy as usize) * stride;
            for ix in x_lo..=x_hi {
                let px = ix as f32 + 0.5 - p0.0;
                let proj = ((px * dx + py_dy) * inv_len2).clamp(0.0, 1.0);
                let rx = px - dx * proj;
                let ry = py - dy * proj;
                let d2 = rx * rx + ry * ry;
                if d2 >= outer2 {
                    continue;
                }
                let a = if d2 <= inner2 {
                    base_a_u
                } else {
                    (((outer - d2.sqrt()) * inv_aa) * base_a) as u32
                };
                if a >= 6 {
                    let idx = row_base + (ix as usize);
                    panel.pixels[idx] = blend_word(panel.pixels[idx], (a << 24) | rgb);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn accum_nebula_glow(
    acc: &mut [[u8; 3]],
    nw: usize,
    nh: usize,
    div: u32,
    cx: f32,
    cy: f32,
    radius: f32,
    rgb: (u8, u8, u8),
    intensity: f32,
) {
    if radius <= 2.0 || intensity <= 0.004 || nw == 0 || nh == 0 {
        return;
    }
    let inv_div = 1.0 / div as f32;
    let gcx = cx * inv_div;
    let gcy = cy * inv_div;
    let gr = radius * inv_div;
    let r2 = gr * gr;
    let inv_r2 = 1.0 / r2.max(1e-4);
    let y0 = ((gcy - gr).floor() as i32).max(0) as usize;
    let y1 = ((gcy + gr).ceil() as i32 + 1).min(nh as i32).max(0) as usize;
    let x0_all = ((gcx - gr).floor() as i32).max(0) as usize;
    let x1_all = ((gcx + gr).ceil() as i32 + 1).min(nw as i32).max(0) as usize;
    if x0_all >= x1_all || y0 >= y1 {
        return;
    }
    let br = f32::from(rgb.0) * intensity;
    let bg = f32::from(rgb.1) * intensity;
    let bb = f32::from(rgb.2) * intensity;
    for gy in y0..y1 {
        let dy = gy as f32 - gcy;
        let dy2 = dy * dy;
        let rem = r2 - dy2;
        if rem <= 0.0 {
            continue;
        }
        let chord = rem.sqrt();
        let rx0 = ((gcx - chord).floor() as i32).max(x0_all as i32) as usize;
        let rx1 = ((gcx + chord).ceil() as i32 + 1).min(x1_all as i32) as usize;
        let row = &mut acc[gy * nw..gy * nw + nw];
        for (gx, slot) in row.iter_mut().enumerate().take(rx1).skip(rx0) {
            let dx = gx as f32 - gcx;
            let t = 1.0 - (dx * dx + dy2) * inv_r2;
            if t > 0.0 {
                let w = t * t;
                let sr = (br * w) as u32;
                let sg = (bg * w) as u32;
                let sb = (bb * w) as u32;
                if (sr | sg | sb) != 0 {
                    let dr = u32::from(slot[0]);
                    let dg = u32::from(slot[1]);
                    let db = u32::from(slot[2]);
                    slot[0] = (dr + div255(sr.min(255) * (255 - dr))).min(255) as u8;
                    slot[1] = (dg + div255(sg.min(255) * (255 - dg))).min(255) as u8;
                    slot[2] = (db + div255(sb.min(255) * (255 - db))).min(255) as u8;
                }
            }
        }
    }
}

pub(super) fn composite_nebula_backdrop(
    panel: &mut hud::Panel,
    vw: u32,
    vh: u32,
    bg: u32,
    acc: &[[u8; 3]],
    nw: usize,
    div: u32,
) {
    let len = (vw as usize).saturating_mul(vh as usize);
    panel.width = vw;
    panel.height = vh;
    panel.centered = false;
    panel.origin = None;
    panel.pixels.resize(len, bg);

    let bg_a = bg & 0xFF00_0000;
    let bg_r = (bg >> 16) & 0xFF;
    let bg_g = (bg >> 8) & 0xFF;
    let bg_b = bg & 0xFF;
    let inv_bg_r = 255 - bg_r;
    let inv_bg_g = 255 - bg_g;
    let inv_bg_b = 255 - bg_b;

    let stride = vw as usize;
    let div_us = div as usize;
    let shift = if div == 4 { 4u32 } else { 2u32 };
    let cells_x = (vw as usize).div_ceil(div_us);
    let cells_y = (vh as usize).div_ceil(div_us);

    for gy in 0..cells_y {
        let y0 = gy * div_us;
        let y1 = (y0 + div_us).min(vh as usize);
        let row0 = gy * nw;
        let row1 = (gy + 1) * nw;
        for gx in 0..cells_x {
            let x0 = gx * div_us;
            let x1 = (x0 + div_us).min(vw as usize);
            let c00 = acc[row0 + gx];
            let c10 = acc[row0 + gx + 1];
            let c01 = acc[row1 + gx];
            let c11 = acc[row1 + gx + 1];

            // Fast-path pure deep-space tiles with zero glow.
            if (c00[0]
                | c00[1]
                | c00[2]
                | c10[0]
                | c10[1]
                | c10[2]
                | c01[0]
                | c01[1]
                | c01[2]
                | c11[0]
                | c11[1]
                | c11[2])
                == 0
            {
                for py in y0..y1 {
                    let base = py * stride;
                    panel.pixels[base + x0..base + x1].fill(bg);
                }
                continue;
            }

            for (ly, py) in (y0..y1).enumerate() {
                let wy1 = ly as u32;
                let wy0 = div - wy1;
                let base = py * stride;
                let dst_row = &mut panel.pixels[base + x0..base + x1];
                for (lx, dst_px) in dst_row.iter_mut().enumerate() {
                    let wx1 = lx as u32;
                    let wx0 = div - wx1;
                    let w00 = wx0 * wy0;
                    let w10 = wx1 * wy0;
                    let w01 = wx0 * wy1;
                    let w11 = wx1 * wy1;
                    let sr = (u32::from(c00[0]) * w00
                        + u32::from(c10[0]) * w10
                        + u32::from(c01[0]) * w01
                        + u32::from(c11[0]) * w11)
                        >> shift;
                    let sg = (u32::from(c00[1]) * w00
                        + u32::from(c10[1]) * w10
                        + u32::from(c01[1]) * w01
                        + u32::from(c11[1]) * w11)
                        >> shift;
                    let sb = (u32::from(c00[2]) * w00
                        + u32::from(c10[2]) * w10
                        + u32::from(c01[2]) * w01
                        + u32::from(c11[2]) * w11)
                        >> shift;
                    let r = bg_r + div255(sr * inv_bg_r);
                    let g = bg_g + div255(sg * inv_bg_g);
                    let b = bg_b + div255(sb * inv_bg_b);
                    *dst_px = bg_a | (r << 16) | (g << 8) | b;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_comet_bead(
    panel: &mut hud::Panel,
    clip: ClipRect,
    x: f32,
    y: f32,
    rgb: (u8, u8, u8),
    intensity: f32,
    head: bool,
    sf: f32,
) {
    let ix = x.round() as i32;
    let iy = y.round() as i32;
    if ix < clip.x0 - 8 || ix > clip.x1 + 8 || iy < clip.y0 - 8 || iy > clip.y1 + 8 {
        return;
    }
    if head {
        draw_radial_glow_step(
            panel,
            clip,
            x,
            y,
            (4.8 * sf).max(3.5),
            rgb,
            (0.62 * intensity).min(0.85),
            1,
        );
        let core_a = (intensity.clamp(0.0, 1.0) * 255.0) as u32;
        let core = (core_a << 24) | 0x00FF_FAEC;
        blend_pixel(panel, ix, iy, clip, core);
        if sf >= 1.5 {
            blend_pixel(panel, ix + 1, iy, clip, core);
            blend_pixel(panel, ix, iy + 1, clip, core);
            blend_pixel(panel, ix + 1, iy + 1, clip, core);
        }
    } else {
        let a = (intensity.clamp(0.0, 1.0) * 210.0) as u32;
        if a < 8 {
            return;
        }
        let col = (a << 24) | (u32::from(rgb.0) << 16) | (u32::from(rgb.1) << 8) | u32::from(rgb.2);
        blend_pixel(panel, ix, iy, clip, col);
        if sf >= 1.5 {
            let soft = ((a / 2) << 24) | (col & 0x00FF_FFFF);
            blend_pixel(panel, ix + 1, iy, clip, soft);
            blend_pixel(panel, ix, iy + 1, clip, soft);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_quad_pulse(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    head_t: f32,
    rgb: (u8, u8, u8),
    bright: f32,
    sf: f32,
) {
    let trail_len = 0.16f32;
    let samples = 7usize;
    for k in 0..samples {
        let frac = k as f32 / (samples - 1) as f32;
        let t = head_t - (1.0 - frac) * trail_len;
        if !(0.0..=1.0).contains(&t) {
            continue;
        }
        let u = 1.0 - t;
        let x = u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0;
        let y = u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1;
        let edge_fade = (t * 8.0).min(1.0) * ((1.0 - t) * 8.0).min(1.0);
        let intensity = bright * frac * frac * edge_fade;
        draw_comet_bead(panel, clip, x, y, rgb, intensity, k + 1 == samples, sf);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_cubic_pulse(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    head_t: f32,
    rgb: (u8, u8, u8),
    bright: f32,
    sf: f32,
) {
    let trail_len = 0.16f32;
    let samples = 7usize;
    for k in 0..samples {
        let frac = k as f32 / (samples - 1) as f32;
        let t = head_t - (1.0 - frac) * trail_len;
        if !(0.0..=1.0).contains(&t) {
            continue;
        }
        let u = 1.0 - t;
        let u2 = u * u;
        let t2 = t * t;
        let x = u2 * u * p0.0 + 3.0 * u2 * t * p1.0 + 3.0 * u * t2 * p2.0 + t2 * t * p3.0;
        let y = u2 * u * p0.1 + 3.0 * u2 * t * p1.1 + 3.0 * u * t2 * p2.1 + t2 * t * p3.1;
        let edge_fade = (t * 8.0).min(1.0) * ((1.0 - t) * 8.0).min(1.0);
        let intensity = bright * frac * frac * edge_fade;
        draw_comet_bead(panel, clip, x, y, rgb, intensity, k + 1 == samples, sf);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_quad_bezier(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    col: u32,
    thickness: f32,
    dashed: bool,
    fast_wire: bool,
) {
    if !quad_intersects_clip(p0, p1, p2, clip, thickness + 2.0) {
        return;
    }
    let approx =
        ((p1.0 - p0.0).abs() + (p1.1 - p0.1).abs()) + ((p2.0 - p1.0).abs() + (p2.1 - p1.1).abs());
    let segs = if fast_wire {
        ((approx / 30.0).ceil() as usize).clamp(5, 14)
    } else {
        ((approx / 22.0).ceil() as usize).clamp(6, 20)
    };
    let inv = 1.0 / segs as f32;
    let wide_px = thickness >= 1.6;
    let mut prev = p0;
    for i in 1..=segs {
        let t = i as f32 * inv;
        let u = 1.0 - t;
        let x = u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0;
        let y = u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1;
        if !dashed || (i % 3 != 0) {
            if fast_wire {
                draw_fast_line(panel, clip, prev, (x, y), col, wide_px);
            } else {
                draw_aa_segment(panel, clip, prev, (x, y), col, thickness);
            }
        }
        prev = (x, y);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_cubic_bezier(
    panel: &mut hud::Panel,
    clip: ClipRect,
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    col: u32,
    thickness: f32,
    dashed: bool,
    fast_wire: bool,
) {
    if !cubic_intersects_clip(p0, p1, p2, p3, clip, thickness + 2.0) {
        return;
    }
    let approx = ((p1.0 - p0.0).abs() + (p1.1 - p0.1).abs())
        + ((p2.0 - p1.0).abs() + (p2.1 - p1.1).abs())
        + ((p3.0 - p2.0).abs() + (p3.1 - p2.1).abs());
    let segs = if fast_wire {
        ((approx / 30.0).ceil() as usize).clamp(6, 15)
    } else {
        ((approx / 22.0).ceil() as usize).clamp(8, 22)
    };
    let inv = 1.0 / segs as f32;
    let wide_px = thickness >= 1.6;
    let mut prev = p0;
    for i in 1..=segs {
        let t = i as f32 * inv;
        let u = 1.0 - t;
        let u2 = u * u;
        let t2 = t * t;
        let x = u2 * u * p0.0 + 3.0 * u2 * t * p1.0 + 3.0 * u * t2 * p2.0 + t2 * t * p3.0;
        let y = u2 * u * p0.1 + 3.0 * u2 * t * p1.1 + 3.0 * u * t2 * p2.1 + t2 * t * p3.1;
        if !dashed || (i % 3 != 0) {
            if fast_wire {
                draw_fast_line(panel, clip, prev, (x, y), col, wide_px);
            } else {
                draw_aa_segment(panel, clip, prev, (x, y), col, thickness);
            }
        }
        prev = (x, y);
    }
}
