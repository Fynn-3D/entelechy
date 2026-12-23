//! Atom Pen (`F4`) anti-aliased stroke rendering, status pill, and mark badges.

use super::{CELL, Panel, draw_at, fill_rect, truncate_chars};

/// Renders a compact top-right Obsidian indicator pill while the native Atom
/// Pen (`F4`) is armed, framed in the active ink color.
pub fn pen_status_pill(
    color_name: &str,
    color_rgb: u32,
    stroke_count: usize,
    win_w: u32,
    win_h: u32,
    scale: u32,
) -> Panel {
    if win_w == 0 || win_h == 0 {
        return Panel::default();
    }
    let s = scale.max(1);
    let label = if stroke_count > 0 {
        format!("pen · {color_name} · {stroke_count} · c color · z undo · x clear · f4 off")
    } else {
        format!("pen · {color_name} · drag circle · c color · z undo · x clear · f4 off")
    };
    let max_cols = ((win_w.saturating_sub(24 * s)) / (CELL.0 * s).max(1)).clamp(10, 76) as usize;
    let chars = truncate_chars(&label, max_cols);
    if chars.is_empty() {
        return Panel::default();
    }
    let pad_x = 6 * s;
    let pad_y = 3 * s;
    let text_w = (chars.len() as u32 * CELL.0 - 1) * s;
    let width = (text_w + pad_x * 2).min(win_w);
    let height = (7 * s + pad_y * 2).min(win_h);
    let bg = 0x000D_0E12;
    let border = color_rgb & 0x00FF_FFFF;
    let ink = 0x00FF_F4D6;
    let mut pixels = vec![bg; (width as usize).saturating_mul(height as usize)];
    fill_rect(&mut pixels, width, 0, 0, width, s, border);
    fill_rect(
        &mut pixels,
        width,
        0,
        height.saturating_sub(s),
        width,
        s,
        border,
    );
    fill_rect(&mut pixels, width, 0, 0, s, height, border);
    fill_rect(
        &mut pixels,
        width,
        width.saturating_sub(s),
        0,
        s,
        height,
        border,
    );
    draw_at(&chars, &mut pixels, width, pad_x, pad_y, s, ink);
    let ox = win_w.saturating_sub(width + 10 * s);
    let oy = (10 * s).min(win_h.saturating_sub(height));
    Panel {
        width,
        height,
        pixels,
        centered: false,
        origin: Some((ox, oy)),
    }
}

/// Renders an Obsidian + Solar-Gold text label pill beside a live AI attention
/// reticle directly into a fullscreen alpha-keyed `Panel` (`0xAARRGGBB`),
/// modulated by the reticle's fade `alpha` and clipped to `clip`.
#[allow(clippy::too_many_arguments)]
pub fn draw_mark_label_keyed(
    dst: &mut Panel,
    rx: f32,
    ry: f32,
    radius: f32,
    alpha: f32,
    label: &str,
    scale: u32,
    clip: Option<crate::play::Placement>,
) {
    if dst.width == 0 || dst.height == 0 || alpha <= 0.02 {
        return;
    }
    let chars = truncate_chars(label.trim(), 40);
    if chars.is_empty() {
        return;
    }
    let su = scale.max(1);
    let (cx0, cy0, cx1, cy1) = match clip {
        Some(c) => (
            c.x.min(dst.width),
            c.y.min(dst.height),
            c.x.saturating_add(c.width).min(dst.width),
            c.y.saturating_add(c.height).min(dst.height),
        ),
        None => (0, 0, dst.width, dst.height),
    };
    let pad_x = 5 * su;
    let pad_y = 3 * su;
    let text_w = (chars.len() as u32 * CELL.0 - 1) * su;
    let bw = text_w + pad_x * 2;
    let bh = 7 * su + pad_y * 2;
    if bw + 4 * su > cx1.saturating_sub(cx0) || bh + 4 * su > cy1.saturating_sub(cy0) {
        return;
    }
    let gap = (radius + 8.0 * su as f32).round() as i32;
    let right_x = rx.round() as i32 + gap;
    let left_x = rx.round() as i32 - gap - bw as i32;
    let bx = if right_x + bw as i32 + 2 * su as i32 <= cx1 as i32 {
        right_x
    } else if left_x >= cx0 as i32 + 2 * su as i32 {
        left_x
    } else {
        right_x
    }
    .clamp(cx0 as i32 + 2 * su as i32, (cx1 - bw - 2 * su) as i32) as u32;
    let by = (ry.round() as i32 - bh as i32 / 2)
        .clamp(cy0 as i32 + 2 * su as i32, (cy1 - bh - 2 * su) as i32) as u32;

    let bg_a = (alpha.clamp(0.0, 1.0) * 228.0).round() as u8;
    let fg_a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    const BG_RGB: u32 = 0x000D_0E12;
    const BORDER_RGB: u32 = 0x00FF_B000;
    const INK_RGB: u32 = 0x00FF_F4D6;

    // Render glyphs into a tiny scratch panel so alpha-blending preserves
    // anything underneath cleanly while fading smoothly with the reticle.
    let mut tmp = vec![0u32; (bw as usize).saturating_mul(bh as usize)];
    draw_at(&chars, &mut tmp, bw, pad_x, pad_y, su, 1);

    let width = dst.width;
    for y in 0..bh {
        let dst_row = ((by + y) * width + bx) as usize;
        let tmp_row = (y * bw) as usize;
        for x in 0..bw {
            let on_edge = x < su || x + su >= bw || y < su || y + su >= bh;
            let (col, a) = if on_edge {
                (BORDER_RGB, fg_a)
            } else if tmp[tmp_row + x as usize] != 0 {
                (INK_RGB, fg_a)
            } else {
                (BG_RGB, bg_a)
            };
            dst.pixels[dst_row + x as usize] =
                blend_argb_over(dst.pixels[dst_row + x as usize], col, a);
        }
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let len2 = abx * abx + aby * aby;
    let t = if len2 > 1e-6 {
        ((px - ax) * abx + (py - ay) * aby) / len2
    } else {
        0.0
    }
    .clamp(0.0, 1.0);
    (px - (ax + abx * t)).hypot(py - (ay + aby * t))
}

fn blend_argb_over(dst: u32, src_rgb: u32, src_a: u8) -> u32 {
    if src_a == 0 {
        return dst;
    }
    if src_a == 255 {
        return 0xFF00_0000 | (src_rgb & 0x00FF_FFFF);
    }
    let dst_a = ((dst >> 24) & 0xFF) as u8;
    if dst_a == 0 {
        return (u32::from(src_a) << 24) | (src_rgb & 0x00FF_FFFF);
    }
    let sa = f32::from(src_a) / 255.0;
    let da = f32::from(dst_a) / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return 0;
    }
    let sr = f32::from(((src_rgb >> 16) & 0xFF) as u8);
    let sg = f32::from(((src_rgb >> 8) & 0xFF) as u8);
    let sb = f32::from((src_rgb & 0xFF) as u8);
    let dr = f32::from(((dst >> 16) & 0xFF) as u8);
    let dg = f32::from(((dst >> 8) & 0xFF) as u8);
    let db = f32::from((dst & 0xFF) as u8);
    let inv = 1.0 - sa;
    let or = ((sr * sa + dr * da * inv) / out_a)
        .clamp(0.0, 255.0)
        .round() as u32;
    let og = ((sg * sa + dg * da * inv) / out_a)
        .clamp(0.0, 255.0)
        .round() as u32;
    let ob = ((sb * sa + db * da * inv) / out_a)
        .clamp(0.0, 255.0)
        .round() as u32;
    let oa = (out_a * 255.0).clamp(0.0, 255.0).round() as u32;
    (oa << 24) | (or << 16) | (og << 8) | ob
}

/// Draws an anti-aliased Atom Pen stroke with a soft Obsidian contrast halo and
/// optional numbered `#id` badge into a fullscreen alpha-keyed `Panel`
/// (`0xAARRGGBB` straight alpha, `0` transparent).
pub fn draw_stroke_keyed(
    dst: &mut Panel,
    points: &[(f32, f32)],
    closed: bool,
    rgb: u32,
    scale: u32,
    badge_id: Option<u64>,
    clip: Option<crate::play::Placement>,
) {
    if dst.width == 0 || dst.height == 0 || points.is_empty() {
        return;
    }
    const HALO_RGB: u32 = 0x000A_0B0F;
    let rgb = rgb & 0x00FF_FFFF;
    let s = scale.max(1) as f32;
    let (cx0, cy0, cx1, cy1) = match clip {
        Some(c) => (
            c.x.min(dst.width),
            c.y.min(dst.height),
            c.x.saturating_add(c.width).min(dst.width),
            c.y.saturating_add(c.height).min(dst.height),
        ),
        None => (0, 0, dst.width, dst.height),
    };
    if cx0 >= cx1 || cy0 >= cy1 {
        return;
    }
    let width = dst.width;

    if points.len() == 1 {
        // Single-tap pinpoint marker: crisp filled center dot + outer ring.
        let (px, py) = points[0];
        let dot_r = 2.8 * s;
        let ring_r = 9.0 * s;
        let ring_w = 1.6 * s;
        let halo_pad = 1.8 * s;
        let aa = 0.85 * s;
        let reach = (ring_r + ring_w + halo_pad + aa).ceil() as i32;
        let x0 = ((px.floor() as i32) - reach).max(cx0 as i32) as u32;
        let y0 = ((py.floor() as i32) - reach).max(cy0 as i32) as u32;
        let x1 = ((px.ceil() as i32) + reach).min(cx1 as i32 - 1).max(0) as u32;
        let y1 = ((py.ceil() as i32) + reach).min(cy1 as i32 - 1).max(0) as u32;
        for y in y0..=y1 {
            let row = (y * width) as usize;
            let fy = y as f32 + 0.5;
            for x in x0..=x1 {
                let d = (x as f32 + 0.5 - px).hypot(fy - py);
                let d_shape = (d - dot_r)
                    .max(0.0)
                    .min(((d - ring_r).abs() - ring_w).max(0.0));
                let halo = (1.0 - smoothstep(halo_pad - aa, halo_pad + aa, d_shape)) * 0.72;
                let ink = 1.0 - smoothstep(0.0, aa * 1.4, d_shape);
                let idx = row + x as usize;
                let ha = (halo * 255.0).round() as u8;
                if ha > 0 {
                    dst.pixels[idx] = blend_argb_over(dst.pixels[idx], HALO_RGB, ha);
                }
                let ia = (ink * 255.0).round() as u8;
                if ia > 0 {
                    dst.pixels[idx] = blend_argb_over(dst.pixels[idx], rgb, ia);
                }
            }
        }
    } else {
        let core_r = 1.85 * s;
        let halo_r = 3.45 * s;
        let aa = 0.85 * s;
        let pad = (halo_r + aa + 1.0).ceil() as i32;
        let seg_count = if closed && points.len() >= 3 {
            points.len()
        } else {
            points.len() - 1
        };

        // Pass 1: Obsidian drop-halo with max-alpha merging at segment joints
        // (zero double-darkening seams, zero extra heap allocation).
        for seg in 0..seg_count {
            let (ax, ay) = points[seg];
            let (bx, by) = points[(seg + 1) % points.len()];
            let x0 = (ax.min(bx).floor() as i32 - pad).max(cx0 as i32) as u32;
            let y0 = (ay.min(by).floor() as i32 - pad).max(cy0 as i32) as u32;
            let x1 = (ax.max(bx).ceil() as i32 + pad).min(cx1 as i32 - 1);
            let y1 = (ay.max(by).ceil() as i32 + pad).min(cy1 as i32 - 1);
            if x1 < x0 as i32 || y1 < y0 as i32 {
                continue;
            }
            for y in y0..=(y1 as u32) {
                let row = (y * width) as usize;
                let fy = y as f32 + 0.5;
                for x in x0..=(x1 as u32) {
                    let d = dist_to_segment(x as f32 + 0.5, fy, ax, ay, bx, by);
                    if d > halo_r + aa {
                        continue;
                    }
                    let halo = (1.0 - smoothstep(halo_r - aa, halo_r + aa, d)) * 0.72;
                    let ha = (halo * 255.0).round() as u8;
                    if ha == 0 {
                        continue;
                    }
                    let idx = row + x as usize;
                    let old = dst.pixels[idx];
                    let old_a = ((old >> 24) & 0xFF) as u8;
                    if old_a == 0 || (old & 0x00FF_FFFF) == HALO_RGB {
                        if ha > old_a {
                            dst.pixels[idx] = (u32::from(ha) << 24) | HALO_RGB;
                        }
                    } else if old_a < 255 {
                        dst.pixels[idx] = blend_argb_over(old, HALO_RGB, ha / 2);
                    }
                }
            }
        }

        // Pass 2: Vibrant anti-aliased ink core over the halo.
        let core_pad = (core_r + aa + 1.0).ceil() as i32;
        for seg in 0..seg_count {
            let (ax, ay) = points[seg];
            let (bx, by) = points[(seg + 1) % points.len()];
            let x0 = (ax.min(bx).floor() as i32 - core_pad).max(cx0 as i32) as u32;
            let y0 = (ay.min(by).floor() as i32 - core_pad).max(cy0 as i32) as u32;
            let x1 = (ax.max(bx).ceil() as i32 + core_pad).min(cx1 as i32 - 1);
            let y1 = (ay.max(by).ceil() as i32 + core_pad).min(cy1 as i32 - 1);
            if x1 < x0 as i32 || y1 < y0 as i32 {
                continue;
            }
            for y in y0..=(y1 as u32) {
                let row = (y * width) as usize;
                let fy = y as f32 + 0.5;
                for x in x0..=(x1 as u32) {
                    let d = dist_to_segment(x as f32 + 0.5, fy, ax, ay, bx, by);
                    if d > core_r + aa {
                        continue;
                    }
                    let ink = 1.0 - smoothstep(core_r - aa, core_r + aa, d);
                    let ia = (ink * 255.0).round() as u8;
                    if ia == 0 {
                        continue;
                    }
                    let idx = row + x as usize;
                    let old = dst.pixels[idx];
                    if (old >> 24) == 255 && (old & 0x00FF_FFFF) == rgb {
                        continue;
                    }
                    dst.pixels[idx] = blend_argb_over(old, rgb, ia);
                }
            }
        }
    }

    // Numbered `#id` obsidian badge anchored cleanly at the stroke's top edge.
    if let Some(id) = badge_id {
        let su = scale.max(1);
        let text = id.to_string();
        let chars: Vec<char> = text.chars().collect();
        let pad_x = 3 * su;
        let pad_y = 2 * su;
        let text_w = (chars.len() as u32 * CELL.0 - 1) * su;
        let bw = text_w + pad_x * 2;
        let bh = 7 * su + pad_y * 2;
        if bw + 2 * su <= cx1.saturating_sub(cx0) && bh + 2 * su <= cy1.saturating_sub(cy0) {
            let mut anchor = points[0];
            for &pt in points {
                if pt.1 < anchor.1 || (pt.1 == anchor.1 && pt.0 < anchor.0) {
                    anchor = pt;
                }
            }
            let raw_x = (anchor.0.round() as i32) - (bw as i32 / 2);
            let raw_y = (anchor.1.round() as i32) - (bh as i32) - (6 * su as i32);
            let bx = raw_x.clamp(cx0 as i32 + su as i32, (cx1 - bw - su) as i32) as u32;
            let by = if raw_y < cy0 as i32 + su as i32 {
                ((anchor.1.round() as i32) + (6 * su as i32))
                    .clamp(cy0 as i32 + su as i32, (cy1 - bh - su) as i32) as u32
            } else {
                raw_y.clamp(cy0 as i32 + su as i32, (cy1 - bh - su) as i32) as u32
            };
            let bg = 0xFF00_0000 | 0x000D_0E12;
            let border = 0xFF00_0000 | rgb;
            let ink = 0xFF00_0000 | 0x00FF_F4D6;
            for y in 0..bh {
                let py = by + y;
                let row = (py * width) as usize;
                for x in 0..bw {
                    let on_edge = x < su || x + su >= bw || y < su || y + su >= bh;
                    dst.pixels[row + (bx + x) as usize] = if on_edge { border } else { bg };
                }
            }
            draw_at(
                &chars,
                &mut dst.pixels,
                width,
                bx + pad_x,
                by + pad_y,
                su,
                ink,
            );
        }
    }
}
