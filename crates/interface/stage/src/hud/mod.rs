//! The F10 frame data, rendered on the CPU with a 5x7 font into
//! `0x00RRGGBB` pixels for a presenter to overlay: a line of the frame's
//! times, then the nodes that kept the device busiest. Times come from the
//! host's clock, and the device's own where it keeps one.

mod stage_ui;
mod stats;
#[cfg(test)]
mod tests;

pub use stage_ui::{
    MultiverseTileBadge, StageCard, attention_pill, loading_card, multiverse_overlay, stage_card,
};
pub use stats::{HELD_FOR, Stats, flow};

/// A glyph: seven rows of five bits, the high bit leftmost.
type Glyph = [u8; 7];

const GLYPHS: &[(char, Glyph)] = &[
    ('0', [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E]),
    ('1', [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E]),
    ('2', [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F]),
    ('3', [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E]),
    ('4', [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02]),
    ('5', [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E]),
    ('6', [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E]),
    ('7', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08]),
    ('8', [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E]),
    ('9', [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C]),
    ('a', [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F]),
    ('b', [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E]),
    ('c', [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E]),
    ('d', [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F]),
    ('e', [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E]),
    ('f', [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08]),
    ('g', [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E]),
    ('h', [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11]),
    ('i', [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E]),
    ('j', [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C]),
    ('k', [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12]),
    ('l', [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]),
    ('m', [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11]),
    ('n', [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11]),
    ('o', [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E]),
    ('p', [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10]),
    ('q', [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01]),
    ('r', [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10]),
    ('s', [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E]),
    ('t', [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06]),
    ('u', [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D]),
    ('v', [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04]),
    ('w', [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A]),
    ('x', [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11]),
    ('y', [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E]),
    ('z', [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F]),
    (' ', [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ('.', [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C]),
    (',', [0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08]),
    (':', [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00]),
    ('|', [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]),
    ('-', [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00]),
    ('+', [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00]),
    ('/', [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00]),
    ('%', [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03]),
    ('(', [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02]),
    (')', [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08]),
    ('~', [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00]),
    ('_', [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F]),
    ('#', [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A]),
    ('=', [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00]),
    ('<', [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02]),
    ('>', [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08]),
    ('\'', [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00]),
    ('`', [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00]),
    ('"', [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ('[', [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E]),
    (']', [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E]),
    ('{', [0x06, 0x08, 0x08, 0x10, 0x08, 0x08, 0x06]),
    ('}', [0x0C, 0x02, 0x02, 0x01, 0x02, 0x02, 0x0C]),
    ('\\', [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00]),
    ('$', [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04]),
    ('&', [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D]),
    ('^', [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00]),
    ('!', [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04]),
    ('?', [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04]),
    (';', [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08]),
    ('@', [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E]),
    ('*', [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00]),
    ('\u{00B7}', [0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00, 0x00]),
    ('\u{00B0}', [0x06, 0x09, 0x09, 0x06, 0x00, 0x00, 0x00]),
];

const MIDDLE_DOT_GLYPH: Glyph = [0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00, 0x00];
const DEGREE_GLYPH: Glyph = [0x06, 0x09, 0x09, 0x06, 0x00, 0x00, 0x00];

const fn build_ascii_glyph_lut() -> [Option<Glyph>; 128] {
    let mut lut = [None; 128];
    let mut i = 0;
    while i < GLYPHS.len() {
        let (ch, glyph) = GLYPHS[i];
        let code = ch as u32;
        if code < 128 {
            lut[code as usize] = Some(glyph);
        }
        i += 1;
    }
    lut
}

/// O(1) lookup table for ASCII bitmap glyphs (lowercase normalized).
const ASCII_GLYPHS: [Option<Glyph>; 128] = build_ascii_glyph_lut();

#[inline]
fn lookup_glyph(c: char) -> Option<Glyph> {
    let lower = c.to_ascii_lowercase();
    let code = lower as u32;
    if code < 128 {
        ASCII_GLYPHS[code as usize]
    } else if lower == '\u{00B7}' {
        Some(MIDDLE_DOT_GLYPH)
    } else if lower == '\u{00B0}' {
        Some(DEGREE_GLYPH)
    } else {
        None
    }
}

#[inline]
const fn div255_round(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

/// Bold geometric lowercase letters for the `entelechy` display wordmark
/// (13 rows tall, high bit leftmost of `width` columns).
const WORDMARK_GLYPHS: &[(char, u32, [u8; 13])] = &[
    (
        'e',
        7,
        [
            0b0000000, 0b0000000, 0b0000000, 0b0111110, 0b1100011, 0b1100011, 0b1111111, 0b1100000,
            0b1100011, 0b0111110, 0b0000000, 0b0000000, 0b0000000,
        ],
    ),
    (
        'n',
        7,
        [
            0b0000000, 0b0000000, 0b0000000, 0b1101110, 0b1110011, 0b1100011, 0b1100011, 0b1100011,
            0b1100011, 0b1100011, 0b0000000, 0b0000000, 0b0000000,
        ],
    ),
    (
        't',
        6,
        [
            0b000000, 0b011000, 0b011000, 0b111110, 0b011000, 0b011000, 0b011000, 0b011000,
            0b011000, 0b001111, 0b000000, 0b000000, 0b000000,
        ],
    ),
    (
        'l',
        4,
        [
            0b1100, 0b1100, 0b1100, 0b1100, 0b1100, 0b1100, 0b1100, 0b1100, 0b1100, 0b0111, 0b0000,
            0b0000, 0b0000,
        ],
    ),
    (
        'c',
        7,
        [
            0b0000000, 0b0000000, 0b0000000, 0b0111110, 0b1100011, 0b1100000, 0b1100000, 0b1100000,
            0b1100011, 0b0111110, 0b0000000, 0b0000000, 0b0000000,
        ],
    ),
    (
        'h',
        7,
        [
            0b1100000, 0b1100000, 0b1100000, 0b1101110, 0b1110011, 0b1100011, 0b1100011, 0b1100011,
            0b1100011, 0b1100011, 0b0000000, 0b0000000, 0b0000000,
        ],
    ),
    (
        'y',
        7,
        [
            0b0000000, 0b0000000, 0b0000000, 0b1100011, 0b1100011, 0b1100011, 0b1100011, 0b1100011,
            0b0111111, 0b0000011, 0b0000011, 0b1100011, 0b0111110,
        ],
    ),
];

/// A glyph plus one column of space; a glyph plus a row above and below.
const CELL: (u32, u32) = (6, 9);
const INK: u32 = 0x00E0_E0E0;
const PAPER: u32 = 0x0000_0000;

/// The rendered line or centered stage card: `0x00RRGGBB` pixels, `width` per row.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Panel {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The pixels, row by row.
    pub pixels: Vec<u32>,
    /// Whether the panel is centered in the window instead of placed at `(0, 0)` / `origin`.
    pub centered: bool,
    /// Optional top-left anchor `(x, y)` in physical window pixels when `centered` is false.
    pub origin: Option<(u32, u32)>,
}

/// Renders `text` at `scale` device pixels per font pixel, uppercase as
/// lowercase; a character outside the font is a gap.
pub fn panel(text: &str, scale: u32) -> Panel {
    lines(&[text.to_owned()], scale)
}

/// Renders `texts`, a line each, one under another, as [`panel`] does.
pub fn lines(texts: &[String], scale: u32) -> Panel {
    lines_at_least(texts, scale, 0)
}

/// [`lines`], the panel at least `columns` wide.
pub fn lines_at_least(texts: &[String], scale: u32, columns: usize) -> Panel {
    let scale = scale.max(1);
    let rows: Vec<Vec<char>> = texts
        .iter()
        .map(|text| text.chars().map(|c| c.to_ascii_lowercase()).collect())
        .collect();
    let longest = rows.iter().map(Vec::len).max().unwrap_or(0).max(columns) as u32;
    let width = (longest * CELL.0 + 1) * scale;
    let height = CELL.1 * scale * rows.len().max(1) as u32;
    let mut pixels = vec![PAPER; (width * height) as usize];
    for (line, chars) in rows.iter().enumerate() {
        let top = line as u32 * CELL.1 * scale;
        draw(chars, &mut pixels, width, top, scale);
    }
    Panel {
        width,
        height,
        pixels,
        centered: false,
        origin: None,
    }
}

fn draw(chars: &[char], pixels: &mut [u32], width: u32, top: u32, scale: u32) {
    draw_at(chars, pixels, width, scale, top + scale, scale, INK);
}

fn draw_at(
    chars: &[char],
    pixels: &mut [u32],
    width: u32,
    left: u32,
    top: u32,
    scale: u32,
    color: u32,
) {
    let stride = width as usize;
    if stride == 0 {
        return;
    }
    let height = (pixels.len() / stride) as u32;
    let s = scale.max(1);
    for (column, &c) in chars.iter().enumerate() {
        let Some(glyph) = lookup_glyph(c) else {
            continue;
        };
        let gx = left.saturating_add((column as u32) * CELL.0 * s);
        blit_glyph_raw(pixels, width, height, gx, top, s, &glyph, color);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn blit_glyph_raw(
    pixels: &mut [u32],
    width: u32,
    height: u32,
    gx: u32,
    gy: u32,
    s: u32,
    glyph: &Glyph,
    color: u32,
) {
    if gx >= width || gy >= height {
        return;
    }
    let stride = width as usize;
    let fully_inside = gx.saturating_add(5 * s) <= width && gy.saturating_add(7 * s) <= height;
    if fully_inside {
        if s == 1 {
            let base_x = gx as usize;
            let mut row_off = (gy as usize) * stride + base_x;
            for &bits in glyph {
                if bits != 0 {
                    if bits & 0x10 != 0 {
                        pixels[row_off] = color;
                    }
                    if bits & 0x08 != 0 {
                        pixels[row_off + 1] = color;
                    }
                    if bits & 0x04 != 0 {
                        pixels[row_off + 2] = color;
                    }
                    if bits & 0x02 != 0 {
                        pixels[row_off + 3] = color;
                    }
                    if bits & 0x01 != 0 {
                        pixels[row_off + 4] = color;
                    }
                }
                row_off += stride;
            }
            return;
        }
        if s == 2 {
            let base_x = gx as usize;
            let mut row_off = (gy as usize) * stride + base_x;
            for &bits in glyph {
                if bits != 0 {
                    let row2 = row_off + stride;
                    for bit in 0..5usize {
                        if bits & (0x10 >> bit) != 0 {
                            let dx = bit * 2;
                            pixels[row_off + dx] = color;
                            pixels[row_off + dx + 1] = color;
                            pixels[row2 + dx] = color;
                            pixels[row2 + dx + 1] = color;
                        }
                    }
                }
                row_off += stride * 2;
            }
            return;
        }
        let s_us = s as usize;
        let base_x = gx as usize;
        let mut base_y = gy as usize;
        for &bits in glyph {
            if bits != 0 {
                for bit in 0..5usize {
                    if bits & (0x10 >> bit) != 0 {
                        let x0 = base_x + bit * s_us;
                        let x1 = x0 + s_us;
                        for dy in 0..s_us {
                            let r = (base_y + dy) * stride;
                            pixels[r + x0..r + x1].fill(color);
                        }
                    }
                }
            }
            base_y += s_us;
        }
        return;
    }

    // Partially clipped glyph fallback.
    for (row, &bits) in glyph.iter().enumerate() {
        if bits == 0 {
            continue;
        }
        let y0 = gy.saturating_add(row as u32 * s);
        let y1 = y0.saturating_add(s).min(height);
        if y0 >= y1 {
            continue;
        }
        for bit in 0..5u32 {
            if bits & (0x10 >> bit) == 0 {
                continue;
            }
            let x0 = gx.saturating_add(bit * s);
            let x1 = x0.saturating_add(s).min(width);
            if x0 >= x1 {
                continue;
            }
            for py in y0..y1 {
                let r = (py as usize) * stride;
                pixels[r + x0 as usize..r + x1 as usize].fill(color);
            }
        }
    }
}

fn fill_rect(pixels: &mut [u32], stride: u32, x: u32, y: u32, w: u32, h: u32, color: u32) {
    let total_h = pixels.len() as u32 / stride.max(1);
    let x1 = (x + w).min(stride);
    let y1 = (y + h).min(total_h);
    if x >= x1 || y >= y1 {
        return;
    }
    for row in y..y1 {
        let start = (row * stride + x) as usize;
        let end = (row * stride + x1) as usize;
        pixels[start..end].fill(color);
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> Vec<char> {
    let lower: Vec<char> = text.chars().map(|c| c.to_ascii_lowercase()).collect();
    if lower.len() <= max_chars {
        return lower;
    }
    let keep = max_chars.saturating_sub(3);
    let mut out = lower[..keep].to_vec();
    out.extend(['.', '.', '.']);
    out
}

/// Stamps an alpha-keyed HUD overlay (`(word >> 24)` is 8-bit straight alpha:
/// `0` stays transparent, `255` draws opaque `0x00RRGGBB`, intermediate values
/// alpha-blend smoothly) into a CPU-blitted framebuffer.
pub fn stamp_keyed(panel: &Panel, frame: &mut [u32], frame_width: u32, frame_height: u32) {
    let (ox, oy) = panel.origin.unwrap_or((0, 0));
    let w = panel.width.min(frame_width.saturating_sub(ox)) as usize;
    let h = panel.height.min(frame_height.saturating_sub(oy)) as usize;
    let src_stride = panel.width as usize;
    let dst_stride = frame_width as usize;
    let ox_us = ox as usize;
    let oy_us = oy as usize;
    for y in 0..h {
        let src_base = y * src_stride;
        let dst_base = (oy_us + y) * dst_stride + ox_us;
        let src_row = &panel.pixels[src_base..src_base + w];
        let dst_row = &mut frame[dst_base..dst_base + w];
        for (dst_px, &word) in dst_row.iter_mut().zip(src_row) {
            let alpha = word >> 24;
            if alpha == 0 {
                continue;
            }
            if alpha == 255 {
                *dst_px = word & 0x00FF_FFFF;
            } else {
                let inv = 255 - alpha;
                let dst = *dst_px;
                let r = div255_round(((word >> 16) & 0xFF) * alpha + ((dst >> 16) & 0xFF) * inv);
                let g = div255_round(((word >> 8) & 0xFF) * alpha + ((dst >> 8) & 0xFF) * inv);
                let b = div255_round((word & 0xFF) * alpha + (dst & 0xFF) * inv);
                *dst_px = (r << 16) | (g << 8) | b;
            }
        }
    }
}

/// Stamps an anti-aliased Solar-Gold co-creation attention reticle into a
/// CPU-blitted `0x00RRGGBB` frame buffer.
pub fn stamp_reticle(
    mark: super::attention::ActiveMark,
    frame: &mut [u32],
    frame_width: u32,
    frame_height: u32,
) {
    if mark.alpha <= 0.001 || mark.radius <= 1.0 || frame_width == 0 || frame_height == 0 {
        return;
    }
    let r = mark.radius;
    let px = (r / 18.0).max(1.0);
    let reach = (r * 1.55).ceil() as i32;
    let cx = mark.x;
    let cy = mark.y;
    let x0 = ((cx.floor() as i32) - reach).max(0) as u32;
    let y0 = ((cy.floor() as i32) - reach).max(0) as u32;
    let x1 = ((cx.ceil() as i32) + reach)
        .min(frame_width as i32 - 1)
        .max(0) as u32;
    let y1 = ((cy.ceil() as i32) + reach)
        .min(frame_height as i32 - 1)
        .max(0) as u32;
    let smoothstep = |e0: f32, e1: f32, x: f32| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    for y in y0..=y1 {
        let dy = y as f32 + 0.5 - cy;
        let row = y as usize * frame_width as usize;
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - cx;
            let d = dx.hypot(dy);
            if d > r * 1.55 {
                continue;
            }
            let outer = 1.0 - smoothstep(0.95 * px, 2.05 * px, (d - r).abs());
            let inner = (1.0 - smoothstep(0.65 * px, 1.65 * px, (d - r * 0.50).abs())) * 0.65;
            let dot_c = 1.0 - smoothstep(1.35 * px, 2.35 * px, d);
            let on_axis = (1.0 - smoothstep(0.70 * px, 1.60 * px, dx.abs()))
                .max(1.0 - smoothstep(0.70 * px, 1.60 * px, dy.abs()));
            let ticks = if d >= r * 0.72 && d <= r * 1.32 {
                on_axis * 0.90
            } else {
                0.0
            };
            let ink = outer.max(inner).max(dot_c).max(ticks).clamp(0.0, 1.0) * mark.alpha;
            let halo = (-((d - r) / (3.4 * px)).powi(2)).exp() * 0.36 * mark.alpha;
            if ink <= 0.001 && halo <= 0.001 {
                continue;
            }
            let p = frame[row + x as usize];
            let br = ((p >> 16) & 0xFF) as f32 / 255.0 * (1.0 - halo);
            let bg = ((p >> 8) & 0xFF) as f32 / 255.0 * (1.0 - halo);
            let bb = (p & 0xFF) as f32 / 255.0 * (1.0 - halo);
            let mix = |a: f32, b: f32| ((a + (b - a) * ink).clamp(0.0, 1.0) * 255.0).round() as u32;
            frame[row + x as usize] = (mix(br, 1.0) << 16) | (mix(bg, 0.70) << 8) | mix(bb, 0.06);
        }
    }
}

/// Stamps the panel into the top-left (or center when `panel.centered`, or
/// `panel.origin` when given) of a `0x00RRGGBB` frame, clipped.
pub fn stamp(panel: &Panel, frame: &mut [u32], frame_width: u32, frame_height: u32) {
    let (ox, oy) = if panel.centered {
        (
            frame_width.saturating_sub(panel.width) / 2,
            frame_height.saturating_sub(panel.height) / 2,
        )
    } else if let Some((x, y)) = panel.origin {
        (x.min(frame_width), y.min(frame_height))
    } else {
        (0, 0)
    };
    let width = panel.width.min(frame_width.saturating_sub(ox)) as usize;
    let height = panel.height.min(frame_height.saturating_sub(oy)) as usize;
    for y in 0..height {
        let from = y * panel.width as usize;
        let to = (oy as usize + y) * frame_width as usize + ox as usize;
        frame[to..to + width].copy_from_slice(&panel.pixels[from..from + width]);
    }
}
