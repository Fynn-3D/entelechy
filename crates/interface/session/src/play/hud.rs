//! The F10 frame data, rendered on the CPU with a 5x7 font into
//! `0x00RRGGBB` pixels for a presenter to overlay: a line of the frame's
//! times, then the nodes that kept the device busiest. Times come from the
//! host's clock, and the device's own where it keeps one.

use std::time::Duration;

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
];

const MIDDLE_DOT_GLYPH: Glyph = [0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00, 0x00];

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

/// Content of the centered Entelechy boot and empty-stage card, matching the
/// web player's Minimalist Soul 6-square Living Seed & Open DAG screen.
#[derive(Clone, Debug, PartialEq)]
pub struct StageCard {
    /// Small Solar-Gold pill badge at the top (`native · gpu` or `live · 127.0.0.1:7788`).
    pub badge: String,
    /// Scene title when loading (`None` on an empty resting stage).
    pub title: Option<String>,
    /// Loading progress in `0.0..=1.0` (`None` on an empty resting stage, where
    /// all three tiers of the emblem stand fully lit).
    pub progress: Option<f32>,
    /// Whether loading faulted.
    pub failed: bool,
    /// Status or instruction line below the progress bar.
    pub detail: String,
}

/// Builds a live [`StageCard`] from `progress` as a scene's Kernels compile
/// and build on the device.
pub fn loading_card(badge: &str, title: &str, progress: &entelechy_kernel::Progress) -> StageCard {
    use entelechy_kernel::Stage;
    let now = progress.now();
    let total = now.seeds.len();
    if total == 0 {
        return StageCard {
            badge: badge.to_owned(),
            title: Some(title.to_owned()),
            progress: Some(0.08),
            failed: false,
            detail: "preparing scene...".to_owned(),
        };
    }
    let built = now.built();
    let weighted: f32 = now
        .seeds
        .iter()
        .map(|seed| match seed.stage {
            Stage::Waiting => 0.0,
            Stage::Compiling => 0.25,
            Stage::Compiled => 0.55,
            Stage::Building => {
                let creep = 1.0 - (-seed.took.as_secs_f32() * 0.55).exp();
                0.72 + 0.24 * creep
            }
            Stage::Built => 1.0,
        })
        .sum();
    let part = (0.08 + 0.90 * (weighted / total as f32)).clamp(0.08, 0.99);
    let detail = match now.longest() {
        Some(seed) => {
            let verb = match seed.stage {
                Stage::Compiling => "compiling",
                _ => "building",
            };
            let secs = seed.took.as_secs_f32();
            if secs >= 0.2 {
                format!("{built}/{total} · {verb} {} · {secs:.1}s", seed.id)
            } else {
                format!("{built}/{total} · {verb} {}", seed.id)
            }
        }
        None if built > 0 => format!("{built}/{total} kernels ready"),
        None => {
            let compiled = now
                .seeds
                .iter()
                .filter(|seed| seed.stage == Stage::Compiled)
                .count();
            if compiled > 0 {
                format!("{compiled}/{total} kernels prepared")
            } else {
                "preparing scene...".to_owned()
            }
        }
    };
    StageCard {
        badge: badge.to_owned(),
        title: Some(title.to_owned()),
        progress: Some(part),
        failed: false,
        detail,
    }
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

fn wrap_card_lines(text: &str, max_cols: usize, max_lines: usize) -> Vec<Vec<char>> {
    let mut lines: Vec<String> = Vec::new();
    for raw in text.lines() {
        let mut current = String::new();
        for word in raw.split_whitespace() {
            let wlen = word.chars().count();
            let needed = if current.is_empty() {
                wlen
            } else {
                current.chars().count() + 1 + wlen
            };
            if needed <= max_cols {
                if !current.is_empty() {
                    current.push(' ');
                }
                current.push_str(word);
            } else {
                if !current.is_empty() {
                    lines.push(std::mem::take(&mut current));
                    if lines.len() >= max_lines {
                        break;
                    }
                }
                let mut rest = word;
                while rest.chars().count() > max_cols && lines.len() < max_lines {
                    let split = rest
                        .char_indices()
                        .nth(max_cols)
                        .map_or(rest.len(), |(idx, _)| idx);
                    lines.push(rest[..split].to_owned());
                    rest = &rest[split..];
                }
                if lines.len() >= max_lines {
                    break;
                }
                current.push_str(rest);
            }
        }
        if lines.len() >= max_lines {
            break;
        }
        if !current.is_empty() {
            lines.push(current);
            if lines.len() >= max_lines {
                break;
            }
        }
    }
    lines
        .into_iter()
        .map(|line| line.chars().map(|c| c.to_ascii_lowercase()).collect())
        .collect()
}

/// Renders the centered Entelechy boot / empty-stage card at `scale` device
/// pixels per logical pixel.
pub fn stage_card(card: &StageCard, scale: u32) -> Panel {
    const CARD_BG: u32 = 0x0005_0505;
    const CARD_BORDER: u32 = 0x0026_2626;
    const SOLAR_GOLD: u32 = 0x00FF_B000;
    const PURE_WHITE: u32 = 0x00FF_FFFF;
    const TIER2_DIM: u32 = 0x0037_3737;
    const TIER3_DIM: u32 = 0x0028_2828;
    const HORIZON: u32 = 0x0059_5959;
    const TRACK: u32 = 0x0026_2626;
    const SUBTLE_TRACK: u32 = 0x001A_1A1A;
    const MUTED: u32 = 0x008C_8C8C;
    const FAULT_BAR: u32 = 0x00FF_3B30;
    const FAULT_TEXT: u32 = 0x00FC_A5A5;

    let s = scale.max(1);
    let card_w = 348 * s;
    let pad_y = 28 * s;
    let badge_chars = truncate_chars(&card.badge, 42);
    let badge_text_w = badge_chars.len().saturating_sub(1) as u32 * CELL.0 * s + 5 * s;
    let badge_w = badge_text_w + 16 * s;
    let badge_h = 15 * s;

    let emblem_px = |v: u32| (v * 3 * s) / 2;
    let emblem_w = emblem_px(50);
    let emblem_h = emblem_px(42);

    let wm_unit = 2 * s;
    let wm_letters = "entelechy";
    let wm_units_w: u32 = wm_letters
        .chars()
        .filter_map(|c| WORDMARK_GLYPHS.iter().find(|(ch, _, _)| *ch == c))
        .map(|(_, w, _)| *w + 1)
        .sum::<u32>()
        .saturating_sub(1);
    let wm_w = wm_units_w * wm_unit;
    let wm_h = 13 * wm_unit;

    let title_chars = card.title.as_deref().map(|t| truncate_chars(t, 44));
    let detail_rows = wrap_card_lines(&card.detail, 48, 5);

    let mut y = pad_y;
    let badge_y = y;
    y += badge_h + 16 * s;
    let emblem_y = y;
    y += emblem_h + 12 * s;
    let wm_y = y;
    y += wm_h;
    let title_y = if title_chars.is_some() {
        y += 14 * s;
        let at = y;
        y += 7 * s;
        Some(at)
    } else {
        None
    };
    y += 16 * s;
    let bar_y = y;
    let bar_h = 2 * s;
    y += bar_h + 14 * s;
    let detail_y = y;
    let detail_h = if detail_rows.is_empty() {
        7 * s
    } else {
        (detail_rows.len() as u32 - 1) * 10 * s + 7 * s
    };
    y += detail_h + pad_y;
    let card_h = y;

    let mut pixels = vec![CARD_BG; (card_w * card_h) as usize];
    let border = s.min(2);
    fill_rect(&mut pixels, card_w, 0, 0, card_w, border, CARD_BORDER);
    fill_rect(
        &mut pixels,
        card_w,
        0,
        card_h - border,
        card_w,
        border,
        CARD_BORDER,
    );
    fill_rect(&mut pixels, card_w, 0, 0, border, card_h, CARD_BORDER);
    fill_rect(
        &mut pixels,
        card_w,
        card_w - border,
        0,
        border,
        card_h,
        CARD_BORDER,
    );

    // Top badge (`native · gpu` or `live · 127.0.0.1:7788`).
    if !badge_chars.is_empty() {
        let bx = (card_w - badge_w) / 2;
        fill_rect(
            &mut pixels,
            card_w,
            bx,
            badge_y,
            badge_w,
            badge_h,
            SOLAR_GOLD,
        );
        draw_at(
            &badge_chars,
            &mut pixels,
            card_w,
            bx + 8 * s,
            badge_y + 4 * s,
            s,
            0x0000_0000,
        );
    }

    // 6-Square Living Seed & Open DAG emblem (`viewBox="0 0 50 42"`).
    let ex = (card_w - emblem_w) / 2;
    let t2_color = match card.progress {
        None => PURE_WHITE,
        Some(p) if p >= 0.28 => PURE_WHITE,
        Some(_) => TIER2_DIM,
    };
    let t3_color = match card.progress {
        None => PURE_WHITE,
        Some(p) if p >= 0.55 => PURE_WHITE,
        Some(_) => TIER3_DIM,
    };
    let sq = emblem_px(10);
    for gx in [0, 20, 40] {
        fill_rect(
            &mut pixels,
            card_w,
            ex + emblem_px(gx),
            emblem_y + emblem_px(2),
            sq,
            sq,
            t3_color,
        );
    }
    for gx in [10, 30] {
        fill_rect(
            &mut pixels,
            card_w,
            ex + emblem_px(gx),
            emblem_y + emblem_px(12),
            sq,
            sq,
            t2_color,
        );
    }
    fill_rect(
        &mut pixels,
        card_w,
        ex + emblem_px(20),
        emblem_y + emblem_px(22),
        sq,
        sq,
        SOLAR_GOLD,
    );
    fill_rect(
        &mut pixels,
        card_w,
        ex + emblem_px(15),
        emblem_y + emblem_px(38),
        emblem_px(20),
        emblem_px(2).max(s),
        HORIZON,
    );

    // Bold geometric `entelechy` wordmark.
    let mut wx = (card_w - wm_w) / 2;
    for ch in wm_letters.chars() {
        let Some((_, gw, rows)) = WORDMARK_GLYPHS.iter().find(|(c, _, _)| *c == ch) else {
            continue;
        };
        for (row, bits) in rows.iter().enumerate() {
            for col in 0..*gw {
                if bits & (1 << (gw - 1 - col)) != 0 {
                    fill_rect(
                        &mut pixels,
                        card_w,
                        wx + col * wm_unit,
                        wm_y + row as u32 * wm_unit,
                        wm_unit,
                        wm_unit,
                        PURE_WHITE,
                    );
                }
            }
        }
        wx += (*gw + 1) * wm_unit;
    }

    // Optional scene title.
    if let (Some(at_y), Some(chars)) = (title_y, &title_chars)
        && !chars.is_empty()
    {
        let tw = (chars.len() as u32 * CELL.0 - 1) * s;
        draw_at(
            chars,
            &mut pixels,
            card_w,
            card_w.saturating_sub(tw) / 2,
            at_y,
            s,
            PURE_WHITE,
        );
    }

    // Progress bar (or quiet Solar-Seed horizon tick on an empty resting stage).
    let bar_w = 260 * s;
    let bar_x = (card_w - bar_w) / 2;
    match card.progress {
        Some(part) => {
            fill_rect(&mut pixels, card_w, bar_x, bar_y, bar_w, bar_h, TRACK);
            let fill_color = if card.failed { FAULT_BAR } else { SOLAR_GOLD };
            let fill_w = if card.failed {
                bar_w
            } else {
                ((part.clamp(0.06, 1.0) * bar_w as f32).round() as u32).clamp(1, bar_w)
            };
            fill_rect(&mut pixels, card_w, bar_x, bar_y, fill_w, bar_h, fill_color);
        }
        None => {
            let line_h = s;
            fill_rect(
                &mut pixels,
                card_w,
                bar_x,
                bar_y,
                bar_w,
                line_h,
                SUBTLE_TRACK,
            );
            let tick_w = if card.failed { bar_w } else { 24 * s };
            let tick_color = if card.failed { FAULT_BAR } else { SOLAR_GOLD };
            fill_rect(
                &mut pixels,
                card_w,
                (card_w - tick_w) / 2,
                bar_y,
                tick_w,
                bar_h,
                tick_color,
            );
        }
    }

    // Detail / status lines (wrapped and centered).
    let detail_color = if card.failed { FAULT_TEXT } else { MUTED };
    for (idx, row_chars) in detail_rows.iter().enumerate() {
        if row_chars.is_empty() {
            continue;
        }
        let dw = (row_chars.len() as u32 * CELL.0 - 1) * s;
        draw_at(
            row_chars,
            &mut pixels,
            card_w,
            card_w.saturating_sub(dw) / 2,
            detail_y + idx as u32 * 10 * s,
            s,
            detail_color,
        );
    }

    Panel {
        width: card_w,
        height: card_h,
        pixels,
        centered: true,
        origin: None,
    }
}

/// Renders a crisp obsidian + Solar-Gold co-creation attention label pill
/// anchored at `origin` beside an active AI reticle.
pub fn attention_pill(label: &str, scale: u32, origin: (u32, u32)) -> Panel {
    let s = scale.max(1);
    let chars: Vec<char> = label
        .trim()
        .chars()
        .take(40)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let pad_x = 5 * s;
    let pad_y = 3 * s;
    let text_w = if chars.is_empty() {
        0
    } else {
        (chars.len() as u32 * CELL.0 - 1) * s
    };
    let width = text_w + pad_x * 2;
    let height = 7 * s + pad_y * 2;
    const BG: u32 = 0x0010_141C;
    const BORDER: u32 = 0x00FF_B000;
    const TEXT: u32 = 0x00FF_F4D6;
    let mut pixels = vec![BG; (width * height) as usize];
    for x in 0..width {
        for b in 0..s {
            pixels[(b * width + x) as usize] = BORDER;
            pixels[((height - 1 - b) * width + x) as usize] = BORDER;
        }
    }
    for y in 0..height {
        for b in 0..s {
            pixels[(y * width + b) as usize] = BORDER;
            pixels[(y * width + width - 1 - b) as usize] = BORDER;
        }
    }
    draw_at(&chars, &mut pixels, width, pad_x, pad_y, s, TEXT);
    Panel {
        width,
        height,
        pixels,
        centered: false,
        origin: Some(origin),
    }
}

/// Descriptor of one universe tile drawn into the alpha-keyed Multiverse Stage
/// HUD overlay ([`multiverse_overlay`]).
pub struct MultiverseTileBadge<'a> {
    /// Target sub-rectangle `(x, y, width, height)` in physical window pixels.
    pub cell: super::Placement,
    /// Display label rendered in the tile's top-left pill (e.g. `"[1] dig_voxel · 2.4ms"`).
    pub label: &'a str,
    /// Whether this tile currently owns keyboard, pointer, gamepad, and audio focus.
    pub focused: bool,
    /// Whether this tile encountered a compile or evaluation error.
    pub failed: bool,
}

/// Renders an alpha-keyed fullscreen HUD overlay (`0xFFRRGGBB` opaque, `0`
/// transparent) with crisp tile borders, a Solar-Gold focused frame, and a
/// compact top-left status badge for every universe on the Multiverse Stage.
pub fn multiverse_overlay(
    tiles: &[MultiverseTileBadge<'_>],
    width: u32,
    height: u32,
    scale: u32,
) -> Panel {
    multiverse_overlay_with_footer(tiles, None, width, height, scale)
}

/// [`multiverse_overlay`] with an optional compact bottom-right stage status
/// pill (page indicator, universe count, and command-bar shortcut hint).
pub fn multiverse_overlay_with_footer(
    tiles: &[MultiverseTileBadge<'_>],
    footer: Option<&str>,
    width: u32,
    height: u32,
    scale: u32,
) -> Panel {
    if width == 0 || height == 0 {
        return Panel {
            width: 0,
            height: 0,
            pixels: Vec::new(),
            centered: false,
            origin: Some((0, 0)),
        };
    }
    let s = scale.max(1);
    let mut pixels = vec![0u32; (width as usize).saturating_mul(height as usize)];

    const OPAQUE: u32 = 0xFF00_0000;
    const LINE_DIM: u32 = OPAQUE | 0x0026_262E;
    const LINE_GOLD: u32 = OPAQUE | 0x00FF_B000;
    const LINE_ERR: u32 = OPAQUE | 0x00FF_3B30;
    const PILL_BG: u32 = OPAQUE | 0x000D_0E12;
    const PILL_BG_ERR: u32 = OPAQUE | 0x0026_0C0C;
    const TEXT_GOLD: u32 = OPAQUE | 0x00FF_F4D6;
    const TEXT_DIM: u32 = OPAQUE | 0x00C8_C8D2;
    const TEXT_ERR: u32 = OPAQUE | 0x00FF_C8C4;

    let set_px = |buf: &mut [u32], x: u32, y: u32, col: u32| {
        if x < width && y < height {
            buf[(y * width + x) as usize] = col;
        }
    };

    // Draw unfocused borders first, then focused tile border on top so shared
    // cell boundaries always show the crisp Solar-Gold active frame.
    for pass in [false, true] {
        for tile in tiles {
            if tile.focused != pass {
                continue;
            }
            let c = tile.cell;
            if c.width == 0 || c.height == 0 {
                continue;
            }
            let border_col = if tile.failed {
                LINE_ERR
            } else if tile.focused {
                LINE_GOLD
            } else {
                LINE_DIM
            };
            let thick = if tile.focused { (2 * s).max(2) } else { s };
            let x0 = c.x.min(width);
            let y0 = c.y.min(height);
            let x1 = c.x.saturating_add(c.width).min(width);
            let y1 = c.y.saturating_add(c.height).min(height);
            for b in 0..thick {
                for x in x0..x1 {
                    if y0 + b < y1 {
                        set_px(&mut pixels, x, y0 + b, border_col);
                    }
                    if y1 > b && y1 - 1 - b >= y0 {
                        set_px(&mut pixels, x, y1 - 1 - b, border_col);
                    }
                }
                for y in y0..y1 {
                    if x0 + b < x1 {
                        set_px(&mut pixels, x0 + b, y, border_col);
                    }
                    if x1 > b && x1 - 1 - b >= x0 {
                        set_px(&mut pixels, x1 - 1 - b, y, border_col);
                    }
                }
            }

            // Compact top-left label pill inside the tile.
            let chars: Vec<char> = tile
                .label
                .trim()
                .chars()
                .take(44)
                .map(|ch| ch.to_ascii_lowercase())
                .collect();
            if chars.is_empty() {
                continue;
            }
            let pad_x = 4 * s;
            let pad_y = 3 * s;
            let text_w = (chars.len() as u32 * CELL.0 - 1) * s;
            let pill_w = (text_w + pad_x * 2).min(c.width.saturating_sub(thick * 2));
            let pill_h = (7 * s + pad_y * 2).min(c.height.saturating_sub(thick * 2));
            if pill_w <= pad_x * 2 || pill_h <= pad_y * 2 {
                continue;
            }
            let px0 = x0.saturating_add(thick + 2 * s).min(x1);
            let py0 = y0.saturating_add(thick + 2 * s).min(y1);
            let px1 = px0.saturating_add(pill_w).min(x1);
            let py1 = py0.saturating_add(pill_h).min(y1);
            let bg = if tile.failed { PILL_BG_ERR } else { PILL_BG };
            for y in py0..py1 {
                for x in px0..px1 {
                    let on_edge = x < px0 + s || x + s >= px1 || y < py0 + s || y + s >= py1;
                    set_px(&mut pixels, x, y, if on_edge { border_col } else { bg });
                }
            }
            let txt_col = if tile.failed {
                TEXT_ERR
            } else if tile.focused {
                TEXT_GOLD
            } else {
                TEXT_DIM
            };
            let max_chars = ((px1
                .saturating_sub(px0)
                .saturating_sub(pad_x * 2)
                .saturating_add(s))
                / (CELL.0 * s).max(1)) as usize;
            if max_chars > 0 {
                draw_at(
                    &chars[..chars.len().min(max_chars)],
                    &mut pixels,
                    width,
                    px0 + pad_x,
                    py0 + pad_y,
                    s,
                    txt_col,
                );
            }
        }
    }

    if let Some(footer_text) = footer {
        let chars = truncate_chars(footer_text.trim(), 56);
        if !chars.is_empty() {
            let pad_x = 5 * s;
            let pad_y = 3 * s;
            let text_w = (chars.len() as u32 * CELL.0 - 1) * s;
            let pill_w = (text_w + pad_x * 2).min(width.saturating_sub(12 * s));
            let pill_h = 7 * s + pad_y * 2;
            if pill_w > pad_x * 2 && pill_h + 8 * s <= height {
                let px1 = width.saturating_sub(8 * s);
                let py1 = height.saturating_sub(8 * s);
                let px0 = px1.saturating_sub(pill_w);
                let py0 = py1.saturating_sub(pill_h);
                for y in py0..py1 {
                    for x in px0..px1 {
                        let on_edge = x < px0 + s || x + s >= px1 || y < py0 + s || y + s >= py1;
                        set_px(&mut pixels, x, y, if on_edge { LINE_GOLD } else { PILL_BG });
                    }
                }
                let max_chars = ((px1
                    .saturating_sub(px0)
                    .saturating_sub(pad_x * 2)
                    .saturating_add(s))
                    / (CELL.0 * s).max(1)) as usize;
                if max_chars > 0 {
                    draw_at(
                        &chars[..chars.len().min(max_chars)],
                        &mut pixels,
                        width,
                        px0 + pad_x,
                        py0 + pad_y,
                        s,
                        TEXT_GOLD,
                    );
                }
            }
        }
    }

    Panel {
        width,
        height,
        pixels,
        centered: false,
        origin: Some((0, 0)),
    }
}

/// One row rendered inside the interactive Player command bar ([`command_bar`]).
pub struct CommandBarLine<'a> {
    /// Left-aligned primary label (command, branch name, or inspection row).
    pub primary: &'a str,
    /// Optional right-aligned subtle metadata or usage hint.
    pub detail: &'a str,
    /// Whether this row is currently selected (`Up`/`Down`).
    pub selected: bool,
    /// Whether this row represents the active/focused universe.
    pub active: bool,
}

/// Visual state rendered into the Player's interactive Obsidian + Solar-Gold
/// command bar ([`command_bar`]).
pub struct CommandBarView<'a> {
    /// Top header strip (active branch, page, world count).
    pub header: &'a str,
    /// Current command input text.
    pub input: &'a str,
    /// Caret position in Unicode characters (`0..=input.chars().count()`).
    pub cursor: usize,
    /// Optional one-line result or error banner `(message, is_error)`.
    pub feedback: Option<(&'a str, bool)>,
    /// Filtered suggestions or multi-line command output rows.
    pub rows: &'a [CommandBarLine<'a>],
    /// Bottom keybind hint strip.
    pub footer: &'a str,
}

/// Renders the floating top-center Obsidian + Solar-Gold interactive command
/// palette for `entelechy-player`.
pub fn command_bar(view: &CommandBarView<'_>, win_w: u32, win_h: u32, scale: u32) -> Panel {
    if win_w == 0 || win_h == 0 {
        return Panel::default();
    }
    const BG: u32 = 0x000A_0B0F;
    const HEADER_BG: u32 = 0x0010_1219;
    const INPUT_BG: u32 = 0x0014_1721;
    const ROW_SEL_BG: u32 = 0x0021_1B0E;
    const BORDER: u32 = 0x00FF_B000;
    const DIVIDER: u32 = 0x0022_2530;
    const GOLD: u32 = 0x00FF_B000;
    const IVORY: u32 = 0x00FF_F6E0;
    const TEXT: u32 = 0x00D8_DCE6;
    const MUTED: u32 = 0x0080_8696;
    const OK_TEXT: u32 = 0x0082_E5AA;
    const ERR_TEXT: u32 = 0x00FF_7B72;
    const ERR_BG: u32 = 0x0024_0D0E;
    const OK_BG: u32 = 0x000D_1F16;

    let s = scale.max(1);
    let max_w = win_w.saturating_sub(24 * s).max(160 * s).min(win_w);
    let width = (500 * s).min(max_w);
    let pad_x = 10 * s;
    let char_w = (CELL.0 * s).max(1);
    let max_cols = ((width.saturating_sub(pad_x * 2)) / char_w).max(8) as usize;

    let header_h = 15 * s;
    let input_h = 19 * s;
    let feedback_h = if view.feedback.is_some() { 15 * s } else { 0 };
    let row_h = 13 * s;
    let footer_h = 13 * s;
    let max_rows_fit = ((win_h
        .saturating_sub(64 * s)
        .saturating_sub(header_h + input_h + feedback_h + footer_h + 6 * s))
        / row_h)
        .min(10) as usize;
    let shown_rows = view.rows.len().min(max_rows_fit);
    let rows_h = shown_rows as u32 * row_h;
    let height = (header_h + input_h + feedback_h + rows_h + footer_h + 4 * s).min(win_h);

    let mut pixels = vec![BG; (width as usize).saturating_mul(height as usize)];

    // Header band.
    fill_rect(
        &mut pixels,
        width,
        s,
        s,
        width.saturating_sub(2 * s),
        header_h,
        HEADER_BG,
    );
    let header_chars = truncate_chars(view.header, max_cols);
    draw_at(&header_chars, &mut pixels, width, pad_x, s + 4 * s, s, GOLD);

    // Input trough.
    let input_y = s + header_h;
    fill_rect(
        &mut pixels,
        width,
        s,
        input_y,
        width.saturating_sub(2 * s),
        s,
        DIVIDER,
    );
    fill_rect(
        &mut pixels,
        width,
        s,
        input_y + s,
        width.saturating_sub(2 * s),
        input_h.saturating_sub(s),
        INPUT_BG,
    );
    let prompt_y = input_y + 6 * s;
    draw_at(&[':', ' '], &mut pixels, width, pad_x, prompt_y, s, GOLD);
    let input_chars: Vec<char> = view.input.chars().map(|c| c.to_ascii_lowercase()).collect();
    let input_cols = max_cols.saturating_sub(3).max(1);
    let cursor = view.cursor.min(input_chars.len());
    let scroll = if cursor >= input_cols {
        cursor + 1 - input_cols
    } else {
        0
    };
    let visible_end = (scroll + input_cols).min(input_chars.len());
    let visible_slice = &input_chars[scroll..visible_end];
    let text_x = pad_x + 2 * char_w;
    draw_at(
        visible_slice,
        &mut pixels,
        width,
        text_x,
        prompt_y,
        s,
        IVORY,
    );
    // Crisp Solar-Gold block caret.
    let caret_col = cursor.saturating_sub(scroll);
    let caret_x = text_x + caret_col as u32 * char_w;
    if caret_x + 2 * s <= width.saturating_sub(pad_x) {
        fill_rect(
            &mut pixels,
            width,
            caret_x,
            prompt_y.saturating_sub(s),
            2 * s,
            9 * s,
            GOLD,
        );
    }

    // Optional feedback banner.
    let mut y = input_y + input_h;
    if let Some((msg, is_err)) = view.feedback {
        fill_rect(
            &mut pixels,
            width,
            s,
            y,
            width.saturating_sub(2 * s),
            feedback_h,
            if is_err { ERR_BG } else { OK_BG },
        );
        let msg_chars = truncate_chars(msg, max_cols);
        draw_at(
            &msg_chars,
            &mut pixels,
            width,
            pad_x,
            y + 4 * s,
            s,
            if is_err { ERR_TEXT } else { OK_TEXT },
        );
        y += feedback_h;
    }

    // Divider above list.
    fill_rect(
        &mut pixels,
        width,
        s,
        y,
        width.saturating_sub(2 * s),
        s,
        DIVIDER,
    );
    y += s;

    // Suggestion / output rows.
    for row in view.rows.iter().take(shown_rows) {
        if y + row_h > height {
            break;
        }
        if row.selected {
            fill_rect(
                &mut pixels,
                width,
                s,
                y,
                width.saturating_sub(2 * s),
                row_h,
                ROW_SEL_BG,
            );
            fill_rect(&mut pixels, width, s, y, 3 * s, row_h, GOLD);
        }
        let marker = if row.selected {
            '>'
        } else if row.active {
            '*'
        } else {
            ' '
        };
        let text_y = y + 3 * s;
        if marker != ' ' {
            draw_at(&[marker], &mut pixels, width, pad_x, text_y, s, GOLD);
        }
        let detail_chars = if row.detail.is_empty() {
            Vec::new()
        } else {
            truncate_chars(row.detail, max_cols / 2)
        };
        let detail_cols = if detail_chars.is_empty() {
            0
        } else {
            detail_chars.len() + 2
        };
        let primary_cols = max_cols.saturating_sub(2 + detail_cols).max(4);
        let primary_chars = truncate_chars(row.primary, primary_cols);
        draw_at(
            &primary_chars,
            &mut pixels,
            width,
            pad_x + 2 * char_w,
            text_y,
            s,
            if row.selected || row.active {
                IVORY
            } else {
                TEXT
            },
        );
        if !detail_chars.is_empty() {
            let dw = detail_chars.len() as u32 * char_w;
            let dx = width.saturating_sub(pad_x).saturating_sub(dw);
            draw_at(
                &detail_chars,
                &mut pixels,
                width,
                dx,
                text_y,
                s,
                if row.selected { GOLD } else { MUTED },
            );
        }
        y += row_h;
    }

    // Footer hint band.
    if y + footer_h <= height {
        fill_rect(
            &mut pixels,
            width,
            s,
            y,
            width.saturating_sub(2 * s),
            s,
            DIVIDER,
        );
        let footer_chars = truncate_chars(view.footer, max_cols);
        draw_at(
            &footer_chars,
            &mut pixels,
            width,
            pad_x,
            y + 3 * s,
            s,
            MUTED,
        );
    }

    // Crisp outer Solar-Gold frame.
    fill_rect(&mut pixels, width, 0, 0, width, s, BORDER);
    fill_rect(
        &mut pixels,
        width,
        0,
        height.saturating_sub(s),
        width,
        s,
        BORDER,
    );
    fill_rect(&mut pixels, width, 0, 0, s, height, BORDER);
    fill_rect(
        &mut pixels,
        width,
        width.saturating_sub(s),
        0,
        s,
        height,
        BORDER,
    );

    let ox = win_w.saturating_sub(width) / 2;
    let oy = (20 * s).min(win_h.saturating_sub(height));
    Panel {
        width,
        height,
        pixels,
        centered: false,
        origin: Some((ox, oy)),
    }
}

/// Renders a compact bottom-center Obsidian + Solar-Gold toast notification
/// pill for quick feedback after executing a command-bar action.
pub fn toast_pill(text: &str, is_error: bool, win_w: u32, win_h: u32, scale: u32) -> Panel {
    if win_w == 0 || win_h == 0 || text.trim().is_empty() {
        return Panel::default();
    }
    let s = scale.max(1);
    let max_cols = ((win_w.saturating_sub(32 * s)) / (CELL.0 * s).max(1)).clamp(12, 72) as usize;
    let chars = truncate_chars(text.trim(), max_cols);
    let pad_x = 7 * s;
    let pad_y = 4 * s;
    let text_w = (chars.len() as u32 * CELL.0 - 1) * s;
    let width = (text_w + pad_x * 2).min(win_w);
    let height = (7 * s + pad_y * 2).min(win_h);
    let bg = if is_error { 0x0024_0D0E } else { 0x000D_0E12 };
    let border = if is_error { 0x00FF_3B30 } else { 0x00FF_B000 };
    let ink = if is_error { 0x00FF_C8C4 } else { 0x00FF_F4D6 };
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
    let ox = win_w.saturating_sub(width) / 2;
    let oy = win_h.saturating_sub(height + 16 * s);
    Panel {
        width,
        height,
        pixels,
        centered: false,
        origin: Some((ox, oy)),
    }
}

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
    clip: Option<super::Placement>,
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
    clip: Option<super::Placement>,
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

/// Dimensions `(advance_x, line_h)` of one HUD bitmap glyph cell at scale 1.
pub const fn glyph_cell() -> (u32, u32) {
    CELL
}

/// Display column width of `c` in HUD bitmap cells (`2` for CJK ideographs and
/// fullwidth forms, `1` for ASCII and narrow symbols).
pub const fn char_display_cols(c: char) -> usize {
    let cp = c as u32;
    if matches!(
        cp,
        0x1100..=0x115F
            | 0x2E80..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x20000..=0x3FFFD
    ) {
        2
    } else {
        1
    }
}

/// Total display column width of `text` in HUD bitmap cells.
pub fn str_display_cols(text: &str) -> usize {
    if text.is_ascii() {
        text.len()
    } else {
        text.chars().map(char_display_cols).sum()
    }
}

#[cfg(all(feature = "documents", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
fn blit_ui_glyph_argb(
    pixels: &mut [u32],
    panel_w: u32,
    panel_h: u32,
    x: u32,
    y: u32,
    glyph: &entelechy_documents::UiGlyph,
    argb: u32,
) {
    let ink_a = (argb >> 24) & 0xFF;
    if ink_a == 0 {
        return;
    }
    let sr = (argb >> 16) & 0xFF;
    let sg = (argb >> 8) & 0xFF;
    let sb = argb & 0xFF;
    let stride = panel_w as usize;
    let gw = glyph.width as usize;
    for gy in 0..glyph.height {
        let py = y as i32 + glyph.y_offset + gy as i32;
        if py < 0 || py as u32 >= panel_h {
            continue;
        }
        let dst_row = py as usize * stride;
        let src_row = gy as usize * gw;
        for gx in 0..glyph.width {
            let px = x.saturating_add(gx);
            if px >= panel_w {
                break;
            }
            let cov = u32::from(glyph.alpha[src_row + gx as usize]);
            if cov == 0 {
                continue;
            }
            let sa = div255_round(ink_a * cov);
            if sa == 0 {
                continue;
            }
            let slot = &mut pixels[dst_row + px as usize];
            if sa == 255 {
                *slot = (0xFF << 24) | (sr << 16) | (sg << 8) | sb;
                continue;
            }
            let dw = *slot;
            let da = (dw >> 24) & 0xFF;
            if da == 0 {
                *slot = (sa << 24) | (sr << 16) | (sg << 8) | sb;
                continue;
            }
            let inv = 255 - sa;
            let da_inv = div255_round(da * inv);
            let out_a = (sa + da_inv).min(255);
            if out_a == 0 {
                continue;
            }
            let dr = (dw >> 16) & 0xFF;
            let dg = (dw >> 8) & 0xFF;
            let db = dw & 0xFF;
            let out_r = ((sr * sa + dr * da_inv + out_a / 2) / out_a).min(255);
            let out_g = ((sg * sa + dg * da_inv + out_a / 2) / out_a).min(255);
            let out_b = ((sb * sa + db * da_inv + out_a / 2) / out_a).min(255);
            *slot = (out_a << 24) | (out_r << 16) | (out_g << 8) | out_b;
        }
    }
}

/// Resizes `panel`'s pixel buffer in place and clears it with `fill`,
/// reusing its existing heap capacity to avoid repeated large allocations.
pub fn reset_panel(
    panel: &mut Panel,
    width: u32,
    height: u32,
    fill: u32,
    centered: bool,
    origin: Option<(u32, u32)>,
) {
    let len = (width as usize).saturating_mul(height as usize);
    panel.width = width;
    panel.height = height;
    panel.centered = centered;
    panel.origin = origin;
    panel.pixels.resize(len, fill);
    panel.pixels.fill(fill);
}

/// Fills a rectangle in an alpha-keyed [`Panel`] (`0xAARRGGBB`) with `argb`.
pub fn fill_rect_argb(panel: &mut Panel, x: u32, y: u32, w: u32, h: u32, argb: u32) {
    if panel.width == 0 || panel.height == 0 || w == 0 || h == 0 {
        return;
    }
    let stride = panel.width as usize;
    let max_h = (panel.pixels.len() / stride).min(panel.height as usize) as u32;
    let x0 = x.min(panel.width) as usize;
    let x1 = x.saturating_add(w).min(panel.width) as usize;
    let y0 = y.min(max_h) as usize;
    let y1 = y.saturating_add(h).min(max_h) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    for row in y0..y1 {
        let base = row * stride;
        panel.pixels[base + x0..base + x1].fill(argb);
    }
}

/// Draws a 1-`thickness` rectangle border in an alpha-keyed [`Panel`] (`0xAARRGGBB`).
pub fn stroke_rect_argb(
    panel: &mut Panel,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    thickness: u32,
    argb: u32,
) {
    let t = thickness.max(1);
    if w == 0 || h == 0 {
        return;
    }
    fill_rect_argb(panel, x, y, w, t.min(h), argb);
    fill_rect_argb(
        panel,
        x,
        y.saturating_add(h.saturating_sub(t)),
        w,
        t.min(h),
        argb,
    );
    fill_rect_argb(panel, x, y, t.min(w), h, argb);
    fill_rect_argb(
        panel,
        x.saturating_add(w.saturating_sub(t)),
        y,
        t.min(w),
        h,
        argb,
    );
}

/// Draws ASCII HUD text into an alpha-keyed [`Panel`] (`0xAARRGGBB`), clipping at
/// `max_cols` characters (adding `...` when truncated).
pub fn draw_text_argb(
    panel: &mut Panel,
    text: &str,
    x: u32,
    y: u32,
    scale: u32,
    max_cols: usize,
    argb: u32,
) {
    if panel.width == 0 || panel.height == 0 || max_cols == 0 || text.is_empty() {
        return;
    }
    if x >= panel.width || y >= panel.height {
        return;
    }
    let s = scale.max(1);
    let stride = panel.width as usize;
    let height = (panel.pixels.len() / stride).min(panel.height as usize) as u32;
    let advance = CELL.0 * s;

    // Fast zero-allocation streaming truncation matching display-column width.
    let truncated = if text.is_ascii() {
        text.len() > max_cols
    } else {
        str_display_cols(text) > max_cols
    };
    let keep = if truncated {
        max_cols.saturating_sub(3)
    } else {
        max_cols
    };
    let mut cx = x;
    if text.is_ascii() {
        for &b in text.as_bytes().iter().take(keep) {
            if cx >= panel.width {
                return;
            }
            let lower = b.to_ascii_lowercase() as usize;
            if let Some(ref glyph) = ASCII_GLYPHS[lower] {
                blit_glyph_raw(
                    &mut panel.pixels,
                    panel.width,
                    height,
                    cx,
                    y,
                    s,
                    glyph,
                    argb,
                );
            }
            cx = cx.saturating_add(advance);
        }
    } else {
        let mut used_cols = 0usize;
        for c in text.chars() {
            let cols = char_display_cols(c);
            if used_cols + cols > keep {
                break;
            }
            if cx >= panel.width {
                return;
            }
            if let Some(ref glyph) = lookup_glyph(c) {
                blit_glyph_raw(
                    &mut panel.pixels,
                    panel.width,
                    height,
                    cx,
                    y,
                    s,
                    glyph,
                    argb,
                );
            } else {
                #[cfg(all(feature = "documents", not(target_arch = "wasm32")))]
                if let Some(ui_glyph) = entelechy_documents::rasterize_ui_glyph(c, cols, s) {
                    blit_ui_glyph_argb(
                        &mut panel.pixels,
                        panel.width,
                        height,
                        cx,
                        y,
                        &ui_glyph,
                        argb,
                    );
                }
            }
            cx = cx.saturating_add(advance.saturating_mul(cols as u32));
            used_cols += cols;
        }
    }
    if truncated {
        let dot = ASCII_GLYPHS[b'.' as usize].as_ref();
        if let Some(glyph) = dot {
            for _ in 0..3 {
                if cx >= panel.width {
                    break;
                }
                blit_glyph_raw(
                    &mut panel.pixels,
                    panel.width,
                    height,
                    cx,
                    y,
                    s,
                    glyph,
                    argb,
                );
                cx = cx.saturating_add(advance);
            }
        }
    }
}

/// Composites an alpha-keyed `src` panel (`0xAARRGGBB`) over an alpha-keyed `dst`
/// panel using Porter-Duff `source-over`, preserving straight alpha for the GPU
/// presenter.
pub fn stamp_panel_alpha(dst: &mut Panel, src: &Panel) {
    if dst.width == 0 || dst.height == 0 || src.width == 0 || src.height == 0 {
        return;
    }
    let (ox, oy) = if src.centered {
        (
            dst.width.saturating_sub(src.width) / 2,
            dst.height.saturating_sub(src.height) / 2,
        )
    } else {
        src.origin.unwrap_or((0, 0))
    };
    let w = src.width.min(dst.width.saturating_sub(ox)) as usize;
    let h = src.height.min(dst.height.saturating_sub(oy)) as usize;
    let src_stride = src.width as usize;
    let dst_stride = dst.width as usize;
    let ox_us = ox as usize;
    let oy_us = oy as usize;
    for y in 0..h {
        let src_base = y * src_stride;
        let dst_base = (oy_us + y) * dst_stride + ox_us;
        let src_row = &src.pixels[src_base..src_base + w];
        let dst_row = &mut dst.pixels[dst_base..dst_base + w];
        for (dw_slot, &sw) in dst_row.iter_mut().zip(src_row) {
            let sa = sw >> 24;
            if sa == 0 {
                continue;
            }
            if sa == 255 {
                *dw_slot = sw;
                continue;
            }
            let dw = *dw_slot;
            let da = dw >> 24;
            if da == 0 {
                *dw_slot = sw;
                continue;
            }
            let inv = 255 - sa;
            let da_inv = div255_round(da * inv);
            let out_a = sa + da_inv;
            if out_a == 0 {
                continue;
            }
            let sr = (sw >> 16) & 0xFF;
            let sg = (sw >> 8) & 0xFF;
            let sb = sw & 0xFF;
            let dr = (dw >> 16) & 0xFF;
            let dg = (dw >> 8) & 0xFF;
            let db = dw & 0xFF;
            let half = out_a >> 1;
            let r = (sr * sa + dr * da_inv + half) / out_a;
            let g = (sg * sa + dg * da_inv + half) / out_a;
            let b = (sb * sa + db * da_inv + half) / out_a;
            *dw_slot = (out_a.min(255) << 24) | (r.min(255) << 16) | (g.min(255) << 8) | b.min(255);
        }
    }
}

/// Composites an opaque `src` panel into a fullscreen alpha-keyed `dst` panel
/// (`0xFFRRGGBB` opaque, `0` transparent) at `src`'s origin (or centered).
pub fn stamp_panel_keyed(dst: &mut Panel, src: &Panel) {
    if dst.width == 0 || dst.height == 0 || src.width == 0 || src.height == 0 {
        return;
    }
    let (ox, oy) = if src.centered {
        (
            dst.width.saturating_sub(src.width) / 2,
            dst.height.saturating_sub(src.height) / 2,
        )
    } else {
        src.origin.unwrap_or((0, 0))
    };
    let w = src.width.min(dst.width.saturating_sub(ox)) as usize;
    let h = src.height.min(dst.height.saturating_sub(oy)) as usize;
    let src_stride = src.width as usize;
    let dst_stride = dst.width as usize;
    let ox_us = ox as usize;
    let oy_us = oy as usize;
    for y in 0..h {
        let src_base = y * src_stride;
        let dst_base = (oy_us + y) * dst_stride + ox_us;
        let src_row = &src.pixels[src_base..src_base + w];
        let dst_row = &mut dst.pixels[dst_base..dst_base + w];
        for (dst_px, &src_px) in dst_row.iter_mut().zip(src_row) {
            *dst_px = 0xFF00_0000 | (src_px & 0x00FF_FFFF);
        }
    }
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

/// Smoothed frame times.
#[derive(Debug)]
pub struct Stats {
    last_start: Option<f64>,
    /// Smoothed milliseconds: frame interval; the processor's work on a
    /// frame, its waits left out; its waits for the device; the device's
    /// busy time on one by its own clock (`None` without one); presenting
    /// (including vsync).
    interval: f64,
    cpu: f64,
    wait: f64,
    gpu: Option<f64>,
    present: f64,
    /// Each node's device milliseconds, and those between nodes, as
    /// shown: averaged over the last [`SHOWN_EVERY`] clocked frames told
    /// ([`Stats::told`]) and held until the next as many.
    nodes: Vec<(String, f64)>,
    between: f64,
    /// What the clocked frames told since the last shown add up to, and
    /// how many they are.
    summed: Vec<(String, f64)>,
    summed_between: f64,
    summed_frames: u32,
    /// Each node's waits for the device a frame, as shown: averaged over
    /// the last [`SHOWN_EVERY`] frames ([`Stats::waited`]), and the waits
    /// at the frame's end besides; then what those frames add up to.
    waits: Vec<(String, f64)>,
    wait_after: f64,
    summed_waits: Vec<(String, f64)>,
    summed_wait_after: f64,
    summed_wait_frames: u32,
    /// The latest clocked frame told.
    told: Option<u64>,
    /// The latest frame's start, and the lines shown since `held_at`:
    /// numbers that change every frame cannot be read, so the lines are
    /// made again [`HELD_FOR`] seconds apart.
    now: f64,
    held: Vec<String>,
    held_at: f64,
    /// The most columns a shown line has taken: the panel is never
    /// narrower, so it does not twitch as a line comes and goes.
    widest: usize,
}

/// Seconds the shown lines are held before they are made again.
pub const HELD_FOR: f64 = 0.25;

/// Groups laid left to right, ` | ` between them, a line taking as many
/// as fit in `columns`; a group is never broken.
pub fn flow(groups: &[String], columns: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for group in groups.iter().filter(|g| !g.is_empty()) {
        match lines.last_mut() {
            Some(line) if line.chars().count() + 3 + group.chars().count() <= columns => {
                line.push_str(" | ");
                line.push_str(group);
            }
            _ => lines.push(group.clone()),
        }
    }
    lines
}

/// The clocked frames each shown line of nodes averages, about half a
/// second: a line that changes every frame cannot be read.
const SHOWN_EVERY: u32 = 30;

impl Default for Stats {
    fn default() -> Self {
        Self {
            last_start: None,
            interval: 0.0,
            cpu: 0.0,
            wait: 0.0,
            gpu: None,
            present: 0.0,
            nodes: Vec::new(),
            between: 0.0,
            summed: Vec::new(),
            summed_between: 0.0,
            summed_frames: 0,
            waits: Vec::new(),
            wait_after: 0.0,
            summed_waits: Vec::new(),
            summed_wait_after: 0.0,
            summed_wait_frames: 0,
            told: None,
            now: 0.0,
            held: Vec::new(),
            held_at: f64::NEG_INFINITY,
            widest: 0,
        }
    }
}

/// An exponential moving average, weight 0.1 per sample.
fn smooth(average: &mut f64, sample: Duration) {
    let millis = sample.as_secs_f64() * 1000.0;
    *average = if *average == 0.0 {
        millis
    } else {
        *average * 0.9 + millis * 0.1
    };
}

/// Per-frame execution, resolution, budget, and offload telemetry captured
/// alongside [`Stats`] when F10 / Inspector `DEBUG` telemetry is active.
#[derive(Clone, Debug, Default)]
pub struct FrameTelemetry {
    /// Scene simulation clock in seconds (`context.time`, pauses on `F8`, steps on `F7`/`F9`).
    pub scene_time_s: f64,
    /// Monotonic evaluated frame / tick counter (`session.eval_frames`).
    pub frame_count: u64,
    /// Scene viewport dimensions `(width, height)` passed to `window()` in physical pixels.
    pub window_size: (u32, u32),
    /// Window DPI scale factor (`1`, `2`, ...).
    pub window_scale: u32,
    /// Rendered output (or previewed node) image dimensions `(width, height)`.
    pub output_size: (u32, u32),
    /// Nodes actually evaluated this frame.
    pub ran_nodes: usize,
    /// Nodes reused from cache this frame.
    pub reused_nodes: usize,
    /// Nodes absorbed by kernel fusion this frame.
    pub fused_nodes: usize,
    /// Pending asynchronous GPU/compute nodes.
    pub async_pending: usize,
    /// Fields evicted to stay inside Host memory budget this frame.
    pub let_go: usize,
    /// Number of nodes routed off the primary backend (e.g. GPU -> CPU).
    pub routed_count: usize,
    /// Name of the offloaded backend when `routed_count > 0`.
    pub routed_backend: String,
    /// Total upload + download transfer bytes for routed nodes this frame.
    pub routed_bytes: u64,
    /// Host pool bytes currently in use (`used_words * 4`).
    pub mem_used_bytes: u64,
    /// Configured Host pool budget in bytes (`budget_words * 4`).
    pub mem_budget_bytes: u64,
    /// Total GPU-to-CPU picture readbacks (`0` on zero-copy device presentation).
    pub downloads: u64,
    /// Short presentation path description (`presented on the device`, `downloaded and blitted`, ...).
    pub present_path: String,
    /// Opened hardware audio device description, when sound output is active.
    pub sound_desc: Option<String>,
}

/// Structured snapshot of [`Stats`] for the native Studio Inspector `DEBUG` tab.
#[derive(Clone, Debug, Default)]
pub struct StatsSnapshot {
    /// Smoothed frame-to-frame interval in milliseconds.
    pub interval_ms: f64,
    /// Instantaneous FPS derived from `interval_ms`.
    pub fps: f64,
    /// Smoothed CPU evaluation time (excluding device waits) in milliseconds.
    pub cpu_ms: f64,
    /// Smoothed CPU-side wait for the device in milliseconds.
    pub wait_ms: f64,
    /// Smoothed GPU busy time from hardware timestamps, when clocked.
    pub gpu_ms: Option<f64>,
    /// Smoothed presentation + vsync time in milliseconds.
    pub present_ms: f64,
    /// Average time spent on the device between nodes in milliseconds.
    pub between_ms: f64,
    /// Busiest GPU nodes sorted descending by average milliseconds.
    pub busiest_nodes: Vec<(String, f64)>,
    /// Nodes that waited longest for the device, sorted descending.
    pub wait_nodes: Vec<(String, f64)>,
    /// Wait time at the end of the frame not attributable to a single node.
    pub wait_after_ms: f64,
    /// Per-frame clock/tick, resolution, scheduler, offload, budget, and audio telemetry.
    pub frame: FrameTelemetry,
}

impl Stats {
    /// Returns a structured telemetry snapshot for visual debugging panels.
    pub fn snapshot(&self) -> StatsSnapshot {
        let mut busiest_nodes = self.nodes.clone();
        busiest_nodes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut wait_nodes = self.waits.clone();
        wait_nodes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let fps = if self.interval > 0.01 {
            1000.0 / self.interval
        } else {
            0.0
        };
        StatsSnapshot {
            interval_ms: self.interval,
            fps,
            cpu_ms: self.cpu,
            wait_ms: self.wait,
            gpu_ms: self.gpu,
            present_ms: self.present,
            between_ms: self.between,
            busiest_nodes,
            wait_nodes,
            wait_after_ms: self.wait_after,
            frame: FrameTelemetry::default(),
        }
    }

    /// Marks a frame's start; the time since the last one is its interval.
    pub fn begin(&mut self, now: f64) {
        self.now = now;
        if let Some(last) = self.last_start.replace(now) {
            smooth(
                &mut self.interval,
                Duration::from_secs_f64((now - last).max(0.0)),
            );
        }
    }

    /// Records a frame's processor time and the device's busy time on the
    /// latest frame it has done.
    pub fn record(&mut self, cpu: Duration, gpu: Option<Duration>) {
        smooth(&mut self.cpu, cpu);
        match gpu {
            Some(gpu) => smooth(self.gpu.get_or_insert(0.0), gpu),
            None => self.gpu = None,
        }
    }

    /// Records how long a frame's thread waited for the device in all, and
    /// which nodes waited ([`entelechy_graph::Report::waits`]); what no
    /// node waited is the frame's end. Shown as [`Stats::told`] shows.
    pub fn waited(&mut self, total: Duration, by: &[(entelechy_graph::NodeId, Duration)]) {
        smooth(&mut self.wait, total);
        let mut nodes = 0.0;
        for (node, spent) in by {
            let name = node.to_string();
            let millis = spent.as_secs_f64() * 1000.0;
            nodes += millis;
            match self.summed_waits.iter_mut().find(|(n, _)| *n == name) {
                Some((_, sum)) => *sum += millis,
                None => self.summed_waits.push((name, millis)),
            }
        }
        self.summed_wait_after += (total.as_secs_f64() * 1000.0 - nodes).max(0.0);
        self.summed_wait_frames += 1;
        if self.summed_wait_frames >= SHOWN_EVERY {
            let frames = f64::from(self.summed_wait_frames);
            self.waits = std::mem::take(&mut self.summed_waits)
                .into_iter()
                .map(|(name, sum)| (name, sum / frames))
                .filter(|(_, average)| *average >= 0.005)
                .collect();
            self.wait_after = self.summed_wait_after / frames;
            self.summed_wait_after = 0.0;
            self.summed_wait_frames = 0;
        }
    }

    /// The nodes that kept the frame's thread waiting longest for the
    /// device, `most` of them, then the waits at the frame's end; the
    /// first headed `waited for the device:`. None while nothing waits.
    pub fn waiting(&self, most: usize) -> Vec<String> {
        if self.waits.is_empty() && self.wait_after < 0.005 {
            return Vec::new();
        }
        let mut nodes = self.waits.clone();
        nodes.sort_by(|a, b| b.1.total_cmp(&a.1));
        nodes.truncate(most);
        let mut said: Vec<String> = nodes
            .iter()
            .map(|(name, ms)| format!("{name} {ms:>6.2}"))
            .collect();
        said.push(format!("frame's end {:>6.2}", self.wait_after));
        said[0] = format!("waited for the device: {}", said[0]);
        said
    }

    /// Records a clocked frame's device time node by node, once a frame:
    /// a node not in it is taken as idle. The first frame is shown at
    /// once, then each [`SHOWN_EVERY`] frames' average.
    pub fn told(&mut self, times: &crate::DeviceTimes) {
        if self.told == Some(times.frame) {
            return;
        }
        let first = self.told.is_none();
        self.told = Some(times.frame);
        for (node, busy) in &times.nodes {
            let name = node.to_string();
            let millis = busy.as_secs_f64() * 1000.0;
            match self.summed.iter_mut().find(|(n, _)| *n == name) {
                Some((_, sum)) => *sum += millis,
                None => self.summed.push((name, millis)),
            }
        }
        self.summed_between += times.between.as_secs_f64() * 1000.0;
        self.summed_frames += 1;
        if first || self.summed_frames >= SHOWN_EVERY {
            let frames = f64::from(self.summed_frames);
            self.nodes = std::mem::take(&mut self.summed)
                .into_iter()
                .map(|(name, sum)| (name, sum / frames))
                .filter(|(_, average)| *average >= 0.005)
                .collect();
            self.between = self.summed_between / frames;
            self.summed_between = 0.0;
            self.summed_frames = 0;
        }
    }

    /// The nodes that kept the device busiest, `most` of them, each
    /// `name ms` with its milliseconds in a fixed width, then what ran
    /// between nodes; the first headed `gpu by node:`.
    pub fn busiest(&self, most: usize) -> Vec<String> {
        if self.told.is_none() {
            return Vec::new();
        }
        let mut nodes = self.nodes.clone();
        nodes.sort_by(|a, b| b.1.total_cmp(&a.1));
        nodes.truncate(most);
        let mut said: Vec<String> = nodes
            .iter()
            .map(|(name, ms)| format!("{name} {ms:>6.2}"))
            .collect();
        match said.first_mut() {
            Some(first) => *first = format!("gpu by node: {first}"),
            None => said.push("gpu by node:".into()),
        }
        said.push(format!("between nodes {:>6.2}", self.between));
        said
    }

    /// `make`'s lines, made again only [`HELD_FOR`] seconds after the
    /// last were.
    pub fn held(&mut self, make: impl FnOnce(&Self) -> Vec<String>) -> Vec<String> {
        if self.held.is_empty() || self.now - self.held_at >= HELD_FOR || self.now < self.held_at {
            self.held = make(self);
            self.held_at = self.now;
            let longest = self
                .held
                .iter()
                .map(|l| l.chars().count())
                .max()
                .unwrap_or(0);
            self.widest = self.widest.max(longest);
        }
        self.held.clone()
    }

    /// The most columns a shown line has taken.
    pub fn widest(&self) -> usize {
        self.widest
    }

    /// Records this frame's presenting time.
    pub fn presented(&mut self, present: Duration) {
        smooth(&mut self.present, present);
    }

    /// The smoothed times, each number in a fixed width.
    pub fn times(&self) -> String {
        let fps = if self.interval > 0.0 {
            1000.0 / self.interval
        } else {
            0.0
        };
        let gpu = match self.gpu {
            Some(gpu) => format!("gpu {gpu:>6.2} ms | "),
            None => String::new(),
        };
        // A backend with a device of its own may be waited for.
        let wait = if self.gpu.is_some() || self.wait > 0.0 {
            format!("wait {:>6.2} ms | ", self.wait)
        } else {
            String::new()
        };
        format!(
            "frame {:>6.1} ms ({fps:>3.0} fps) | cpu {:>6.2} ms | {wait}{gpu}present {:>6.2} ms",
            self.interval, self.cpu, self.present
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panel_draws_glyphs_in_cells_and_stamps_clipped() {
        let one = panel("1", 1);
        assert_eq!((one.width, one.height), (7, 9));
        // The `1`'s stem: column 3 of the glyph, rows 1 to 7 of the line.
        assert_eq!(one.pixels[(2 * 7 + 1 + 2) as usize], INK);
        assert_eq!(one.pixels[0], PAPER, "a row of space above");
        let big = panel("Ab", 2);
        assert_eq!((big.width, big.height), (26, 18));
        assert_eq!(
            big.pixels,
            panel("ab", 2).pixels,
            "uppercase draws as lowercase"
        );
        let mut frame = vec![0x00FF_FFFF; 4 * 4];
        stamp(&one, &mut frame, 4, 4);
        assert_eq!(frame[0], PAPER);
        assert_eq!(frame[3 * 4 + 1], PAPER);
        assert_eq!(frame[3 * 4 + 3], INK, "the stem, clipped to the frame");
        let mut stats = Stats::default();
        stats.begin(0.0);
        stats.record(Duration::from_millis(2), None);
        stats.presented(Duration::from_micros(500));
        assert_eq!(
            stats.times(),
            "frame    0.0 ms (  0 fps) | cpu   2.00 ms | present   0.50 ms",
            "a backend with no device has no time of its own"
        );
        // A device with a clock reports its busy time apart from presenting.
        let mut stats = Stats::default();
        stats.begin(0.0);
        stats.record(Duration::from_millis(2), Some(Duration::from_micros(1450)));
        stats.presented(Duration::from_micros(500));
        assert_eq!(
            stats.times(),
            "frame    0.0 ms (  0 fps) | cpu   2.00 ms | wait   0.00 ms | gpu   1.45 ms | present   0.50 ms"
        );
        // Groups flow left to right, as many to a line as fit, none broken.
        let groups = ["aaaa", "bbbb", "cc", "", "dddddd"].map(String::from);
        assert_eq!(flow(&groups, 11), vec!["aaaa | bbbb", "cc | dddddd"]);
        assert_eq!(flow(&groups, 100), vec!["aaaa | bbbb | cc | dddddd"]);
        assert_eq!(flow(&groups, 3), vec!["aaaa", "bbbb", "cc", "dddddd"]);
        // Lines are held a quarter of a second; the panel never narrows.
        let mut made = 0;
        for (now, want) in [(0.0, 1), (0.1, 1), (0.2, 1), (0.3, 2), (0.4, 2), (0.6, 3)] {
            stats.begin(now);
            stats.held(|_| {
                made += 1;
                vec![format!("{made}")]
            });
            assert_eq!(made, want, "at {now}");
        }
        assert_eq!(stats.widest(), 1);
    }

    #[test]
    fn the_waits_name_their_nodes_and_the_frames_end_averaged() {
        let mut stats = Stats::default();
        assert!(stats.waiting(8).is_empty(), "nothing said before a wait");
        let faces = entelechy_graph::NodeId("faces".into());
        for _ in 0..SHOWN_EVERY {
            stats.waited(
                Duration::from_millis(4),
                &[(faces.clone(), Duration::from_millis(3))],
            );
        }
        assert_eq!(
            stats.waiting(8),
            vec![
                "waited for the device: faces   3.00".to_owned(),
                "frame's end   1.00".to_owned()
            ],
            "what no node waited is the frame's end"
        );
        stats.record(Duration::from_millis(2), None);
        assert_eq!(
            stats.times(),
            "frame    0.0 ms (  0 fps) | cpu   2.00 ms | wait   4.00 ms | present   0.00 ms"
        );
    }

    #[test]
    fn the_busiest_nodes_follow_the_line_averaged_and_held_half_a_second() {
        let id = |n: &str| entelechy_graph::NodeId(n.to_owned().into());
        let ms = Duration::from_millis;
        let mut stats = Stats::default();
        assert!(stats.busiest(3).is_empty(), "nothing told, nothing said");
        stats.told(&crate::DeviceTimes {
            frame: 1,
            busy: ms(7),
            nodes: vec![
                (id("look"), ms(4)),
                (id("raster.drawn"), ms(2)),
                (id("hud_top"), ms(1)),
            ],
            between: Duration::ZERO,
        });
        assert_eq!(
            stats.busiest(3),
            [
                "gpu by node: look   4.00",
                "raster.drawn   2.00",
                "hud_top   1.00",
                "between nodes   0.00"
            ]
            .map(String::from)
        );
        // The same frame told again changes nothing; later ones are held
        // until as many as a shown line averages are told, a frame without
        // a node counting it idle.
        stats.told(&crate::DeviceTimes {
            frame: 1,
            busy: ms(7),
            nodes: Vec::new(),
            between: Duration::ZERO,
        });
        assert!(stats.busiest(1)[0].ends_with("4.00"));
        for frame in 2..2 + u64::from(SHOWN_EVERY) {
            let look = if frame % 2 == 0 { ms(1) } else { ms(3) };
            stats.told(&crate::DeviceTimes {
                frame,
                busy: ms(4),
                nodes: vec![(id("look"), look), (id("raster.drawn"), ms(2))],
                between: Duration::ZERO,
            });
            if frame < 1 + u64::from(SHOWN_EVERY) {
                assert!(stats.busiest(1)[0].ends_with("4.00"), "held");
            }
        }
        assert!(stats.busiest(2)[0].ends_with("2.00"));
        // Lines stack, each as wide as the longest, or as asked.
        let two = lines(&["1".to_string(), "_".to_string()], 1);
        assert_eq!((two.width, two.height), (7, 18));
        assert_eq!(lines_at_least(&["1".to_string()], 1, 5).width, 31);
        assert_eq!(
            two.pixels[(16 * 7 + 1) as usize],
            INK,
            "the underscore, on the second line's last row"
        );
    }

    #[test]
    fn draw_stroke_keyed_renders_anti_aliased_ink_and_badge_inside_clip() {
        let mut panel = Panel {
            width: 120,
            height: 80,
            pixels: vec![0u32; 120 * 80],
            centered: false,
            origin: Some((0, 0)),
        };
        let clip = crate::play::Placement {
            x: 10,
            y: 10,
            width: 100,
            height: 60,
        };
        draw_stroke_keyed(
            &mut panel,
            &[(20.0, 40.0), (90.0, 40.0)],
            false,
            0x00FF_3B30,
            1,
            Some(1),
            Some(clip),
        );
        // Center of line should have solid crimson core ink.
        assert_eq!(panel.pixels[40 * 120 + 55], 0xFFFF_3B30);
        // Outside the clip rectangle must remain completely transparent.
        assert_eq!(panel.pixels[40 * 120 + 5], 0);
        assert_eq!(panel.pixels[5 * 120 + 55], 0);
        // Software-blit alpha compositing blends smoothly onto a background frame.
        let mut frame = vec![0x0020_2020u32; 120 * 80];
        stamp_keyed(&panel, &mut frame, 120, 80);
        assert_eq!(frame[40 * 120 + 55], 0x00FF_3B30);
        assert_eq!(frame[5 * 120 + 55], 0x0020_2020);

        let pill = pen_status_pill("crimson", 0x00FF_3B30, 2, 640, 360, 1);
        assert!(pill.width > 0 && pill.height > 0);
        assert!(pill.origin.unwrap().0 + pill.width <= 640);

        // AI reticle label pill renders cleanly beside reticle and respects clip.
        let mut label_panel = Panel {
            width: 320,
            height: 180,
            pixels: vec![0u32; 320 * 180],
            centered: false,
            origin: Some((0, 0)),
        };
        draw_mark_label_keyed(
            &mut label_panel,
            100.0,
            90.0,
            18.0,
            1.0,
            "Brick House #2",
            1,
            None,
        );
        assert!(
            label_panel
                .pixels
                .iter()
                .any(|&p| (p & 0x00FF_FFFF) == 0x00FF_B000),
            "Solar-Gold label border should be drawn"
        );
        assert!(
            label_panel
                .pixels
                .iter()
                .any(|&p| (p & 0x00FF_FFFF) == 0x00FF_F4D6),
            "Ivory label glyphs should be drawn"
        );
    }

    #[test]
    fn wide_cjk_display_columns_and_text_render_cleanly() {
        assert_eq!(char_display_cols('a'), 1);
        assert_eq!(char_display_cols('·'), 1);
        assert_eq!(char_display_cols('火'), 2);
        assert_eq!(char_display_cols('，'), 2);
        assert_eq!(str_display_cols("@agent 你好"), 11);

        let mut panel = Panel {
            width: 240,
            height: 36,
            pixels: vec![0xFF10_1218; 240 * 36],
            centered: false,
            origin: Some((0, 0)),
        };
        draw_text_argb(&mut panel, "@agent 你好火焰", 6, 8, 2, 20, 0xFFFF_F4D6);
        let lit = panel.pixels.iter().filter(|&&p| p != 0xFF10_1218).count();
        assert!(lit > 40, "expected ASCII + CJK text pixels, got {lit}");

        #[cfg(all(feature = "documents", not(target_arch = "wasm32")))]
        if entelechy_documents::rasterize_ui_glyph('火', 2, 2).is_some() {
            let mut cjk_only = Panel {
                width: 120,
                height: 36,
                pixels: vec![0xFF10_1218; 120 * 36],
                centered: false,
                origin: Some((0, 0)),
            };
            draw_text_argb(&mut cjk_only, "火焰魔法", 6, 8, 2, 20, 0xFFFF_F4D6);
            let cjk_lit = cjk_only
                .pixels
                .iter()
                .filter(|&&p| p != 0xFF10_1218)
                .count();
            assert!(
                cjk_lit > 80,
                "expected crisp CJK-only pixels from system font, got {cjk_lit}"
            );
        }
    }
}
