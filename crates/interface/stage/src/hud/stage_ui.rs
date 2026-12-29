//! Boot/loading stage cards, attention label pill, and multiverse tile overlays.

use super::{CELL, Panel, WORDMARK_GLYPHS, draw_at, fill_rect, truncate_chars};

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
    pub cell: crate::Placement,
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

    Panel {
        width,
        height,
        pixels,
        centered: false,
        origin: Some((0, 0)),
    }
}
