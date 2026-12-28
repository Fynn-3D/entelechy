//! Matching-bracket scanner and hardware-independent syntax-highlighted panel
//! rendering for [CodeEditor].

use super::*;

impl CodeEditor {
    /// Zero-allocation matching `()` / `{}` / `[]` scanner skipping strings and
    /// `//` line comments (and ignoring brackets that start inside strings or comments).
    pub(in crate::inspector) fn matching_bracket(&self) -> Option<BracketPair> {
        if !self.syntax_mode.supports_brackets() {
            return None;
        }
        let probe = |line: usize, col: usize| -> Option<char> {
            let src = self.lines.get(line)?;
            let ch = src.chars().nth(col)?;
            if !matches!(ch, '(' | ')' | '{' | '}' | '[' | ']') {
                return None;
            }
            (!pos_in_string_or_comment(src, col)).then_some(ch)
        };
        let (start_pos, ch) = if let Some(c) = probe(self.cursor_line, self.cursor_col) {
            ((self.cursor_line, self.cursor_col), c)
        } else if self.cursor_col > 0
            && let Some(c) = probe(self.cursor_line, self.cursor_col - 1)
        {
            ((self.cursor_line, self.cursor_col - 1), c)
        } else {
            return None;
        };

        let (open_ch, close_ch, forward) = match ch {
            '(' => ('(', ')', true),
            '[' => ('[', ']', true),
            '{' => ('{', '}', true),
            ')' => ('(', ')', false),
            ']' => ('[', ']', false),
            '}' => ('{', '}', false),
            _ => return None,
        };

        if forward {
            let mut depth = 0i32;
            let end_line = (start_pos.0 + BRACKET_SCAN_MAX_LINES).min(self.lines.len());
            for l in start_pos.0..end_line {
                let src = &self.lines[l];
                let c_start = if l == start_pos.0 { start_pos.1 } else { 0 };
                let mut in_str = false;
                let mut esc = false;
                let mut prev_slash = false;
                for (c_idx, c) in src.chars().enumerate() {
                    if in_str {
                        if esc {
                            esc = false;
                        } else if c == '\\' {
                            esc = true;
                        } else if c == '"' {
                            in_str = false;
                        }
                        prev_slash = false;
                        continue;
                    }
                    if c == '/' && prev_slash {
                        break;
                    }
                    prev_slash = c == '/';
                    if c == '"' {
                        in_str = true;
                        continue;
                    }
                    if c_idx < c_start {
                        continue;
                    }
                    if c == open_ch {
                        depth += 1;
                    } else if c == close_ch {
                        depth -= 1;
                        if depth == 0 {
                            return Some((start_pos, (l, c_idx)));
                        }
                    }
                }
            }
        } else {
            let mut depth = 0i32;
            let min_line = start_pos.0.saturating_sub(BRACKET_SCAN_MAX_LINES);
            for l in (min_line..=start_pos.0).rev() {
                let src = &self.lines[l];
                let limit_col = if l == start_pos.0 {
                    Some(start_pos.1)
                } else {
                    None
                };
                // Single zero-alloc left-to-right pass finds code prefix end,
                // then counts only unquoted brackets up to `limit_col`.
                let mut line_delta = 0i32;
                let mut in_str = false;
                let mut esc = false;
                let mut prev_slash = false;
                let mut code_end_col = 0usize;
                for (c_idx, c) in src.chars().enumerate() {
                    if limit_col.is_some_and(|lim| c_idx > lim) {
                        break;
                    }
                    if in_str {
                        if esc {
                            esc = false;
                        } else if c == '\\' {
                            esc = true;
                        } else if c == '"' {
                            in_str = false;
                        }
                        prev_slash = false;
                        code_end_col = c_idx + 1;
                        continue;
                    }
                    if c == '/' && prev_slash {
                        code_end_col = c_idx.saturating_sub(1);
                        break;
                    }
                    prev_slash = c == '/';
                    code_end_col = c_idx + 1;
                    if c == '"' {
                        in_str = true;
                        continue;
                    }
                    if c == close_ch {
                        line_delta += 1;
                    } else if c == open_ch {
                        line_delta -= 1;
                    }
                }
                // Exact zero-allocation right-to-left match via prefix sums:
                // Let `prefix_delta` be net (+close, -open) strictly before `c_idx`.
                // After consuming `open_ch` at `c_idx` while scanning right-to-left,
                // remaining depth is `depth + line_delta - prefix_delta`. Since depth
                // changes by +-1 per bracket, the rightmost column where this equals 0
                // is mathematically guaranteed to be the first right-to-left match.
                let mut prefix_delta = 0i32;
                let mut match_col: Option<usize> = None;
                let mut in_s = false;
                let mut es = false;
                for (c_idx, c) in src.chars().enumerate().take(code_end_col) {
                    if in_s {
                        if es {
                            es = false;
                        } else if c == '\\' {
                            es = true;
                        } else if c == '"' {
                            in_s = false;
                        }
                        continue;
                    }
                    if c == '"' {
                        in_s = true;
                        continue;
                    }
                    if c == close_ch {
                        prefix_delta += 1;
                    } else if c == open_ch {
                        if depth + line_delta - prefix_delta == 0 {
                            match_col = Some(c_idx);
                        }
                        prefix_delta -= 1;
                    }
                }
                if let Some(mc) = match_col {
                    return Some(((l, mc), start_pos));
                }
                depth += line_delta;
            }
        }
        None
    }

    /// Renders the frosted multiline live code editor viewport with per-token
    /// syntax highlighting, selection, zero-alloc cached search highlights,
    /// matching brackets, indent guides, diff gutter, error column underline,
    /// and diagnostic ribbon. Returns `(search_total, search_current)`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::inspector) fn render(
        &mut self,
        panel: &mut hud::Panel,
        ox: u32,
        oy: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        s: u32,
        pal: &ThemePalette,
        search_query_lower: &str,
        search_match_idx: usize,
        focus_range: Option<(usize, usize)>,
    ) -> (usize, usize) {
        if w < 32 * s || h < 20 * s {
            self.view_metrics = None;
            return (0, 0);
        }
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let line_h = 10 * s;
        let ribbon_h = if self.error_msg.is_some() || self.status_ok.is_some() {
            13 * s
        } else {
            0
        };
        let code_h = h.saturating_sub(ribbon_h);

        // Frosted dark glass code surface + subtle left active-editor accent seam.
        blend_rect_argb(panel, x, y, w, code_h, scale_alpha(pal.card_bg, 3, 5));
        draw_tapered_v(panel, x, y, 2 * s, code_h, pal.accent);

        let total_lines = self.lines.len().max(1);
        let digits = total_lines.to_string().len().max(2);
        let sb_reserve = 8 * s;
        let gutter_w = ((digits as u32) * char_w + 10 * s).min(w / 3);
        let text_x = x + gutter_w + 4 * s;
        let text_y = y + 3 * s;
        let text_w = w.saturating_sub(gutter_w + 6 * s + sb_reserve);
        let text_right = text_x.saturating_add(text_w);
        let visible_cols = (text_w / char_w).max(1) as usize;
        let visible_rows = (code_h.saturating_sub(6 * s) / line_h).max(1) as usize;

        if self.follow_cursor {
            self.ensure_cursor_visible(visible_rows, visible_cols);
            self.follow_cursor = false;
        } else {
            let max_scroll = self.lines.len().saturating_sub(visible_rows);
            if self.scroll_y > max_scroll {
                self.scroll_y = max_scroll;
            }
        }

        let ribbon_rect = (ribbon_h > 0).then_some(Rect {
            x: ox + x,
            y: oy + y + code_h,
            w,
            h: ribbon_h,
        });
        let sb_x = x + w.saturating_sub(6 * s);
        self.view_metrics = Some(EditorViewMetrics {
            ox,
            oy,
            text_x,
            text_y,
            line_h,
            char_w,
            visible_rows,
            visible_cols,
            ribbon_rect,
            scrollbar_x: sb_x,
            scrollbar_y: text_y,
            scrollbar_h: code_h.saturating_sub(6 * s),
        });

        // Subtle tapered gutter separator matching read-only `code_view.rs`.
        let rule_x = x + gutter_w + s;
        draw_tapered_v(
            panel,
            rule_x,
            y + 3 * s,
            s,
            code_h.saturating_sub(6 * s),
            scale_alpha(pal.muted, 1, 4),
        );

        let sel = self.selection_range();
        let bracket_pair = self.matching_bracket_cached();
        self.ensure_diff_fresh();
        if !search_query_lower.is_empty() {
            let _ = self.cached_matches(search_query_lower);
        }
        let search_matches: &[(usize, usize, usize)] = if !search_query_lower.is_empty() {
            self.search_cache
                .as_ref()
                .map_or(&[], |(_, _, v)| v.as_slice())
        } else {
            &[]
        };
        let (search_total, search_cur, active_match) = if !search_matches.is_empty() {
            let idx = search_match_idx % search_matches.len();
            (search_matches.len(), idx + 1, Some(search_matches[idx]))
        } else {
            (0, 0, None)
        };
        let row_fill_w = w.saturating_sub(2 * s + sb_reserve);
        let end = (self.scroll_y + visible_rows).min(self.lines.len());
        let mut match_cursor = search_matches.partition_point(|&(ml, _, _)| ml < self.scroll_y);

        for (vi, line_idx) in (self.scroll_y..end).enumerate() {
            let ry = text_y + vi as u32 * line_h;
            let is_cur = line_idx == self.cursor_line;
            let is_err = self.error_line == Some(line_idx + 1);
            let is_mod = self.diff_modified.get(line_idx).copied().unwrap_or(false);

            if is_err {
                blend_rect_argb(
                    panel,
                    x + 2 * s,
                    ry.saturating_sub(s),
                    row_fill_w,
                    line_h,
                    scale_alpha(pal.err, 1, 4),
                );
            } else if is_cur {
                blend_rect_argb(
                    panel,
                    x + 2 * s,
                    ry.saturating_sub(s),
                    row_fill_w,
                    line_h,
                    scale_alpha(pal.row_hover_bg, 3, 5),
                );
            }

            // Live gutter diff marker (emerald bar = modified/added vs live document).
            if is_mod {
                blend_rect_argb(
                    panel,
                    x + 3 * s,
                    ry.saturating_sub(s),
                    (2 * s).max(1),
                    line_h.saturating_sub(s),
                    pal.ok,
                );
            }

            // Calm active-kernel focus range bar along the gutter rule (Option C in GRAPH [kernel]).
            if let Some((f_start, f_end)) = focus_range
                && line_idx >= f_start
                && line_idx <= f_end
            {
                blend_rect_argb(
                    panel,
                    rule_x,
                    ry.saturating_sub(s),
                    (2 * s).max(1),
                    line_h,
                    scale_alpha(pal.accent, 3, 5),
                );
            }

            let ln_str = format!("{:>width$}", line_idx + 1, width = digits);
            let ln_col = if is_err {
                pal.err
            } else if is_cur {
                pal.accent
            } else {
                pal.muted
            };
            hud::draw_text_argb(panel, &ln_str, x + 6 * s, ry, s, digits, ln_col);

            let line = &self.lines[line_idx];

            // Subtle 4-space vertical indentation hairlines (code & JSON).
            if self.syntax_mode.supports_indent_guides() {
                let indent_cols: usize = line
                    .chars()
                    .take_while(|c| *c == ' ' || *c == '\t')
                    .map(char_display_cols)
                    .sum();
                let mut guide = 4usize;
                while guide < indent_cols {
                    if guide >= self.scroll_x && guide < self.scroll_x + visible_cols {
                        let gx = text_x + (guide - self.scroll_x) as u32 * char_w;
                        if gx < text_right {
                            blend_rect_argb(
                                panel,
                                gx,
                                ry.saturating_sub(s),
                                s.max(1),
                                line_h,
                                scale_alpha(pal.muted, 1, 6),
                            );
                        }
                    }
                    guide += 4;
                }
            }

            // Active selection highlight rectangle on this line.
            if let Some(((sl, sc), (el, ec))) = sel
                && line_idx >= sl
                && line_idx <= el
            {
                let start_c = if line_idx == sl { sc } else { 0 };
                let end_c = if line_idx == el {
                    ec
                } else {
                    line.chars().count()
                };
                let d0 = prefix_display_cols(line, start_c);
                let mut d1 = prefix_display_cols(line, end_c);
                if line_idx < el {
                    // Show visible trailing-newline stub on wrapped multi-line selections.
                    d1 += 1;
                }
                let vis0 = d0.max(self.scroll_x);
                let vis1 = d1.min(self.scroll_x + visible_cols);
                if vis1 > vis0 {
                    let sx = text_x + (vis0 - self.scroll_x) as u32 * char_w;
                    let sw = ((vis1 - vis0) as u32 * char_w).min(text_right.saturating_sub(sx));
                    if sw > 0 {
                        blend_rect_argb(
                            panel,
                            sx,
                            ry.saturating_sub(s),
                            sw,
                            line_h,
                            scale_alpha(pal.accent, 2, 5),
                        );
                    }
                }
            }

            // In-editor `Ctrl+F` search match pills on this line (O(log M + visible)).
            while match_cursor < search_matches.len() && search_matches[match_cursor].0 < line_idx {
                match_cursor += 1;
            }
            while match_cursor < search_matches.len() && search_matches[match_cursor].0 == line_idx
            {
                let (ml, mc, mlen) = search_matches[match_cursor];
                match_cursor += 1;
                let d0 = prefix_display_cols(line, mc);
                let d1 = prefix_display_cols(line, mc + mlen);
                let vis0 = d0.max(self.scroll_x);
                let vis1 = d1.min(self.scroll_x + visible_cols);
                if vis1 > vis0 {
                    let is_act = active_match == Some((ml, mc, mlen));
                    let sx = text_x + (vis0 - self.scroll_x) as u32 * char_w;
                    let sw = ((vis1 - vis0) as u32 * char_w).min(text_right.saturating_sub(sx));
                    if sw > 0 {
                        let bg = if is_act {
                            scale_alpha(pal.node_output, 1, 2)
                        } else {
                            scale_alpha(pal.node_output, 1, 4)
                        };
                        blend_rect_argb(panel, sx, ry.saturating_sub(s), sw, line_h, bg);
                    }
                }
            }

            // Matching bracket highlight glow.
            if let Some((b0, b1)) = bracket_pair {
                for (bl, bc) in [b0, b1] {
                    if bl == line_idx {
                        let d = prefix_display_cols(line, bc);
                        if d >= self.scroll_x && d < self.scroll_x + visible_cols {
                            let bx = text_x + (d - self.scroll_x) as u32 * char_w;
                            let bw = char_w.min(text_right.saturating_sub(bx));
                            if bw > 0 {
                                blend_rect_argb(
                                    panel,
                                    bx,
                                    ry.saturating_sub(s),
                                    bw,
                                    line_h,
                                    scale_alpha(pal.secondary, 1, 3),
                                );
                                hud::fill_rect_argb(
                                    panel,
                                    bx,
                                    ry + line_h.saturating_sub(2 * s),
                                    bw,
                                    s.max(1),
                                    pal.secondary,
                                );
                            }
                        }
                    }
                }
            }

            // Per-token syntax highlighting (`.ent`/`.esn`/`.replay`, `.json`, `.csv`, or plain `.txt`).
            draw_highlighted_line_mode(
                panel,
                line,
                line_idx,
                text_x,
                ry,
                s,
                self.scroll_x,
                visible_cols,
                pal,
                self.syntax_mode,
                None,
            );

            // Exact crimson error-column underline tick when compiler reported column.
            if is_err
                && let Some(ec1) = self.error_col
                && ec1 >= 1
            {
                let d = prefix_display_cols(line, ec1 - 1);
                if d >= self.scroll_x && d < self.scroll_x + visible_cols {
                    let ex = text_x + (d - self.scroll_x) as u32 * char_w;
                    let avail = text_right.saturating_sub(ex);
                    if avail > 0 {
                        let ew = (char_w * 3).min(avail).max(char_w.min(avail));
                        hud::fill_rect_argb(
                            panel,
                            ex,
                            ry + line_h.saturating_sub(2 * s),
                            ew,
                            s.max(1),
                            pal.err,
                        );
                    }
                }
            }

            // Crisp active vertical caret (wide-CJK display-column accurate).
            if is_cur {
                let caret_disp = prefix_display_cols(line, self.cursor_col);
                if caret_disp >= self.scroll_x && caret_disp <= self.scroll_x + visible_cols {
                    let cx =
                        (text_x + (caret_disp - self.scroll_x) as u32 * char_w).min(text_right);
                    hud::fill_rect_argb(
                        panel,
                        cx,
                        ry.saturating_sub(s),
                        (s.max(1)).min(2 * s),
                        line_h.saturating_sub(s),
                        pal.accent,
                    );
                }
            }
        }

        // Inline compiler diagnostic, warning, or hot-swap confirmation ribbon
        // backed by a calm dark frosted scrim so text stays razor-sharp over
        // bright or high-contrast 3D scenes.
        if ribbon_h > 0 {
            let ry = y + code_h;
            let (tint, col, msg) = if let Some(err) = &self.error_msg {
                (scale_alpha(pal.err, 1, 4), pal.err, err.as_str())
            } else if let Some(ok) = &self.status_ok {
                if self.status_warn || self.warn_discard {
                    (
                        scale_alpha(pal.node_output, 1, 4),
                        pal.node_output,
                        ok.as_str(),
                    )
                } else {
                    (scale_alpha(pal.ok, 1, 5), pal.ok, ok.as_str())
                }
            } else {
                (0, pal.muted, "")
            };
            blend_rect_argb(panel, x, ry, w, ribbon_h, scale_alpha(pal.card_bg, 4, 5));
            blend_rect_argb(panel, x, ry, w, ribbon_h, tint);
            draw_tapered_v(panel, x, ry, 2 * s, ribbon_h, col);
            let one_line: String = msg
                .chars()
                .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
                .collect();
            let cols = (w.saturating_sub(10 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(panel, &one_line, x + 6 * s, ry + 3 * s, s, cols, col);
        }
        (search_total, search_cur)
    }
}
