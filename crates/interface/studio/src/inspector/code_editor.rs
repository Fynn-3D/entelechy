//! Lightweight in-place `.ent` / `.esn` code editor for the `CAPSULE` tab with
//! live line-gutter diff bars, multi-step undo/redo, smart auto-indent, inline
//! compiler diagnostic ribbons, and atomic hot-swap (`Ctrl+S` / `[apply]`).
//!
//! Upholds Entelechy's sacred Hot Reload invariant: every save compiles and
//! validates through `Session::apply_scene_text` (root `.esn`) or
//! `Session::write_documents` (sibling `.ent` / `.esn`), isolating the active
//! Multiverse branch and leaving the live world 100% intact if compilation
//! refuses the edit.

use entelechy_session::Session;
use entelechy_stage::hud;

use crate::theme::{ThemePalette, scale_alpha};

use super::render::{blend_rect_argb, draw_tapered_v};

const MAX_UNDO_STEPS: usize = 64;

/// Active in-place multiline code editing session inside `CAPSULE`.
#[derive(Clone, Debug)]
pub(super) struct CodeEditor {
    /// Relative capsule document path (`scene.esn`, `kernels/paint.ent`, ...).
    pub(super) relative: String,
    /// True when editing the active root scene `.esn` document.
    pub(super) is_root_scene: bool,
    /// Last saved/live baseline lines for O(N) live gutter diff markers.
    base_lines: Vec<String>,
    /// Current editable line buffer (always non-empty).
    pub(super) lines: Vec<String>,
    /// 0-based cursor line index.
    pub(super) cursor_line: usize,
    /// 0-based cursor character column index.
    pub(super) cursor_col: usize,
    /// First visible line index (vertical scroll).
    pub(super) scroll_y: usize,
    /// First visible character column (horizontal scroll).
    pub(super) scroll_x: usize,
    undo: Vec<(Vec<String>, usize, usize)>,
    redo: Vec<(Vec<String>, usize, usize)>,
    /// 1-based line number extracted from the latest refused compiler diagnostic.
    pub(super) error_line: Option<usize>,
    /// Concise compiler diagnostic message displayed in the inline error ribbon.
    pub(super) error_msg: Option<String>,
    /// Brief confirmation banner after a successful atomic hot-swap.
    pub(super) status_ok: Option<String>,
    /// True after the first `Escape` press on a dirty buffer (second `Escape` discards).
    pub(super) warn_discard: bool,
    /// Cached viewport metrics `(ox, oy, text_x, text_y, line_h, char_w, visible_rows)`
    /// for exact mouse click-to-caret placement.
    pub(super) view_metrics: Option<(u32, u32, u32, u32, u32, u32, usize)>,
}

impl CodeEditor {
    /// Opens an editable buffer initialized from `content`.
    pub(super) fn open(relative: String, is_root_scene: bool, content: &str) -> Self {
        let mut lines: Vec<String> = content
            .split('\n')
            .map(|l| l.trim_end_matches('\r').to_owned())
            .collect();
        if lines.is_empty() {
            lines.push(String::new());
        }
        Self {
            relative,
            is_root_scene,
            base_lines: lines.clone(),
            lines,
            cursor_line: 0,
            cursor_col: 0,
            scroll_y: 0,
            scroll_x: 0,
            undo: Vec::new(),
            redo: Vec::new(),
            error_line: None,
            error_msg: None,
            status_ok: None,
            warn_discard: false,
            view_metrics: None,
        }
    }

    /// Returns `true` when the buffer differs from the last committed live document.
    #[inline]
    pub(super) fn is_dirty(&self) -> bool {
        self.lines != self.base_lines
    }

    /// Returns `(changed_or_added_lines, removed_lines)` relative to `base_lines`.
    pub(super) fn diff_counts(&self) -> (usize, usize) {
        let mut changed = 0usize;
        for (i, line) in self.lines.iter().enumerate() {
            if self.base_lines.get(i).map(String::as_str) != Some(line.as_str()) {
                changed += 1;
            }
        }
        let removed = self.base_lines.len().saturating_sub(self.lines.len());
        (changed, removed)
    }

    /// Returns `true` when line `idx` differs from the saved baseline.
    #[inline]
    pub(super) fn line_is_modified(&self, idx: usize) -> bool {
        self.base_lines.get(idx).map(String::as_str) != self.lines.get(idx).map(String::as_str)
    }

    /// Serializes the full editable buffer back to LF-delimited text.
    pub(super) fn text(&self) -> String {
        self.lines.join("\n")
    }

    fn push_undo(&mut self) {
        self.undo
            .push((self.lines.clone(), self.cursor_line, self.cursor_col));
        if self.undo.len() > MAX_UNDO_STEPS {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.status_ok = None;
        self.warn_discard = false;
    }

    fn clamp_cursor(&mut self) {
        if self.lines.is_empty() {
            self.lines.push(String::new());
        }
        self.cursor_line = self.cursor_line.min(self.lines.len() - 1);
        let max_col = self.lines[self.cursor_line].chars().count();
        self.cursor_col = self.cursor_col.min(max_col);
    }

    pub(super) fn ensure_cursor_visible(&mut self, visible_rows: usize, visible_cols: usize) {
        let vr = visible_rows.max(1);
        if self.cursor_line < self.scroll_y {
            self.scroll_y = self.cursor_line;
        } else if self.cursor_line >= self.scroll_y + vr {
            self.scroll_y = self.cursor_line + 1 - vr;
        }
        let vc = visible_cols.max(8);
        if self.cursor_col < self.scroll_x {
            self.scroll_x = self.cursor_col;
        } else if self.cursor_col >= self.scroll_x + vc {
            self.scroll_x = self.cursor_col + 1 - vc;
        }
    }

    /// Inserts arbitrary single- or multi-line UTF-8 text at the caret.
    pub(super) fn insert_text(&mut self, raw: &str) {
        if raw.is_empty() {
            return;
        }
        self.push_undo();
        self.clamp_cursor();
        let clean = raw.replace("\r\n", "\n").replace('\r', "\n");
        let cur = &self.lines[self.cursor_line];
        let byte_idx = char_to_byte(cur, self.cursor_col);
        let head = cur[..byte_idx].to_owned();
        let tail = cur[byte_idx..].to_owned();
        let parts: Vec<&str> = clean.split('\n').collect();
        if parts.len() == 1 {
            let mut merged = head;
            merged.push_str(parts[0]);
            merged.push_str(&tail);
            self.lines[self.cursor_line] = merged;
            self.cursor_col += parts[0].chars().count();
        } else {
            let mut first = head;
            first.push_str(parts[0]);
            self.lines[self.cursor_line] = first;
            let last_idx = parts.len() - 1;
            for (offset, mid) in parts[1..last_idx].iter().enumerate() {
                self.lines
                    .insert(self.cursor_line + 1 + offset, (*mid).to_owned());
            }
            let mut last = parts[last_idx].to_owned();
            let new_col = last.chars().count();
            last.push_str(&tail);
            self.lines.insert(self.cursor_line + last_idx, last);
            self.cursor_line += last_idx;
            self.cursor_col = new_col;
        }
    }

    /// Splits the current line at the caret with smart auto-indentation.
    pub(super) fn newline(&mut self) {
        self.push_undo();
        self.clamp_cursor();
        let cur = &self.lines[self.cursor_line];
        let byte_idx = char_to_byte(cur, self.cursor_col);
        let head = cur[..byte_idx].to_owned();
        let tail = cur[byte_idx..].to_owned();
        let base_indent: String = head
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .collect();
        let extra = if head.trim_end().ends_with('{') {
            "    "
        } else {
            ""
        };
        let mut next_line = format!("{base_indent}{extra}");
        let next_col = next_line.chars().count();
        next_line.push_str(&tail);
        self.lines[self.cursor_line] = head;
        self.cursor_line += 1;
        self.lines.insert(self.cursor_line, next_line);
        self.cursor_col = next_col;
    }

    /// Inserts 4 spaces at the caret.
    pub(super) fn insert_tab(&mut self) {
        self.insert_text("    ");
    }

    /// Deletes one scalar before the caret (or joins with the previous line).
    pub(super) fn backspace(&mut self) {
        self.clamp_cursor();
        if self.cursor_col == 0 && self.cursor_line == 0 {
            return;
        }
        self.push_undo();
        if self.cursor_col > 0 {
            let line = &mut self.lines[self.cursor_line];
            let b_end = char_to_byte(line, self.cursor_col);
            let b_start = char_to_byte(line, self.cursor_col - 1);
            line.replace_range(b_start..b_end, "");
            self.cursor_col -= 1;
        } else {
            let tail = self.lines.remove(self.cursor_line);
            self.cursor_line -= 1;
            self.cursor_col = self.lines[self.cursor_line].chars().count();
            self.lines[self.cursor_line].push_str(&tail);
        }
    }

    /// Deletes one scalar at the caret (or joins with the next line).
    pub(super) fn delete(&mut self) {
        self.clamp_cursor();
        let line_len = self.lines[self.cursor_line].chars().count();
        if self.cursor_col == line_len && self.cursor_line + 1 >= self.lines.len() {
            return;
        }
        self.push_undo();
        if self.cursor_col < line_len {
            let line = &mut self.lines[self.cursor_line];
            let b_start = char_to_byte(line, self.cursor_col);
            let b_end = char_to_byte(line, self.cursor_col + 1);
            line.replace_range(b_start..b_end, "");
        } else {
            let next = self.lines.remove(self.cursor_line + 1);
            self.lines[self.cursor_line].push_str(&next);
        }
    }

    pub(super) fn move_left(&mut self) {
        self.clamp_cursor();
        if self.cursor_col > 0 {
            self.cursor_col -= 1;
        } else if self.cursor_line > 0 {
            self.cursor_line -= 1;
            self.cursor_col = self.lines[self.cursor_line].chars().count();
        }
    }

    pub(super) fn move_right(&mut self) {
        self.clamp_cursor();
        let len = self.lines[self.cursor_line].chars().count();
        if self.cursor_col < len {
            self.cursor_col += 1;
        } else if self.cursor_line + 1 < self.lines.len() {
            self.cursor_line += 1;
            self.cursor_col = 0;
        }
    }

    pub(super) fn move_up(&mut self, delta: usize) {
        self.cursor_line = self.cursor_line.saturating_sub(delta);
        self.clamp_cursor();
    }

    pub(super) fn move_down(&mut self, delta: usize) {
        self.cursor_line = (self.cursor_line + delta).min(self.lines.len().saturating_sub(1));
        self.clamp_cursor();
    }

    pub(super) fn move_home(&mut self) {
        self.cursor_col = 0;
    }

    pub(super) fn move_end(&mut self) {
        self.clamp_cursor();
        self.cursor_col = self.lines[self.cursor_line].chars().count();
    }

    pub(super) fn undo(&mut self) -> bool {
        let Some((lines, l, c)) = self.undo.pop() else {
            return false;
        };
        self.redo
            .push((self.lines.clone(), self.cursor_line, self.cursor_col));
        self.lines = lines;
        self.cursor_line = l;
        self.cursor_col = c;
        self.status_ok = None;
        self.warn_discard = false;
        self.clamp_cursor();
        true
    }

    pub(super) fn redo(&mut self) -> bool {
        let Some((lines, l, c)) = self.redo.pop() else {
            return false;
        };
        self.undo
            .push((self.lines.clone(), self.cursor_line, self.cursor_col));
        self.lines = lines;
        self.cursor_line = l;
        self.cursor_col = c;
        self.status_ok = None;
        self.warn_discard = false;
        self.clamp_cursor();
        true
    }

    pub(super) fn revert(&mut self) {
        if self.is_dirty() {
            self.push_undo();
            self.lines = self.base_lines.clone();
            self.error_line = None;
            self.error_msg = None;
            self.status_ok = Some("reverted to live document".to_owned());
            self.clamp_cursor();
        }
    }

    /// Places the caret from a physical window mouse click `(px, py)`.
    pub(super) fn click_at(&mut self, px: u32, py: u32) -> bool {
        let Some((ox, oy, text_x, text_y, line_h, char_w, visible_rows)) = self.view_metrics else {
            return false;
        };
        let abs_y = oy.saturating_add(text_y);
        if py < abs_y || line_h == 0 || char_w == 0 {
            return false;
        }
        let rel_row = ((py - abs_y) / line_h) as usize;
        if rel_row >= visible_rows {
            return false;
        }
        self.cursor_line = (self.scroll_y + rel_row).min(self.lines.len().saturating_sub(1));
        let abs_x = ox.saturating_add(text_x);
        let rel_col = if px <= abs_x {
            0
        } else {
            ((px - abs_x + char_w / 2) / char_w) as usize
        };
        self.cursor_col =
            (self.scroll_x + rel_col).min(self.lines[self.cursor_line].chars().count());
        true
    }

    /// Atomically compiles, validates, writes, and hot-swaps the edited buffer
    /// into `session`. Leaves the live world untouched if compilation fails.
    pub(super) fn apply_to_session(&mut self, session: &mut Session) -> Result<String, String> {
        self.warn_discard = false;
        if !self.is_dirty() && self.error_msg.is_none() {
            let msg = format!("{} already up to date", self.relative);
            self.status_ok = Some(msg.clone());
            return Ok(msg);
        }
        let next_text = self.text();
        #[cfg(feature = "documents")]
        let outcome: Result<String, String> = if self.is_root_scene {
            session
                .apply_scene_text(&next_text)
                .map(|_| format!("hot-swapped {}", self.relative))
        } else {
            let base_dir = session
                .root()
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."));
            let target_path = base_dir.join(&self.relative);
            session
                .apply_document_text(&target_path, &next_text)
                .map(|()| format!("hot-swapped {}", self.relative))
        };
        #[cfg(not(feature = "documents"))]
        let outcome: Result<String, String> = {
            let _ = (session, next_text);
            Err("live document editing is unavailable in bundle-only builds".to_owned())
        };

        match outcome {
            Ok(msg) => {
                self.base_lines = self.lines.clone();
                self.error_line = None;
                self.error_msg = None;
                self.status_ok = Some(msg.clone());
                Ok(msg)
            }
            Err(err) => {
                let line = parse_diagnostic_line(&err);
                self.error_line = line;
                self.error_msg = Some(err.clone());
                self.status_ok = None;
                if let Some(err_l) = line
                    && err_l >= 1
                {
                    self.cursor_line = (err_l - 1).min(self.lines.len().saturating_sub(1));
                    self.clamp_cursor();
                }
                Err(err)
            }
        }
    }

    /// Renders the frosted multiline live code editor viewport with diff gutter,
    /// lightweight syntax cues, error highlight, active caret, and diagnostic ribbon.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render(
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
    ) {
        if w < 32 * s || h < 20 * s {
            self.view_metrics = None;
            return;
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
        let gutter_w = ((digits as u32) * char_w + 10 * s).min(w / 3);
        let text_x = x + gutter_w + 2 * s;
        let text_y = y + 3 * s;
        let text_w = w.saturating_sub(gutter_w + 6 * s);
        let visible_cols = (text_w / char_w).max(8) as usize;
        let visible_rows = (code_h.saturating_sub(6 * s) / line_h).max(1) as usize;
        self.ensure_cursor_visible(visible_rows, visible_cols);
        self.view_metrics = Some((ox, oy, text_x, text_y, line_h, char_w, visible_rows));

        let end = (self.scroll_y + visible_rows).min(self.lines.len());
        for (vi, line_idx) in (self.scroll_y..end).enumerate() {
            let ry = text_y + vi as u32 * line_h;
            let is_cur = line_idx == self.cursor_line;
            let is_err = self.error_line == Some(line_idx + 1);
            let is_mod = self.line_is_modified(line_idx);

            if is_err {
                blend_rect_argb(
                    panel,
                    x + 2 * s,
                    ry.saturating_sub(s),
                    w.saturating_sub(2 * s),
                    line_h,
                    scale_alpha(pal.err, 1, 4),
                );
            } else if is_cur {
                blend_rect_argb(
                    panel,
                    x + 2 * s,
                    ry.saturating_sub(s),
                    w.saturating_sub(2 * s),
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
            let slice = slice_chars(line, self.scroll_x, visible_cols);
            let line_col = if is_err {
                pal.err
            } else {
                syntax_tint(line, pal)
            };
            hud::draw_text_argb(panel, slice, text_x, ry, s, visible_cols, line_col);

            // Crisp active vertical caret (display-column aware for wide CJK chars).
            if is_cur && self.cursor_col >= self.scroll_x {
                let before_caret =
                    slice_chars(line, self.scroll_x, self.cursor_col - self.scroll_x);
                let rel_cols = hud::str_display_cols(before_caret);
                if rel_cols <= visible_cols {
                    let cx = (text_x + rel_cols as u32 * char_w).min(x + w.saturating_sub(2 * s));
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

        // Inline compiler diagnostic or hot-swap confirmation ribbon.
        if ribbon_h > 0 {
            let ry = y + code_h;
            let (bg, col, msg) = if let Some(err) = &self.error_msg {
                (scale_alpha(pal.err, 1, 5), pal.err, err.as_str())
            } else if let Some(ok) = &self.status_ok {
                (scale_alpha(pal.ok, 1, 6), pal.ok, ok.as_str())
            } else {
                (0, pal.muted, "")
            };
            blend_rect_argb(panel, x, ry, w, ribbon_h, bg);
            draw_tapered_v(panel, x, ry, 2 * s, ribbon_h, col);
            let one_line: String = msg
                .chars()
                .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
                .collect();
            let cols = (w.saturating_sub(10 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(panel, &one_line, x + 6 * s, ry + 3 * s, s, cols, col);
        }
    }
}

fn char_to_byte(s: &str, col: usize) -> usize {
    s.char_indices()
        .nth(col)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

fn slice_chars(s: &str, start_col: usize, max_cols: usize) -> &str {
    let start_b = char_to_byte(s, start_col);
    if start_b >= s.len() {
        return "";
    }
    let rest = &s[start_b..];
    let end_b = char_to_byte(rest, max_cols);
    &rest[..end_b]
}

fn syntax_tint(line: &str, pal: &ThemePalette) -> u32 {
    let t = line.trim_start();
    if t.starts_with("//") {
        pal.muted
    } else if t.starts_with("kernel ")
        || t.starts_with("node ")
        || t.starts_with("fn ")
        || t.starts_with("struct ")
        || t.starts_with("enum ")
        || t.starts_with("compute")
    {
        pal.accent
    } else if t.starts_with("param ")
        || t.starts_with("input ")
        || t.starts_with("output ")
        || t.starts_with("requires")
        || t.starts_with("domain")
        || t.starts_with("use ")
    {
        pal.secondary
    } else if t.starts_with('@') {
        pal.node_output
    } else {
        pal.ivory
    }
}

/// Extracts a 1-based source line number from typical Entelechy compiler diagnostics
/// (e.g., `1:1: ...`, `scene.esn:12:5: ...`, or `line 12`).
pub(super) fn parse_diagnostic_line(diag: &str) -> Option<usize> {
    let trimmed = diag.trim_start();
    // Pattern 0: leading `<line>:<col>:` with no filename prefix.
    let lead_digits: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
    if !lead_digits.is_empty()
        && let Some(after_line) = trimmed[lead_digits.len()..].strip_prefix(':')
    {
        let col_digits: String = after_line
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if !col_digits.is_empty()
            && after_line[col_digits.len()..].starts_with(':')
            && let Ok(n) = lead_digits.parse::<usize>()
            && n >= 1
        {
            return Some(n);
        }
    }
    // Pattern 1: `<file>:<line>:<col>` or `:<line>:`
    let bytes = diag.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b':' {
            let rest = &diag[i + 1..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty()
                && rest[digits.len()..].starts_with(':')
                && let Ok(n) = digits.parse::<usize>()
                && n >= 1
            {
                return Some(n);
            }
        }
    }
    // Pattern 2: `line <N>`
    let lower = diag.to_ascii_lowercase();
    if let Some(pos) = lower.find("line ") {
        let rest = &lower[pos + 5..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<usize>()
            && n >= 1
        {
            return Some(n);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_editor_typing_auto_indent_diff_undo_redo_and_diag_parse() {
        let mut ed = CodeEditor::open("scene.esn".into(), true, "node a: kernel {\n}");
        assert!(!ed.is_dirty());
        ed.move_end();
        ed.newline();
        ed.insert_text("domain = vec2(8, 8);");
        assert!(ed.is_dirty());
        assert_eq!(ed.lines[1], "    domain = vec2(8, 8);");
        assert!(ed.line_is_modified(1));
        assert_eq!(ed.diff_counts(), (2, 0));

        assert!(ed.undo());
        assert!(ed.undo());
        assert!(!ed.is_dirty());
        assert!(ed.redo());
        assert!(ed.redo());
        assert!(ed.is_dirty());

        ed.revert();
        assert!(!ed.is_dirty());

        assert_eq!(
            parse_diagnostic_line("scene.esn:14:7: unexpected token"),
            Some(14)
        );
        assert_eq!(parse_diagnostic_line("error on line 9 near `foo`"), Some(9));
        assert_eq!(parse_diagnostic_line("generic error"), None);
    }
}
