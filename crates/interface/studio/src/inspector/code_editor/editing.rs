//! Text editing, auto-pairs, indentation, comment toggling, cursor navigation,
//! selection, and viewport scrolling for [CodeEditor].

use super::*;

impl CodeEditor {
    /// Inserts arbitrary single- or multi-line UTF-8 text (e.g. paste or IME),
    /// replacing any active selection.
    pub(in crate::inspector) fn insert_text(&mut self, raw: &str) {
        if raw.is_empty() {
            return;
        }
        self.clamp_cursor();
        self.break_undo_group();
        self.push_undo_snapshot();
        self.insert_text_inner(raw);
        self.follow_cursor = true;
    }

    /// Interactive single-keystroke typing with auto-closing pairs, selection
    /// wrapping, closing-brace auto-dedent, skip-over, and coalesced undo.
    pub(in crate::inspector) fn type_text(&mut self, raw: &str) {
        if raw.is_empty() {
            return;
        }
        self.clamp_cursor();
        let mut chars = raw.chars();
        let first = chars.next();
        let is_single = first.is_some() && chars.next().is_none();
        if !is_single {
            self.insert_text(raw);
            return;
        }
        let ch = first.expect("checked");
        if ch == '\n' || ch == '\r' {
            self.newline();
            return;
        }
        if ch == '\t' {
            self.indent_tab(false);
            return;
        }
        if ch.is_control() {
            return;
        }

        // 1. Auto-wrap active selection when typing an opening bracket or quote.
        if self.syntax_mode.supports_brackets()
            && let Some(close) = opening_pair_for_mode(ch, self.syntax_mode)
            && let Some(((sl, sc), (el, ec))) = self.selection_range()
            && let Some(sel) = self.selected_text()
        {
            self.break_undo_group();
            self.push_undo_snapshot();
            self.delete_selection_inner();
            let wrapped = format!("{ch}{sel}{close}");
            self.insert_text_inner(&wrapped);
            // Keep inner content cleanly selected.
            if sl == el {
                self.anchor = Some((sl, sc + 1));
                self.cursor_line = el;
                self.cursor_col = ec + 1;
            } else {
                self.anchor = Some((sl, sc + 1));
                self.cursor_line = el;
                self.cursor_col = ec;
            }
            self.follow_cursor = true;
            return;
        }

        // 2. Skip-over existing closing delimiter when no selection is active.
        if self.syntax_mode.supports_brackets()
            && self.selection_range().is_none()
            && matches!(ch, ')' | ']' | '}' | '"')
            && self.char_at_cursor() == Some(ch)
        {
            self.break_undo_group();
            self.cursor_col += 1;
            self.follow_cursor = true;
            return;
        }

        // 3. Smart closing-brace auto-dedent on whitespace-only indented lines.
        if self.syntax_mode.supports_brackets() && self.selection_range().is_none() && ch == '}' {
            let line = &self.lines[self.cursor_line];
            let byte_idx = char_to_byte(line, self.cursor_col);
            let head = &line[..byte_idx];
            if !head.is_empty() && head.chars().all(|c| c == ' ' || c == '\t') {
                let dedent = if head.ends_with("    ") {
                    4
                } else if head.ends_with('\t') {
                    1
                } else {
                    0
                };
                if dedent > 0 {
                    self.break_undo_group();
                    self.push_undo_snapshot();
                    let cur = &mut self.lines[self.cursor_line];
                    let b_end = char_to_byte(cur, self.cursor_col);
                    let b_start = char_to_byte(cur, self.cursor_col - dedent);
                    cur.replace_range(b_start..b_end, "}");
                    self.cursor_col = self.cursor_col - dedent + 1;
                    self.follow_cursor = true;
                    return;
                }
            }
        }

        // 4. Auto-close pairs when followed by EOL or delimiter.
        if self.syntax_mode.supports_brackets()
            && self.selection_range().is_none()
            && let Some(close) = opening_pair_for_mode(ch, self.syntax_mode)
        {
            let next = self.char_at_cursor();
            let prev = self.char_before_cursor();
            let allow = match ch {
                '"' => {
                    let quote_parity_even =
                        unescaped_quotes_before(&self.lines[self.cursor_line], self.cursor_col)
                            .is_multiple_of(2);
                    quote_parity_even
                        && next.is_none_or(|c| {
                            c.is_whitespace() || matches!(c, ')' | ']' | '}' | ',' | ';')
                        })
                        && !prev.is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '\\')
                }
                _ => next
                    .is_none_or(|c| c.is_whitespace() || matches!(c, ')' | ']' | '}' | ',' | ';')),
            };
            if allow {
                self.break_undo_group();
                self.push_undo_snapshot();
                let mut pair = String::with_capacity(2);
                pair.push(ch);
                pair.push(close);
                self.insert_text_inner(&pair);
                self.cursor_col = self.cursor_col.saturating_sub(1);
                self.follow_cursor = true;
                return;
            }
        }

        // 5. Standard single-char typing with smart undo coalescing.
        let has_sel = self.selection_range().is_some();
        let should_push =
            has_sel || ch.is_whitespace() || self.undo_group != UndoGroup::Typing(self.cursor_line);
        if should_push {
            self.push_undo_snapshot();
        } else {
            self.redo.clear();
            self.status_ok = None;
            self.status_warn = false;
            self.warn_discard = false;
        }
        self.undo_group = if ch.is_whitespace() {
            UndoGroup::None
        } else {
            UndoGroup::Typing(self.cursor_line)
        };
        let mut buf = [0u8; 4];
        self.insert_text_inner(ch.encode_utf8(&mut buf));
        self.diff_stale = true;
        self.edit_rev = self.edit_rev.wrapping_add(1);
        self.follow_cursor = true;
    }

    fn insert_text_inner(&mut self, raw: &str) {
        self.delete_selection_inner();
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
        self.anchor = None;
    }

    /// Splits the current line at the caret with smart auto-indentation and
    /// `{|}` block expansion.
    pub(in crate::inspector) fn newline(&mut self) {
        self.clamp_cursor();
        self.break_undo_group();
        self.push_undo_snapshot();
        self.delete_selection_inner();

        let cur = &self.lines[self.cursor_line];
        let byte_idx = char_to_byte(cur, self.cursor_col);
        let head = cur[..byte_idx].to_owned();
        let tail = cur[byte_idx..].to_owned();
        let base_indent: String = head
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .collect();
        let head_trim = head.trim_end();
        let tail_trim = tail.trim_start();

        // Smart `{|}` / `[|]` expansion into a clean 3-line indented block (code & JSON).
        if self.syntax_mode.supports_brackets()
            && ((head_trim.ends_with('{') && tail_trim.starts_with('}'))
                || (head_trim.ends_with('[') && tail_trim.starts_with(']')))
        {
            let inner_indent = format!("{base_indent}    ");
            let inner_col = inner_indent.chars().count();
            let closing_line = format!("{base_indent}{tail_trim}");
            self.lines[self.cursor_line] = head;
            self.lines.insert(self.cursor_line + 1, inner_indent);
            self.lines.insert(self.cursor_line + 2, closing_line);
            self.cursor_line += 1;
            self.cursor_col = inner_col;
            self.follow_cursor = true;
            return;
        }

        let extra = if self.syntax_mode.supports_brackets()
            && (head_trim.ends_with('{')
                || head_trim.ends_with('[')
                || (self.syntax_mode.is_code() && head_trim.ends_with('(')))
        {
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
        self.follow_cursor = true;
    }

    /// Handles `Tab` (indent) and `Shift+Tab` (dedent) for both single lines
    /// and multi-line selections.
    pub(in crate::inspector) fn indent_tab(&mut self, dedent: bool) {
        self.clamp_cursor();
        self.break_undo_group();
        if dedent {
            let (l0, l1) = self.selected_line_bounds();
            let any_indented = (l0..=l1)
                .any(|l| self.lines[l].starts_with(' ') || self.lines[l].starts_with('\t'));
            if !any_indented {
                return;
            }
            self.push_undo_snapshot();
            for l in l0..=l1 {
                let removed = strip_one_indent(&mut self.lines[l]);
                if l == self.cursor_line {
                    self.cursor_col = self.cursor_col.saturating_sub(removed);
                }
                if let Some((al, ac)) = self.anchor
                    && al == l
                {
                    self.anchor = Some((al, ac.saturating_sub(removed)));
                }
            }
            self.normalize_anchor();
            self.follow_cursor = true;
            return;
        }

        if let Some(((sl, _), (el, _))) = self.selection_range()
            && sl != el
        {
            let (l0, l1) = self.selected_line_bounds();
            self.push_undo_snapshot();
            for l in l0..=l1 {
                self.lines[l].insert_str(0, "    ");
                if l == self.cursor_line {
                    self.cursor_col += 4;
                }
                if let Some((al, ac)) = self.anchor
                    && al == l
                {
                    self.anchor = Some((al, ac + 4));
                }
            }
            self.follow_cursor = true;
            return;
        }

        self.insert_text("    ");
    }

    /// Inserts 4 spaces at the caret (compat alias for `Tab`).
    #[cfg(test)]
    #[allow(dead_code)]
    pub(in crate::inspector) fn insert_tab(&mut self) {
        self.indent_tab(false);
    }

    /// Toggles `// ` comments across the current line or all selected lines
    /// (code documents only; no-op for JSON/CSV/TXT so data syntax stays intact).
    pub(in crate::inspector) fn toggle_comment(&mut self) {
        if !self.syntax_mode.supports_line_comment() {
            return;
        }
        self.clamp_cursor();
        self.break_undo_group();
        let (l0, l1) = self.selected_line_bounds();
        let mut min_indent: Option<usize> = None;
        let mut all_commented = true;
        for l in l0..=l1 {
            let line = &self.lines[l];
            let trimmed = line.trim_start();
            if trimmed.is_empty() {
                continue;
            }
            let indent = line.chars().take_while(|c| *c == ' ' || *c == '\t').count();
            min_indent = Some(min_indent.map_or(indent, |m| m.min(indent)));
            if !trimmed.starts_with("//") {
                all_commented = false;
            }
        }
        let col_indent = min_indent.unwrap_or(0);
        self.push_undo_snapshot();
        if all_commented && min_indent.is_some() {
            for l in l0..=l1 {
                let line = &mut self.lines[l];
                let indent = line.chars().take_while(|c| *c == ' ' || *c == '\t').count();
                let b = char_to_byte(line, indent);
                let rest = &line[b..];
                let drop_chars = if rest.starts_with("// ") {
                    3
                } else if rest.starts_with("//") {
                    2
                } else {
                    0
                };
                if drop_chars > 0 {
                    let b_end = char_to_byte(line, indent + drop_chars);
                    line.replace_range(b..b_end, "");
                    if l == self.cursor_line && self.cursor_col > indent {
                        self.cursor_col = self.cursor_col.saturating_sub(drop_chars).max(indent);
                    }
                    if let Some((al, ac)) = self.anchor
                        && al == l
                        && ac > indent
                    {
                        self.anchor = Some((al, ac.saturating_sub(drop_chars).max(indent)));
                    }
                }
            }
        } else {
            for l in l0..=l1 {
                let line = &mut self.lines[l];
                if line.trim().is_empty() && l0 != l1 {
                    continue;
                }
                let at = col_indent.min(line.chars().count());
                let b = char_to_byte(line, at);
                line.insert_str(b, "// ");
                if l == self.cursor_line && self.cursor_col >= at {
                    self.cursor_col += 3;
                }
                if let Some((al, ac)) = self.anchor
                    && al == l
                    && ac >= at
                {
                    self.anchor = Some((al, ac + 3));
                }
            }
        }
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    /// Duplicates the active selection right after itself, or duplicates the
    /// current line below (`Ctrl+D`).
    pub(in crate::inspector) fn duplicate_selection_or_line(&mut self) {
        self.clamp_cursor();
        self.break_undo_group();
        if let Some((_, (el, ec))) = self.selection_range()
            && let Some(sel) = self.selected_text()
        {
            self.push_undo_snapshot();
            self.cursor_line = el;
            self.cursor_col = ec;
            self.anchor = None;
            let start = (self.cursor_line, self.cursor_col);
            self.insert_text_inner(&sel);
            self.anchor = Some(start);
            self.follow_cursor = true;
            return;
        }
        self.push_undo_snapshot();
        let copy = self.lines[self.cursor_line].clone();
        self.lines.insert(self.cursor_line + 1, copy);
        self.cursor_line += 1;
        self.follow_cursor = true;
    }

    /// Moves the current line or selected line block up or down by one line
    /// (`Alt+Up` / `Alt+Down`).
    pub(in crate::inspector) fn move_lines(&mut self, up: bool) {
        self.clamp_cursor();
        self.break_undo_group();
        let (l0, l1) = self.selected_line_bounds();
        if up {
            if l0 == 0 {
                return;
            }
            self.push_undo_snapshot();
            let above = self.lines.remove(l0 - 1);
            self.lines.insert(l1, above);
            self.cursor_line -= 1;
            if let Some((al, ac)) = self.anchor {
                self.anchor = Some((al - 1, ac));
            }
        } else {
            if l1 + 1 >= self.lines.len() {
                return;
            }
            self.push_undo_snapshot();
            let below = self.lines.remove(l1 + 1);
            self.lines.insert(l0, below);
            self.cursor_line += 1;
            if let Some((al, ac)) = self.anchor {
                self.anchor = Some((al + 1, ac));
            }
        }
        self.follow_cursor = true;
    }

    /// Deletes the active selection, an empty auto-closed pair, the previous
    /// word (`Ctrl+Backspace`), or one scalar before the caret.
    pub(in crate::inspector) fn backspace(&mut self, by_word: bool) {
        self.clamp_cursor();
        if self.selection_range().is_some() {
            self.break_undo_group();
            self.push_undo_snapshot();
            self.delete_selection_inner();
            self.follow_cursor = true;
            return;
        }
        if self.cursor_col == 0 && self.cursor_line == 0 {
            return;
        }
        if by_word {
            self.break_undo_group();
            self.push_undo_snapshot();
            self.anchor = Some((self.cursor_line, self.cursor_col));
            self.move_word_left_inner();
            self.delete_selection_inner();
            self.follow_cursor = true;
            return;
        }
        // Delete matching empty pair together (`(|)`, `[|]`, `{|}`, `"|"`).
        if self.syntax_mode.supports_brackets()
            && let (Some(prev), Some(next)) = (self.char_before_cursor(), self.char_at_cursor())
            && opening_pair_for_mode(prev, self.syntax_mode) == Some(next)
        {
            self.break_undo_group();
            self.push_undo_snapshot();
            let line = &mut self.lines[self.cursor_line];
            let b0 = char_to_byte(line, self.cursor_col - 1);
            let b1 = char_to_byte(line, self.cursor_col + 1);
            line.replace_range(b0..b1, "");
            self.cursor_col -= 1;
            self.follow_cursor = true;
            return;
        }
        if self.cursor_col > 0 {
            if self.undo_group != UndoGroup::Deleting(self.cursor_line) {
                self.push_undo_snapshot();
                self.undo_group = UndoGroup::Deleting(self.cursor_line);
            } else {
                self.redo.clear();
                self.status_ok = None;
                self.status_warn = false;
                self.warn_discard = false;
            }
            let line = &mut self.lines[self.cursor_line];
            let b_end = char_to_byte(line, self.cursor_col);
            let b_start = char_to_byte(line, self.cursor_col - 1);
            line.replace_range(b_start..b_end, "");
            self.cursor_col -= 1;
            self.diff_stale = true;
            self.edit_rev = self.edit_rev.wrapping_add(1);
        } else {
            self.break_undo_group();
            self.push_undo_snapshot();
            let tail = self.lines.remove(self.cursor_line);
            self.cursor_line -= 1;
            self.cursor_col = self.lines[self.cursor_line].chars().count();
            self.lines[self.cursor_line].push_str(&tail);
        }
        self.follow_cursor = true;
    }

    /// Deletes the active selection, the next word (`Ctrl+Delete`), or one
    /// scalar at the caret.
    pub(in crate::inspector) fn delete(&mut self, by_word: bool) {
        self.clamp_cursor();
        if self.selection_range().is_some() {
            self.break_undo_group();
            self.push_undo_snapshot();
            self.delete_selection_inner();
            self.follow_cursor = true;
            return;
        }
        let line_len = self.lines[self.cursor_line].chars().count();
        if self.cursor_col == line_len && self.cursor_line + 1 >= self.lines.len() {
            return;
        }
        self.break_undo_group();
        if by_word {
            self.push_undo_snapshot();
            self.anchor = Some((self.cursor_line, self.cursor_col));
            self.move_word_right_inner();
            self.delete_selection_inner();
            self.follow_cursor = true;
            return;
        }
        self.push_undo_snapshot();
        if self.cursor_col < line_len {
            let line = &mut self.lines[self.cursor_line];
            let b_start = char_to_byte(line, self.cursor_col);
            let b_end = char_to_byte(line, self.cursor_col + 1);
            line.replace_range(b_start..b_end, "");
        } else {
            let next = self.lines.remove(self.cursor_line + 1);
            self.lines[self.cursor_line].push_str(&next);
        }
        self.follow_cursor = true;
    }

    fn prepare_move(&mut self, extend: bool) {
        self.clamp_cursor();
        self.break_undo_group();
        if extend {
            if self.anchor.is_none() {
                self.anchor = Some((self.cursor_line, self.cursor_col));
            }
        } else {
            self.anchor = None;
        }
    }

    pub(in crate::inspector) fn select_all(&mut self) {
        self.clamp_cursor();
        self.break_undo_group();
        self.anchor = Some((0, 0));
        self.cursor_line = self.lines.len() - 1;
        self.cursor_col = self.lines[self.cursor_line].chars().count();
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(in crate::inspector) fn move_left(&mut self, extend: bool) {
        self.clamp_cursor();
        self.break_undo_group();
        if !extend && let Some(((sl, sc), _)) = self.selection_range() {
            self.cursor_line = sl;
            self.cursor_col = sc;
            self.anchor = None;
            self.follow_cursor = true;
            return;
        }
        self.prepare_move(extend);
        if self.cursor_col > 0 {
            self.cursor_col -= 1;
        } else if self.cursor_line > 0 {
            self.cursor_line -= 1;
            self.cursor_col = self.lines[self.cursor_line].chars().count();
        }
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(in crate::inspector) fn move_right(&mut self, extend: bool) {
        self.clamp_cursor();
        self.break_undo_group();
        if !extend && let Some((_, (el, ec))) = self.selection_range() {
            self.cursor_line = el;
            self.cursor_col = ec;
            self.anchor = None;
            self.follow_cursor = true;
            return;
        }
        self.prepare_move(extend);
        let len = self.lines[self.cursor_line].chars().count();
        if self.cursor_col < len {
            self.cursor_col += 1;
        } else if self.cursor_line + 1 < self.lines.len() {
            self.cursor_line += 1;
            self.cursor_col = 0;
        }
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    fn move_word_left_inner(&mut self) {
        if self.cursor_col == 0 {
            if self.cursor_line > 0 {
                self.cursor_line -= 1;
                self.cursor_col = self.lines[self.cursor_line].chars().count();
            }
            return;
        }
        let chars: Vec<char> = self.lines[self.cursor_line].chars().collect();
        let mut i = self.cursor_col.min(chars.len());
        while i > 0 && chars[i - 1].is_whitespace() {
            i -= 1;
        }
        if i > 0 {
            let word = is_word_char(chars[i - 1]);
            while i > 0 && !chars[i - 1].is_whitespace() && is_word_char(chars[i - 1]) == word {
                i -= 1;
            }
        }
        self.cursor_col = i;
    }

    fn move_word_right_inner(&mut self) {
        let chars: Vec<char> = self.lines[self.cursor_line].chars().collect();
        let len = chars.len();
        if self.cursor_col >= len {
            if self.cursor_line + 1 < self.lines.len() {
                self.cursor_line += 1;
                self.cursor_col = 0;
            }
            return;
        }
        let mut i = self.cursor_col;
        while i < len && chars[i].is_whitespace() {
            i += 1;
        }
        if i < len {
            let word = is_word_char(chars[i]);
            while i < len && !chars[i].is_whitespace() && is_word_char(chars[i]) == word {
                i += 1;
            }
        }
        self.cursor_col = i;
    }

    pub(in crate::inspector) fn move_word_left(&mut self, extend: bool) {
        self.prepare_move(extend);
        self.move_word_left_inner();
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(in crate::inspector) fn move_word_right(&mut self, extend: bool) {
        self.prepare_move(extend);
        self.move_word_right_inner();
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(in crate::inspector) fn move_up(&mut self, delta: usize, extend: bool) {
        self.prepare_move(extend);
        let target_disp = prefix_display_cols(&self.lines[self.cursor_line], self.cursor_col);
        self.cursor_line = self.cursor_line.saturating_sub(delta);
        self.cursor_col = display_col_to_char_col(&self.lines[self.cursor_line], target_disp);
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(in crate::inspector) fn move_down(&mut self, delta: usize, extend: bool) {
        self.prepare_move(extend);
        let target_disp = prefix_display_cols(&self.lines[self.cursor_line], self.cursor_col);
        self.cursor_line = (self.cursor_line + delta).min(self.lines.len().saturating_sub(1));
        self.cursor_col = display_col_to_char_col(&self.lines[self.cursor_line], target_disp);
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    /// Smart Home: jumps to first non-whitespace column, or column 0 if already
    /// at/before it.
    pub(in crate::inspector) fn move_home(&mut self, extend: bool) {
        self.prepare_move(extend);
        let first_non_ws = self.lines[self.cursor_line]
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .count();
        self.cursor_col = if self.cursor_col == first_non_ws {
            0
        } else {
            first_non_ws
        };
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(in crate::inspector) fn move_end(&mut self, extend: bool) {
        self.prepare_move(extend);
        self.cursor_col = self.lines[self.cursor_line].chars().count();
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(in crate::inspector) fn move_doc_start(&mut self, extend: bool) {
        self.prepare_move(extend);
        self.cursor_line = 0;
        self.cursor_col = 0;
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(in crate::inspector) fn move_doc_end(&mut self, extend: bool) {
        self.prepare_move(extend);
        self.cursor_line = self.lines.len() - 1;
        self.cursor_col = self.lines[self.cursor_line].chars().count();
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(in crate::inspector) fn undo(&mut self) -> bool {
        let Some(snap) = self.undo.pop() else {
            return false;
        };
        self.undo_bytes = self.undo_bytes.saturating_sub(snap.bytes);
        let cur_bytes = lines_heap_bytes(&self.lines);
        self.redo.push(UndoSnapshot {
            lines: self.lines.clone(),
            bytes: cur_bytes,
            cursor_line: self.cursor_line,
            cursor_col: self.cursor_col,
            anchor: self.anchor,
        });
        self.lines = snap.lines;
        self.cursor_line = snap.cursor_line;
        self.cursor_col = snap.cursor_col;
        self.anchor = snap.anchor;
        self.undo_group = UndoGroup::None;
        self.diff_stale = true;
        self.edit_rev = self.edit_rev.wrapping_add(1);
        self.status_ok = None;
        self.status_warn = false;
        self.warn_discard = false;
        self.clamp_cursor();
        self.follow_cursor = true;
        true
    }

    pub(in crate::inspector) fn redo(&mut self) -> bool {
        let Some(snap) = self.redo.pop() else {
            return false;
        };
        let cur_bytes = lines_heap_bytes(&self.lines);
        self.undo.push(UndoSnapshot {
            lines: self.lines.clone(),
            bytes: cur_bytes,
            cursor_line: self.cursor_line,
            cursor_col: self.cursor_col,
            anchor: self.anchor,
        });
        self.undo_bytes = self.undo_bytes.saturating_add(cur_bytes);
        self.lines = snap.lines;
        self.cursor_line = snap.cursor_line;
        self.cursor_col = snap.cursor_col;
        self.anchor = snap.anchor;
        self.undo_group = UndoGroup::None;
        self.diff_stale = true;
        self.edit_rev = self.edit_rev.wrapping_add(1);
        self.status_ok = None;
        self.status_warn = false;
        self.warn_discard = false;
        self.clamp_cursor();
        self.follow_cursor = true;
        true
    }

    pub(in crate::inspector) fn revert(&mut self) {
        if self.is_dirty() {
            self.break_undo_group();
            self.push_undo_snapshot();
            self.lines = self.base_lines.clone();
            self.anchor = None;
            self.error_line = None;
            self.error_col = None;
            self.error_msg = None;
            self.status_ok = Some("reverted to live document".to_owned());
            self.status_warn = false;
            self.warn_discard = false;
            self.clamp_cursor();
            self.follow_cursor = true;
        }
    }

    /// Maps physical window `(px, py)` to `(line_idx, char_col)` using display
    /// columns so wide CJK glyphs and horizontal scrolling align pixel-accurately.
    fn hit_to_pos(&self, px: u32, py: u32, clamp_rows: bool) -> Option<(usize, usize)> {
        let vm = self.view_metrics?;
        if vm.line_h == 0 || vm.char_w == 0 {
            return None;
        }
        let abs_y = vm.oy.saturating_add(vm.text_y);
        let line_idx = if py < abs_y {
            if !clamp_rows {
                return None;
            }
            self.scroll_y
        } else {
            let rel_row = ((py - abs_y) / vm.line_h) as usize;
            if !clamp_rows && rel_row >= vm.visible_rows {
                return None;
            }
            (self.scroll_y + rel_row.min(vm.visible_rows.saturating_sub(1)))
                .min(self.lines.len().saturating_sub(1))
        };
        let abs_x = vm.ox.saturating_add(vm.text_x);
        let rel_disp = if px <= abs_x {
            0
        } else {
            ((px - abs_x + vm.char_w / 2) / vm.char_w) as usize
        };
        let col = display_col_to_char_col(&self.lines[line_idx], self.scroll_x + rel_disp);
        Some((line_idx, col))
    }

    /// Places the caret from a mouse click (`extend == true` for `Shift+Click`).
    pub(in crate::inspector) fn click_at(&mut self, px: u32, py: u32, extend: bool) -> bool {
        let Some((line, col)) = self.hit_to_pos(px, py, false) else {
            return false;
        };
        self.break_undo_group();
        if extend {
            if self.anchor.is_none() {
                self.anchor = Some((self.cursor_line, self.cursor_col));
            }
        } else {
            self.anchor = None;
        }
        self.cursor_line = line;
        self.cursor_col = col;
        self.normalize_anchor();
        self.follow_cursor = true;
        true
    }

    /// Selects the word under `(px, py)` (double-click).
    pub(in crate::inspector) fn select_word_at(&mut self, px: u32, py: u32) -> bool {
        let Some((line, col)) = self.hit_to_pos(px, py, false) else {
            return false;
        };
        self.break_undo_group();
        let chars: Vec<char> = self.lines[line].chars().collect();
        if chars.is_empty() {
            self.cursor_line = line;
            self.cursor_col = 0;
            self.anchor = None;
            return true;
        }
        let idx = col.min(chars.len() - 1);
        let ch = chars[idx];
        let (mut s, mut e) = (idx, idx + 1);
        if is_word_char(ch) {
            while s > 0 && is_word_char(chars[s - 1]) {
                s -= 1;
            }
            while e < chars.len() && is_word_char(chars[e]) {
                e += 1;
            }
        } else if ch.is_whitespace() {
            while s > 0 && chars[s - 1].is_whitespace() {
                s -= 1;
            }
            while e < chars.len() && chars[e].is_whitespace() {
                e += 1;
            }
        }
        self.cursor_line = line;
        self.anchor = Some((line, s));
        self.cursor_col = e;
        self.normalize_anchor();
        self.follow_cursor = true;
        true
    }

    /// Selects the entire visual line under `(px, py)` (triple-click).
    pub(in crate::inspector) fn select_line_at(&mut self, px: u32, py: u32) -> bool {
        let Some((line, _)) = self.hit_to_pos(px, py, false) else {
            return false;
        };
        self.break_undo_group();
        self.anchor = Some((line, 0));
        if line + 1 < self.lines.len() {
            self.cursor_line = line + 1;
            self.cursor_col = 0;
        } else {
            self.cursor_line = line;
            self.cursor_col = self.lines[line].chars().count();
        }
        self.normalize_anchor();
        self.follow_cursor = true;
        true
    }

    /// Extends selection during active left-mouse drag, gently auto-scrolling
    /// when dragging above or below the code viewport.
    pub(in crate::inspector) fn drag_select_to(&mut self, px: u32, py: u32) -> bool {
        let Some(vm) = self.view_metrics else {
            return false;
        };
        let abs_y = vm.oy.saturating_add(vm.text_y);
        let bottom_y = abs_y.saturating_add(vm.visible_rows as u32 * vm.line_h);
        if py < abs_y && self.scroll_y > 0 {
            self.scroll_y = self.scroll_y.saturating_sub(1);
        } else if py >= bottom_y {
            let max_scroll = self.lines.len().saturating_sub(vm.visible_rows.max(1));
            if self.scroll_y < max_scroll {
                self.scroll_y += 1;
            }
        }
        let abs_x = vm.ox.saturating_add(vm.text_x);
        let right_x = abs_x.saturating_add(vm.visible_cols as u32 * vm.char_w);
        if px < abs_x && self.scroll_x > 0 {
            self.scroll_x = self.scroll_x.saturating_sub(2);
        } else if px > right_x {
            let max_cols = self
                .lines
                .get(self.cursor_line)
                .map(|l| prefix_display_cols(l, l.chars().count()))
                .unwrap_or(0);
            let max_sx = max_cols.saturating_sub(vm.visible_cols.saturating_sub(2));
            if self.scroll_x < max_sx {
                self.scroll_x = (self.scroll_x + 2).min(max_sx);
            }
        }
        let Some((line, col)) = self.hit_to_pos(px, py, true) else {
            return false;
        };
        if self.anchor.is_none() {
            self.anchor = Some((self.cursor_line, self.cursor_col));
        }
        let changed = self.cursor_line != line || self.cursor_col != col;
        self.cursor_line = line;
        self.cursor_col = col;
        self.normalize_anchor();
        changed
    }

    /// Scrolls vertically by signed delta lines without snapping back to caret.
    pub(in crate::inspector) fn scroll_lines(&mut self, delta: isize, visible_rows: usize) -> bool {
        let prev = self.scroll_y;
        let max_scroll = self.lines.len().saturating_sub(visible_rows.max(1));
        let next = if delta < 0 {
            prev.saturating_sub(delta.unsigned_abs())
        } else {
            (prev + delta as usize).min(max_scroll)
        };
        self.scroll_y = next;
        self.follow_cursor = false;
        next != prev
    }

    /// Scrolls horizontally by signed display columns (`Shift+Wheel`) without
    /// snapping back to the caret.
    pub(in crate::inspector) fn scroll_cols(&mut self, delta: isize) -> bool {
        let prev = self.scroll_x;
        let next = if delta < 0 {
            prev.saturating_sub(delta.unsigned_abs())
        } else {
            let max_len = self
                .lines
                .iter()
                .map(|l| prefix_display_cols(l, l.chars().count()))
                .max()
                .unwrap_or(0);
            let vis = self.view_metrics.map(|m| m.visible_cols).unwrap_or(40);
            let max_sx = max_len.saturating_sub(vis.saturating_sub(4));
            (prev + delta as usize).min(max_sx)
        };
        self.scroll_x = next;
        self.follow_cursor = false;
        next != prev
    }

    /// Sets vertical scroll position directly (e.g. from scrollbar drag).
    pub(in crate::inspector) fn set_scroll_y(&mut self, y: usize, visible_rows: usize) -> bool {
        let max_scroll = self.lines.len().saturating_sub(visible_rows.max(1));
        let next = y.min(max_scroll);
        let changed = next != self.scroll_y;
        self.scroll_y = next;
        self.follow_cursor = false;
        changed
    }

    fn selected_line_bounds(&self) -> (usize, usize) {
        if let Some(((sl, _), (el, ec))) = self.selection_range() {
            let last = if ec == 0 && el > sl { el - 1 } else { el };
            (sl, last)
        } else {
            (self.cursor_line, self.cursor_line)
        }
    }

    fn char_at_cursor(&self) -> Option<char> {
        self.lines
            .get(self.cursor_line)?
            .chars()
            .nth(self.cursor_col)
    }

    fn char_before_cursor(&self) -> Option<char> {
        if self.cursor_col == 0 {
            return None;
        }
        self.lines
            .get(self.cursor_line)?
            .chars()
            .nth(self.cursor_col - 1)
    }

    /// Returns the cached matching `()` / `{}` / `[]` partner for a bracket at
    /// or immediately before the caret (O(1) steady-frame hit; zero allocations).
    pub(in crate::inspector) fn matching_bracket_cached(&mut self) -> Option<BracketPair> {
        if let Some((rev, cl, cc, res)) = self.bracket_cache
            && rev == self.edit_rev
            && cl == self.cursor_line
            && cc == self.cursor_col
        {
            return res;
        }
        let res = self.matching_bracket();
        self.bracket_cache = Some((self.edit_rev, self.cursor_line, self.cursor_col, res));
        res
    }
}
