//! Live in-place `.ent` / `.esn` / `.replay` code editor for Entelechy Studio.
//!
//! Combines a zero-dependency UTF-8 / wide-CJK-accurate text engine (selection,
//! mouse drag / double-click / triple-click, smart coalesced undo/redo, auto-indent,
//! auto-closing pairs, block indent/dedent, comment toggle, line duplication &
//! movement, matching bracket glow, and in-buffer `Ctrl+F` highlights) with
//! Entelechy's atomic multi-document hot-swap invariant.

#[cfg(feature = "documents")]
use std::path::PathBuf;

use entelechy_kernel::clock::now as clock_now;
use entelechy_session::Session;
use entelechy_stage::hud;

use crate::theme::{ThemePalette, scale_alpha};

use super::Rect;
use super::code_view::fnv_str;
use super::render::{blend_rect_argb, draw_tapered_v};
use super::syntax::{
    SyntaxMode, char_display_cols, display_col_to_char_col, draw_highlighted_line_mode,
    is_word_char, prefix_display_cols,
};

const MAX_UNDO_STEPS: usize = 128;
const MAX_UNDO_BYTES: usize = 8 * 1024 * 1024;
const MIN_UNDO_STEPS: usize = 8;
const BRACKET_SCAN_MAX_LINES: usize = 500;

type BracketPair = ((usize, usize), (usize, usize));
type SearchMatch = (usize, usize, usize);
type SearchCache = (u64, u64, Vec<SearchMatch>);

#[derive(Clone, Debug)]
struct UndoSnapshot {
    lines: Vec<String>,
    bytes: usize,
    cursor_line: usize,
    cursor_col: usize,
    anchor: Option<(usize, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UndoGroup {
    None,
    Typing(usize),
    Deleting(usize),
}

/// Cached viewport geometry for pixel-exact mouse caret placement, drag
/// selection, edge auto-scroll, and clickable diagnostic ribbons.
#[derive(Clone, Copy, Debug)]
pub(super) struct EditorViewMetrics {
    pub(super) ox: u32,
    pub(super) oy: u32,
    pub(super) text_x: u32,
    pub(super) text_y: u32,
    pub(super) line_h: u32,
    pub(super) char_w: u32,
    pub(super) visible_rows: usize,
    pub(super) visible_cols: usize,
    pub(super) ribbon_rect: Option<Rect>,
    pub(super) scrollbar_x: u32,
    pub(super) scrollbar_y: u32,
    pub(super) scrollbar_h: u32,
}

/// Active in-place multiline code editing buffer inside `CAPSULE`.
#[derive(Clone, Debug)]
pub(super) struct CodeEditor {
    /// Relative capsule document path (`scene.esn`, `kernels/paint.ent`, ...).
    pub(super) relative: String,
    /// True when editing the active root scene `.esn` document.
    pub(super) is_root_scene: bool,
    /// Document syntax & editing behavior mode (`Code`, `Json`, `Csv`, `Plain`).
    pub(super) syntax_mode: SyntaxMode,
    /// Last saved/live baseline lines for O(N) live gutter diff markers.
    base_lines: Vec<String>,
    /// FNV hash of the live baseline content for O(1) zero-alloc `sync_external`.
    base_content_hash: u64,
    /// Current editable line buffer (always non-empty).
    pub(super) lines: Vec<String>,
    /// Monotonic edit revision bumped on every buffer change for O(1) caches.
    edit_rev: u64,
    /// Cached per-line modified flags vs `base_lines` (prefix/suffix + LCS diff).
    diff_modified: Vec<bool>,
    /// Cached count of modified/added lines relative to `base_lines`.
    diff_changed: usize,
    /// Cached count of deleted lines relative to `base_lines`.
    diff_removed: usize,
    /// Set whenever `lines` or `base_lines` changes so diff recomputes lazily once.
    diff_stale: bool,
    /// Cached in-buffer `Ctrl+F` matches `(edit_rev, query_hash, matches)`.
    search_cache: Option<SearchCache>,
    /// Cached matching bracket `(edit_rev, cursor_line, cursor_col, pair)`.
    bracket_cache: Option<(u64, usize, usize, Option<BracketPair>)>,
    /// Tracked byte size of snapshots stored in `undo` for bounded RAM on huge files.
    undo_bytes: usize,
    /// 0-based cursor line index.
    pub(super) cursor_line: usize,
    /// 0-based cursor scalar column index.
    pub(super) cursor_col: usize,
    /// Optional selection anchor `(line, char_col)`. Always `None` when equal to caret.
    pub(super) anchor: Option<(usize, usize)>,
    /// First visible line index (vertical scroll).
    pub(super) scroll_y: usize,
    /// First visible display column (horizontal scroll).
    pub(super) scroll_x: usize,
    /// Only scroll the viewport to keep caret visible after keyboard/jump actions
    /// so mouse-wheel and scrollbar browsing never snap back to the caret.
    pub(super) follow_cursor: bool,
    undo: Vec<UndoSnapshot>,
    redo: Vec<UndoSnapshot>,
    undo_group: UndoGroup,
    /// 1-based line number extracted from the latest refused compiler diagnostic.
    pub(super) error_line: Option<usize>,
    /// Optional 1-based column number extracted from the latest refused diagnostic.
    pub(super) error_col: Option<usize>,
    /// Concise compiler diagnostic message displayed in the inline error ribbon.
    pub(super) error_msg: Option<String>,
    /// Brief confirmation or warning banner in the inline status ribbon.
    pub(super) status_ok: Option<String>,
    /// True when the status ribbon carries a cautionary notice (amber tint).
    pub(super) status_warn: bool,
    /// True after the first `Escape` / `[close]` on a dirty buffer.
    pub(super) warn_discard: bool,
    /// Cached viewport metrics from the latest render pass.
    pub(super) view_metrics: Option<EditorViewMetrics>,
}

impl CodeEditor {
    /// Opens an editable buffer initialized from `content`.
    pub(super) fn open(relative: String, is_root_scene: bool, content: &str) -> Self {
        let lines = split_lines_owned(content);
        let base_content_hash = fnv_str(content);
        let syntax_mode = SyntaxMode::for_path(&relative);
        Self {
            relative,
            is_root_scene,
            syntax_mode,
            base_lines: lines.clone(),
            base_content_hash,
            diff_modified: vec![false; lines.len()],
            diff_changed: 0,
            diff_removed: 0,
            diff_stale: false,
            edit_rev: 1,
            search_cache: None,
            bracket_cache: None,
            undo_bytes: 0,
            lines,
            cursor_line: 0,
            cursor_col: 0,
            anchor: None,
            scroll_y: 0,
            scroll_x: 0,
            follow_cursor: true,
            undo: Vec::new(),
            redo: Vec::new(),
            undo_group: UndoGroup::None,
            error_line: None,
            error_col: None,
            error_msg: None,
            status_ok: None,
            status_warn: false,
            warn_discard: false,
            view_metrics: None,
        }
    }

    /// Returns `true` when the buffer differs from the last committed live document.
    /// O(1) when the diff cache is fresh; exact comparison when stale.
    #[inline]
    pub(super) fn is_dirty(&self) -> bool {
        if !self.diff_stale && self.diff_modified.len() == self.lines.len() {
            return self.diff_changed > 0 || self.diff_removed > 0;
        }
        self.lines != self.base_lines
    }

    /// Returns `(changed_or_added_lines, removed_lines)` relative to `base_lines`
    /// using prefix/suffix-stripped LCS line diffing so inserting or deleting a
    /// line never shifts false diff markers onto unchanged lines below.
    pub(super) fn diff_counts(&mut self) -> (usize, usize) {
        self.ensure_diff_fresh();
        (self.diff_changed, self.diff_removed)
    }

    /// Returns `true` when line `idx` was added or modified relative to `base_lines`.
    #[cfg(test)]
    #[inline]
    pub(super) fn line_is_modified(&mut self, idx: usize) -> bool {
        self.ensure_diff_fresh();
        self.diff_modified.get(idx).copied().unwrap_or(false)
    }

    #[inline]
    pub(super) fn mark_diff_stale(&mut self) {
        self.diff_stale = true;
        self.edit_rev = self.edit_rev.wrapping_add(1);
    }

    fn ensure_diff_fresh(&mut self) {
        if !self.diff_stale && self.diff_modified.len() == self.lines.len() {
            return;
        }
        self.diff_stale = false;
        let (flags, removed) = compute_line_diff(&self.base_lines, &self.lines);
        self.diff_changed = flags.iter().filter(|&&m| m).count();
        self.diff_modified = flags;
        self.diff_removed = removed;
    }

    /// Concise header selection telemetry (`"4ch"` or `"3L · 42ch"`), if selected.
    pub(super) fn selection_summary(&self) -> Option<String> {
        let ((sl, sc), (el, ec)) = self.selection_range()?;
        if sl == el {
            let chars = ec.saturating_sub(sc);
            Some(format!("{chars}ch"))
        } else {
            let line_span = el - sl + 1;
            let mut chars = self
                .lines
                .get(sl)
                .map_or(0, |l| l.chars().count().saturating_sub(sc));
            for l in (sl + 1)..el {
                chars += 1 + self.lines.get(l).map_or(0, |s| s.chars().count());
            }
            chars += 1 + ec;
            Some(format!("{line_span}L · {chars}ch"))
        }
    }

    /// Serializes the full editable buffer back to LF-delimited text.
    pub(super) fn text(&self) -> String {
        self.lines.join("\n")
    }

    /// Returns ordered selection bounds `((start_line, start_col), (end_line, end_col))`
    /// when a non-empty selection is active.
    pub(super) fn selection_range(&self) -> Option<((usize, usize), (usize, usize))> {
        let a = self.anchor?;
        let b = (self.cursor_line, self.cursor_col);
        if a == b {
            None
        } else if a < b {
            Some((a, b))
        } else {
            Some((b, a))
        }
    }

    /// Returns the currently selected text, if any.
    pub(super) fn selected_text(&self) -> Option<String> {
        let ((sl, sc), (el, ec)) = self.selection_range()?;
        if sl == el {
            let line = self.lines.get(sl)?;
            let b0 = char_to_byte(line, sc);
            let b1 = char_to_byte(line, ec);
            return Some(line[b0..b1].to_owned());
        }
        let mut out = String::new();
        for l in sl..=el {
            let Some(line) = self.lines.get(l) else {
                break;
            };
            if l == sl {
                let b0 = char_to_byte(line, sc);
                out.push_str(&line[b0..]);
            } else if l == el {
                out.push('\n');
                let b1 = char_to_byte(line, ec);
                out.push_str(&line[..b1]);
            } else {
                out.push('\n');
                out.push_str(line);
            }
        }
        Some(out)
    }

    /// Copies the active selection, or the current line (with trailing newline)
    /// when no selection is active.
    pub(super) fn copy_selection_or_line(&self) -> String {
        if let Some(sel) = self.selected_text() {
            return sel;
        }
        let line = self
            .lines
            .get(self.cursor_line)
            .map(String::as_str)
            .unwrap_or("");
        format!("{line}\n")
    }

    /// Cuts the active selection, or the entire current line when no selection is active.
    pub(super) fn cut_selection_or_line(&mut self) -> String {
        self.clamp_cursor();
        self.break_undo_group();
        if let Some(sel) = self.selected_text() {
            self.push_undo_snapshot();
            self.delete_selection_inner();
            self.follow_cursor = true;
            return sel;
        }
        let removed = self.lines[self.cursor_line].clone();
        self.push_undo_snapshot();
        if self.lines.len() > 1 {
            self.lines.remove(self.cursor_line);
            if self.cursor_line >= self.lines.len() {
                self.cursor_line = self.lines.len() - 1;
            }
            self.cursor_col = self
                .cursor_col
                .min(self.lines[self.cursor_line].chars().count());
        } else {
            self.lines[0].clear();
            self.cursor_col = 0;
        }
        self.anchor = None;
        self.follow_cursor = true;
        format!("{removed}\n")
    }

    /// Marks the current buffer as clean against the live workspace after an
    /// atomic batch commit succeeds.
    pub(super) fn mark_committed(&mut self, status: String) {
        self.base_lines = self.lines.clone();
        self.base_content_hash = fnv_str(&self.text());
        self.diff_modified = vec![false; self.lines.len()];
        self.diff_changed = 0;
        self.diff_removed = 0;
        self.diff_stale = false;
        self.error_line = None;
        self.error_col = None;
        self.error_msg = None;
        self.status_ok = Some(status);
        self.status_warn = false;
        self.warn_discard = false;
    }

    /// Records a compiler refusal on this buffer, positioning the caret on the
    /// reported `(line, col)` when available.
    pub(super) fn set_error(&mut self, err: String) {
        let (line, col) = parse_diagnostic_location(&err);
        self.error_line = line;
        self.error_col = col;
        self.error_msg = Some(err);
        self.status_ok = None;
        self.status_warn = false;
        self.warn_discard = false;
        if let Some(err_l) = line
            && err_l >= 1
        {
            self.jump_to_line_col(err_l, col);
        }
    }

    /// Synchronizes an external update (e.g. from an AI Agent via Creation
    /// Protocol or `:opt`) without clobbering unsaved human edits.
    /// Strictly O(1) and zero-allocation on steady frames via `content_hash`.
    pub(super) fn sync_external(&mut self, live_content: &str, content_hash: u64) -> bool {
        if content_hash == self.base_content_hash {
            return false;
        }
        self.base_content_hash = content_hash;
        let next_base = split_lines_owned(live_content);
        if next_base == self.base_lines {
            return false;
        }
        if !self.is_dirty() {
            self.lines = next_base.clone();
            self.base_lines = next_base;
            self.diff_modified = vec![false; self.lines.len()];
            self.diff_changed = 0;
            self.diff_removed = 0;
            self.diff_stale = false;
            self.edit_rev = self.edit_rev.wrapping_add(1);
            self.anchor = None;
            self.undo.clear();
            self.undo_bytes = 0;
            self.redo.clear();
            self.undo_group = UndoGroup::None;
            self.clamp_cursor();
            true
        } else {
            self.base_lines = next_base;
            self.diff_stale = true;
            self.status_ok =
                Some("updated externally · Ctrl+S applies yours · revert reloads".to_owned());
            self.status_warn = true;
            true
        }
    }

    /// Places the caret at a 1-based line (and optional 1-based column),
    /// centering the viewport cleanly around it.
    pub(super) fn jump_to_line_col(&mut self, line_1based: usize, col_1based: Option<usize>) {
        self.clamp_cursor();
        self.cursor_line = line_1based
            .saturating_sub(1)
            .min(self.lines.len().saturating_sub(1));
        let line_len = self.lines[self.cursor_line].chars().count();
        self.cursor_col = col_1based.map_or(0, |c| c.saturating_sub(1).min(line_len));
        self.anchor = None;
        self.break_undo_group();
        if let Some(vm) = self.view_metrics {
            let half = vm.visible_rows / 2;
            let max_scroll = self.lines.len().saturating_sub(vm.visible_rows.max(1));
            self.scroll_y = self.cursor_line.saturating_sub(half).min(max_scroll);
        } else {
            self.scroll_y = self.cursor_line.saturating_sub(4);
        }
        self.follow_cursor = true;
    }

    /// Jumps to a node definition (`node <id>`) inside a `.esn` document if found,
    /// tolerating arbitrary spacing between `node`, `<id>`, and `:` / `{`.
    pub(super) fn jump_to_node_decl(&mut self, node_id: &str) {
        if let Some((idx, _)) = self.lines.iter().enumerate().find(|(_, l)| {
            let Some(rest) = l.trim_start().strip_prefix("node") else {
                return false;
            };
            if !rest.starts_with(char::is_whitespace) {
                return false;
            }
            let after_ws = rest.trim_start();
            let Some(after_id) = after_ws.strip_prefix(node_id) else {
                return false;
            };
            after_id.is_empty()
                || after_id.starts_with(':')
                || after_id.starts_with('{')
                || after_id.starts_with(char::is_whitespace)
        }) {
            self.jump_to_line_col(idx + 1, Some(1));
        }
    }

    /// Jumps to and selects a search match `(line_idx, start_char_col, char_len)`.
    pub(super) fn jump_to_match(&mut self, line_idx: usize, start_col: usize, char_len: usize) {
        self.clamp_cursor();
        if line_idx >= self.lines.len() {
            return;
        }
        let max_c = self.lines[line_idx].chars().count();
        let s = start_col.min(max_c);
        let e = (start_col + char_len).min(max_c);
        self.cursor_line = line_idx;
        self.anchor = (e > s).then_some((line_idx, s));
        self.cursor_col = e;
        self.break_undo_group();
        if let Some(vm) = self.view_metrics {
            let half = vm.visible_rows / 2;
            let max_scroll = self.lines.len().saturating_sub(vm.visible_rows.max(1));
            self.scroll_y = line_idx.saturating_sub(half).min(max_scroll);
        } else {
            self.scroll_y = line_idx.saturating_sub(4);
        }
        self.follow_cursor = true;
    }

    /// Returns cached case-insensitive matches `(line_idx, start_char_col, char_len)`
    /// for `query_lower`, recomputing only when `edit_rev` or query text changes.
    pub(super) fn cached_matches(&mut self, query_lower: &str) -> &[(usize, usize, usize)] {
        if query_lower.is_empty() {
            return &[];
        }
        let qh = fnv_str(query_lower);
        let hit = self
            .search_cache
            .as_ref()
            .is_some_and(|(rev, h, _)| *rev == self.edit_rev && *h == qh);
        if !hit {
            let computed = self.find_all_matches(query_lower);
            self.search_cache = Some((self.edit_rev, qh, computed));
        }
        self.search_cache
            .as_ref()
            .map_or(&[], |(_, _, v)| v.as_slice())
    }

    /// Finds every case-insensitive match `(line_idx, start_char_col, char_len)`
    /// inside the live edited buffer.
    pub(super) fn find_all_matches(&self, query_lower: &str) -> Vec<(usize, usize, usize)> {
        if query_lower.is_empty() {
            return Vec::new();
        }
        let q_chars: Vec<char> = query_lower.chars().collect();
        let q_len = q_chars.len();
        let mut out = Vec::new();
        for (l_idx, line) in self.lines.iter().enumerate() {
            if line.is_ascii() && query_lower.is_ascii() {
                let lb = line.as_bytes();
                let qb = query_lower.as_bytes();
                if qb.len() <= lb.len() {
                    let mut i = 0;
                    while i + qb.len() <= lb.len() {
                        if lb[i..i + qb.len()]
                            .iter()
                            .zip(qb.iter())
                            .all(|(a, b)| a.to_ascii_lowercase() == *b)
                        {
                            out.push((l_idx, i, qb.len()));
                            i += qb.len();
                        } else {
                            i += 1;
                        }
                    }
                }
            } else {
                let l_chars: Vec<char> = line.chars().flat_map(|c| c.to_lowercase()).collect();
                if l_chars.len() == line.chars().count() && q_len <= l_chars.len() {
                    let mut i = 0;
                    while i + q_len <= l_chars.len() {
                        if l_chars[i..i + q_len] == q_chars[..] {
                            out.push((l_idx, i, q_len));
                            i += q_len;
                        } else {
                            i += 1;
                        }
                    }
                } else {
                    let lower = line.to_lowercase();
                    let mut start_b = 0;
                    while let Some(pos) = lower[start_b..].find(query_lower) {
                        let abs_b = start_b + pos;
                        let col = lower[..abs_b].chars().count();
                        out.push((l_idx, col, q_len));
                        start_b = abs_b + query_lower.len().max(1);
                    }
                }
            }
        }
        out
    }

    #[inline]
    pub(super) fn break_undo_group(&mut self) {
        self.undo_group = UndoGroup::None;
    }

    fn push_undo_snapshot(&mut self) {
        let bytes = lines_heap_bytes(&self.lines);
        self.undo.push(UndoSnapshot {
            lines: self.lines.clone(),
            bytes,
            cursor_line: self.cursor_line,
            cursor_col: self.cursor_col,
            anchor: self.anchor,
        });
        self.undo_bytes = self.undo_bytes.saturating_add(bytes);
        while self.undo.len() > MAX_UNDO_STEPS
            || (self.undo.len() > MIN_UNDO_STEPS && self.undo_bytes > MAX_UNDO_BYTES)
        {
            let evicted = self.undo.remove(0);
            self.undo_bytes = self.undo_bytes.saturating_sub(evicted.bytes);
        }
        self.redo.clear();
        self.status_ok = None;
        self.status_warn = false;
        self.warn_discard = false;
        self.diff_stale = true;
        self.edit_rev = self.edit_rev.wrapping_add(1);
    }

    fn normalize_anchor(&mut self) {
        if self.anchor == Some((self.cursor_line, self.cursor_col)) {
            self.anchor = None;
        }
    }

    fn clamp_cursor(&mut self) {
        if self.lines.is_empty() {
            self.lines.push(String::new());
        }
        self.cursor_line = self.cursor_line.min(self.lines.len() - 1);
        let max_col = self.lines[self.cursor_line].chars().count();
        self.cursor_col = self.cursor_col.min(max_col);
        if let Some((al, ac)) = self.anchor {
            let cl = al.min(self.lines.len() - 1);
            let cc = ac.min(self.lines[cl].chars().count());
            self.anchor = (cl != self.cursor_line || cc != self.cursor_col).then_some((cl, cc));
        }
    }

    fn delete_selection_inner(&mut self) -> bool {
        let Some(((sl, sc), (el, ec))) = self.selection_range() else {
            self.anchor = None;
            return false;
        };
        if sl == el {
            let line = &mut self.lines[sl];
            let b0 = char_to_byte(line, sc);
            let b1 = char_to_byte(line, ec);
            line.replace_range(b0..b1, "");
        } else {
            let b0 = char_to_byte(&self.lines[sl], sc);
            let b1 = char_to_byte(&self.lines[el], ec);
            let mut merged = self.lines[sl][..b0].to_owned();
            merged.push_str(&self.lines[el][b1..]);
            self.lines.drain((sl + 1)..=el);
            self.lines[sl] = merged;
        }
        self.cursor_line = sl;
        self.cursor_col = sc;
        self.anchor = None;
        true
    }

    pub(super) fn ensure_cursor_visible(&mut self, visible_rows: usize, visible_cols: usize) {
        let vr = visible_rows.max(1);
        if self.cursor_line < self.scroll_y {
            self.scroll_y = self.cursor_line;
        } else if self.cursor_line >= self.scroll_y + vr {
            self.scroll_y = self.cursor_line + 1 - vr;
        }
        let max_scroll_y = self.lines.len().saturating_sub(vr);
        if self.scroll_y > max_scroll_y {
            self.scroll_y = max_scroll_y;
        }
        let vc = visible_cols.max(8);
        let cur_disp = prefix_display_cols(&self.lines[self.cursor_line], self.cursor_col);
        if cur_disp < self.scroll_x {
            self.scroll_x = cur_disp;
        } else if cur_disp >= self.scroll_x + vc {
            self.scroll_x = cur_disp + 1 - vc;
        }
    }

    /// Inserts arbitrary single- or multi-line UTF-8 text (e.g. paste or IME),
    /// replacing any active selection.
    pub(super) fn insert_text(&mut self, raw: &str) {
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
    pub(super) fn type_text(&mut self, raw: &str) {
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
    pub(super) fn newline(&mut self) {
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
    pub(super) fn indent_tab(&mut self, dedent: bool) {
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
    pub(super) fn insert_tab(&mut self) {
        self.indent_tab(false);
    }

    /// Toggles `// ` comments across the current line or all selected lines
    /// (code documents only; no-op for JSON/CSV/TXT so data syntax stays intact).
    pub(super) fn toggle_comment(&mut self) {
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
    pub(super) fn duplicate_selection_or_line(&mut self) {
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
    pub(super) fn move_lines(&mut self, up: bool) {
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
    pub(super) fn backspace(&mut self, by_word: bool) {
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
    pub(super) fn delete(&mut self, by_word: bool) {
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

    pub(super) fn select_all(&mut self) {
        self.clamp_cursor();
        self.break_undo_group();
        self.anchor = Some((0, 0));
        self.cursor_line = self.lines.len() - 1;
        self.cursor_col = self.lines[self.cursor_line].chars().count();
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(super) fn move_left(&mut self, extend: bool) {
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

    pub(super) fn move_right(&mut self, extend: bool) {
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

    pub(super) fn move_word_left(&mut self, extend: bool) {
        self.prepare_move(extend);
        self.move_word_left_inner();
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(super) fn move_word_right(&mut self, extend: bool) {
        self.prepare_move(extend);
        self.move_word_right_inner();
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(super) fn move_up(&mut self, delta: usize, extend: bool) {
        self.prepare_move(extend);
        let target_disp = prefix_display_cols(&self.lines[self.cursor_line], self.cursor_col);
        self.cursor_line = self.cursor_line.saturating_sub(delta);
        self.cursor_col = display_col_to_char_col(&self.lines[self.cursor_line], target_disp);
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(super) fn move_down(&mut self, delta: usize, extend: bool) {
        self.prepare_move(extend);
        let target_disp = prefix_display_cols(&self.lines[self.cursor_line], self.cursor_col);
        self.cursor_line = (self.cursor_line + delta).min(self.lines.len().saturating_sub(1));
        self.cursor_col = display_col_to_char_col(&self.lines[self.cursor_line], target_disp);
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    /// Smart Home: jumps to first non-whitespace column, or column 0 if already
    /// at/before it.
    pub(super) fn move_home(&mut self, extend: bool) {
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

    pub(super) fn move_end(&mut self, extend: bool) {
        self.prepare_move(extend);
        self.cursor_col = self.lines[self.cursor_line].chars().count();
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(super) fn move_doc_start(&mut self, extend: bool) {
        self.prepare_move(extend);
        self.cursor_line = 0;
        self.cursor_col = 0;
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(super) fn move_doc_end(&mut self, extend: bool) {
        self.prepare_move(extend);
        self.cursor_line = self.lines.len() - 1;
        self.cursor_col = self.lines[self.cursor_line].chars().count();
        self.normalize_anchor();
        self.follow_cursor = true;
    }

    pub(super) fn undo(&mut self) -> bool {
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

    pub(super) fn redo(&mut self) -> bool {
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

    pub(super) fn revert(&mut self) {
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
    pub(super) fn click_at(&mut self, px: u32, py: u32, extend: bool) -> bool {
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
    pub(super) fn select_word_at(&mut self, px: u32, py: u32) -> bool {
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
    pub(super) fn select_line_at(&mut self, px: u32, py: u32) -> bool {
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
    pub(super) fn drag_select_to(&mut self, px: u32, py: u32) -> bool {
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
    pub(super) fn scroll_lines(&mut self, delta: isize, visible_rows: usize) -> bool {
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
    pub(super) fn scroll_cols(&mut self, delta: isize) -> bool {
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
    pub(super) fn set_scroll_y(&mut self, y: usize, visible_rows: usize) -> bool {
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
    pub(super) fn matching_bracket_cached(&mut self) -> Option<BracketPair> {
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

    /// Zero-allocation matching `()` / `{}` / `[]` scanner skipping strings and
    /// `//` line comments (and ignoring brackets that start inside strings or comments).
    pub(super) fn matching_bracket(&self) -> Option<BracketPair> {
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

    /// Atomically compiles, validates, writes, and hot-swaps this buffer into
    /// `session`. Leaves the live world untouched if compilation fails.
    pub(super) fn apply_to_session(&mut self, session: &mut Session) -> Result<String, String> {
        self.warn_discard = false;
        if !self.is_dirty() && self.error_msg.is_none() {
            let msg = format!("{} already up to date", self.relative);
            self.status_ok = Some(msg.clone());
            self.status_warn = false;
            return Ok(msg);
        }
        let started = clock_now();
        let next_text = self.text();
        #[cfg(feature = "documents")]
        let outcome: Result<String, String> = if self.is_root_scene {
            session.apply_scene_text(&next_text).map(|_| {
                let ms_tag = started
                    .map(|t| format!(" · {:.1} ms", t.elapsed().as_secs_f32() * 1000.0))
                    .unwrap_or_default();
                format!("hot-swapped {}{ms_tag}", self.relative)
            })
        } else {
            let base_dir = session
                .root()
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."));
            let target_path = base_dir.join(&self.relative);
            session
                .apply_document_text(&target_path, &next_text)
                .map(|()| {
                    let ms_tag = started
                        .map(|t| format!(" · {:.1} ms", t.elapsed().as_secs_f32() * 1000.0))
                        .unwrap_or_default();
                    format!("hot-swapped {}{ms_tag}", self.relative)
                })
        };
        #[cfg(not(feature = "documents"))]
        let outcome: Result<String, String> = {
            let _ = (session, next_text, started);
            Err("live document editing is unavailable in bundle-only builds".to_owned())
        };

        match outcome {
            Ok(msg) => {
                self.mark_committed(msg.clone());
                Ok(msg)
            }
            Err(err) => {
                self.set_error(err.clone());
                Err(err)
            }
        }
    }

    /// Resolves this editor's absolute/workspace path inside `session`.
    #[cfg(feature = "documents")]
    pub(super) fn target_path(&self, session: &Session) -> PathBuf {
        if self.is_root_scene {
            session.root().to_path_buf()
        } else {
            let base_dir = session
                .root()
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."));
            base_dir.join(&self.relative)
        }
    }

    /// Renders the frosted multiline live code editor viewport with per-token
    /// syntax highlighting, selection, zero-alloc cached search highlights,
    /// matching brackets, indent guides, diff gutter, error column underline,
    /// and diagnostic ribbon. Returns `(search_total, search_current)`.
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
        search_query_lower: &str,
        search_match_idx: usize,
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

fn split_lines_owned(content: &str) -> Vec<String> {
    let mut lines: Vec<String> = content
        .split('\n')
        .map(|l| l.trim_end_matches('\r').to_owned())
        .collect();
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

/// Computes `(per_line_modified, removed_count)` between `base` and `cur`
/// using O(N) common prefix/suffix stripping plus bounded LCS DP for scattered
/// edits so inserting a line never highlights unchanged trailing lines.
fn compute_line_diff(base: &[String], cur: &[String]) -> (Vec<bool>, usize) {
    let mut flags = vec![false; cur.len()];
    let mut p = 0usize;
    let min_len = base.len().min(cur.len());
    while p < min_len && base[p] == cur[p] {
        p += 1;
    }
    let mut b_end = base.len();
    let mut c_end = cur.len();
    while b_end > p && c_end > p && base[b_end - 1] == cur[c_end - 1] {
        b_end -= 1;
        c_end -= 1;
    }
    let m = b_end - p;
    let n = c_end - p;
    if m == 0 {
        for flag in &mut flags[p..c_end] {
            *flag = true;
        }
        return (flags, 0);
    }
    if n == 0 {
        return (flags, m);
    }
    if m.saturating_mul(n) <= 40_000 {
        let cols = n + 1;
        let mut dp = vec![0u32; (m + 1) * cols];
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                dp[i * cols + j] = if base[p + i] == cur[p + j] {
                    dp[(i + 1) * cols + (j + 1)] + 1
                } else {
                    dp[(i + 1) * cols + j].max(dp[i * cols + (j + 1)])
                };
            }
        }
        let lcs = dp[0] as usize;
        let mut i = 0usize;
        let mut j = 0usize;
        while i < m && j < n {
            if base[p + i] == cur[p + j] {
                i += 1;
                j += 1;
            } else if dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)] {
                i += 1;
            } else {
                flags[p + j] = true;
                j += 1;
            }
        }
        while j < n {
            flags[p + j] = true;
            j += 1;
        }
        return (flags, m.saturating_sub(lcs));
    }
    // O(m + n) fallback for massive pasted diffs.
    let mut base_counts = std::collections::HashMap::<&str, usize>::with_capacity(m);
    for line in &base[p..b_end] {
        *base_counts.entry(line.as_str()).or_insert(0) += 1;
    }
    let mut matched = 0usize;
    for j in 0..n {
        if let Some(cnt) = base_counts.get_mut(cur[p + j].as_str())
            && *cnt > 0
        {
            *cnt -= 1;
            matched += 1;
        } else {
            flags[p + j] = true;
        }
    }
    (flags, m.saturating_sub(matched))
}

fn char_to_byte(s: &str, col: usize) -> usize {
    s.char_indices()
        .nth(col)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

const fn opening_pair_for_mode(ch: char, mode: SyntaxMode) -> Option<char> {
    match (mode, ch) {
        (SyntaxMode::Code, '(') => Some(')'),
        (SyntaxMode::Code | SyntaxMode::Json, '[') => Some(']'),
        (SyntaxMode::Code | SyntaxMode::Json, '{') => Some('}'),
        (SyntaxMode::Code | SyntaxMode::Json, '"') => Some('"'),
        _ => None,
    }
}

fn strip_one_indent(line: &mut String) -> usize {
    if line.starts_with('\t') {
        line.remove(0);
        return 1;
    }
    let spaces = line.bytes().take(4).take_while(|&b| b == b' ').count();
    if spaces > 0 {
        line.drain(..spaces);
    }
    spaces
}

fn lines_heap_bytes(lines: &[String]) -> usize {
    lines.iter().map(|s| s.len() + 24).sum()
}

/// Counts unescaped `"` quotes strictly before `char_col` on `line` (ignoring `//` comments).
fn unescaped_quotes_before(line: &str, char_col: usize) -> usize {
    let mut count = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let mut prev_slash = false;
    for (idx, c) in line.chars().enumerate() {
        if idx >= char_col {
            break;
        }
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
                count += 1;
            }
            prev_slash = false;
        } else {
            if c == '/' && prev_slash {
                break;
            }
            prev_slash = c == '/';
            if c == '"' {
                in_str = true;
                count += 1;
            }
        }
    }
    count
}

/// Returns `true` when `char_col` on `line` lies inside a string literal or `//` comment.
fn pos_in_string_or_comment(line: &str, char_col: usize) -> bool {
    let mut in_str = false;
    let mut esc = false;
    let mut prev_slash = false;
    for (idx, c) in line.chars().enumerate() {
        if idx == char_col {
            return in_str;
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
        } else {
            if c == '/' && prev_slash {
                return true;
            }
            prev_slash = c == '/';
            if c == '"' {
                in_str = true;
            }
        }
    }
    in_str
}

/// Extracts a 1-based `(line, Option<col>)` source location from typical
/// Entelechy compiler diagnostics (`1:1: ...`, `scene.esn:12:5: ...`, `line 12`).
pub(super) fn parse_diagnostic_location(diag: &str) -> (Option<usize>, Option<usize>) {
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
            && let Ok(l) = lead_digits.parse::<usize>()
            && l >= 1
        {
            let c = col_digits.parse::<usize>().ok().filter(|&n| n >= 1);
            return (Some(l), c);
        }
    }
    // Pattern 1: `<file>:<line>:<col>:` or `:<line>:`
    let bytes = diag.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b':' {
            let rest = &diag[i + 1..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty()
                && rest[digits.len()..].starts_with(':')
                && let Ok(l) = digits.parse::<usize>()
                && l >= 1
            {
                let after = &rest[digits.len() + 1..];
                let col_digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
                let c = if !col_digits.is_empty() {
                    col_digits.parse::<usize>().ok().filter(|&n| n >= 1)
                } else {
                    None
                };
                return (Some(l), c);
            }
        }
    }
    // Pattern 2: `line <N>` (optional `col <M>` / `column <M>`).
    let lower = diag.to_ascii_lowercase();
    if let Some(pos) = lower.find("line ") {
        let rest = &lower[pos + 5..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty()
            && let Ok(l) = digits.parse::<usize>()
            && l >= 1
        {
            let col = lower
                .find("col ")
                .map(|p| &lower[p + 4..])
                .or_else(|| lower.find("column ").map(|p| &lower[p + 7..]))
                .and_then(|r| {
                    let cd: String = r.chars().take_while(|c| c.is_ascii_digit()).collect();
                    cd.parse::<usize>().ok().filter(|&n| n >= 1)
                });
            return (Some(l), col);
        }
    }
    (None, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_editor_typing_auto_indent_diff_undo_redo_and_diag_parse() {
        let mut ed = CodeEditor::open("scene.esn".into(), true, "node a: kernel {\n}");
        assert!(!ed.is_dirty());
        ed.move_end(false);
        ed.newline();
        ed.insert_text("domain = vec2(8, 8);");
        assert!(ed.is_dirty());
        assert_eq!(ed.lines[1], "    domain = vec2(8, 8);");
        assert!(ed.line_is_modified(1));
        assert!(!ed.line_is_modified(0));
        assert!(!ed.line_is_modified(2));
        assert_eq!(ed.diff_counts(), (1, 0));

        assert!(ed.undo());
        assert!(ed.undo());
        assert!(!ed.is_dirty());
        assert!(ed.redo());
        assert!(ed.redo());
        assert!(ed.is_dirty());

        ed.revert();
        assert!(!ed.is_dirty());

        assert_eq!(
            parse_diagnostic_location("scene.esn:14:7: unexpected token"),
            (Some(14), Some(7))
        );
        assert_eq!(
            parse_diagnostic_location("3:11: unknown symbol"),
            (Some(3), Some(11))
        );
        assert_eq!(
            parse_diagnostic_location("error on line 9 near `foo`"),
            (Some(9), None)
        );
        assert_eq!(parse_diagnostic_location("generic error"), (None, None));
    }

    #[test]
    fn code_editor_selection_pairs_comment_duplicate_move_and_brackets() {
        let mut ed = CodeEditor::open(
            "kernels/paint.ent".into(),
            false,
            "kernel paint {\n    let x = 1.0;\n    let y = 2.0;\n}",
        );
        // 1. Matching bracket from line 0 `{` to line 3 `}`.
        ed.cursor_line = 0;
        ed.cursor_col = 13;
        assert_eq!(ed.matching_bracket(), Some(((0, 13), (3, 0))));

        // 2. Smart Home jumps to indent column 4, then 0.
        ed.cursor_line = 1;
        ed.cursor_col = 10;
        ed.move_home(false);
        assert_eq!(ed.cursor_col, 4);
        ed.move_home(false);
        assert_eq!(ed.cursor_col, 0);

        // 3. Select lines 1..2 and toggle comment on & off.
        ed.anchor = Some((1, 0));
        ed.cursor_line = 2;
        ed.cursor_col = 10;
        ed.toggle_comment();
        assert_eq!(ed.lines[1], "    // let x = 1.0;");
        assert_eq!(ed.lines[2], "    // let y = 2.0;");
        ed.toggle_comment();
        assert_eq!(ed.lines[1], "    let x = 1.0;");
        assert_eq!(ed.lines[2], "    let y = 2.0;");

        // 4. Block indent & Shift+Tab dedent.
        ed.indent_tab(false);
        assert_eq!(ed.lines[1], "        let x = 1.0;");
        assert_eq!(ed.lines[2], "        let y = 2.0;");
        ed.indent_tab(true);
        assert_eq!(ed.lines[1], "    let x = 1.0;");
        assert_eq!(ed.lines[2], "    let y = 2.0;");

        // 5. Alt+Down moves line 1 below line 2.
        ed.anchor = None;
        ed.cursor_line = 1;
        ed.move_lines(false);
        assert_eq!(ed.lines[1], "    let y = 2.0;");
        assert_eq!(ed.lines[2], "    let x = 1.0;");
        assert_eq!(ed.cursor_line, 2);

        // 6. Ctrl+D duplicates line below.
        ed.duplicate_selection_or_line();
        assert_eq!(ed.lines[3], "    let x = 1.0;");
        assert_eq!(ed.cursor_line, 3);

        // 7. Auto-close pair + wrap selection + smart `{|}` Enter expansion.
        let mut ed2 = CodeEditor::open("a.ent".into(), false, "abc");
        ed2.select_all();
        ed2.type_text("(");
        assert_eq!(ed2.lines[0], "(abc)");
        assert_eq!(ed2.selected_text().as_deref(), Some("abc"));

        let mut ed3 = CodeEditor::open("b.ent".into(), false, "fn f() ");
        ed3.move_end(false);
        ed3.type_text("{");
        assert_eq!(ed3.lines[0], "fn f() {}");
        ed3.newline();
        assert_eq!(ed3.lines, vec!["fn f() {", "    ", "}"]);
        assert_eq!((ed3.cursor_line, ed3.cursor_col), (1, 4));
    }

    #[test]
    fn code_editor_coalesced_undo_scroll_isolation_and_search() {
        let mut ed = CodeEditor::open("a.ent".into(), false, "line0\nline1\nline2\nline3\nline4");
        // Typing a word coalesces into 1 undo step.
        ed.move_end(false);
        for ch in ["_", "f", "o", "o"] {
            ed.type_text(ch);
        }
        assert_eq!(ed.lines[0], "line0_foo");
        assert!(ed.undo());
        assert_eq!(ed.lines[0], "line0");

        // Scrolling by mouse wheel does NOT re-snap to cursor_line=0.
        assert!(ed.scroll_lines(2, 2));
        assert_eq!(ed.scroll_y, 2);
        assert!(!ed.follow_cursor);

        // In-editor search finds matches and selects target match cleanly.
        let matches = ed.find_all_matches("line");
        assert_eq!(matches.len(), 5);
        ed.jump_to_match(matches[3].0, matches[3].1, matches[3].2);
        assert_eq!(ed.cursor_line, 3);
        assert_eq!(ed.selected_text().as_deref(), Some("line"));
    }

    #[test]
    fn code_editor_boundary_hardening_brackets_quotes_narrow_retina_and_2000_line_perf() {
        // 1. Brackets inside strings and comments never trigger phantom matches;
        //    nested/sibling backward bracket matching finds exact partner with zero allocs.
        let src = "\
fn f() { let a = (1 + (2)); } // open (
let msg = \"hello (\";
";
        let mut ed = CodeEditor::open("k.ent".into(), false, src);
        // Caret on outer `)` at col 25 matches `(` at col 17 (NOT `(` at col 4 or col 22).
        ed.cursor_line = 0;
        ed.cursor_col = 25;
        assert_eq!(ed.matching_bracket(), Some(((0, 17), (0, 25))));
        // Caret on inner `)` at col 24 matches `(` at col 22.
        ed.cursor_col = 24;
        assert_eq!(ed.matching_bracket(), Some(((0, 22), (0, 24))));
        // Caret on `(` inside `// open (` comment produces None.
        ed.cursor_col = 38;
        assert_eq!(ed.matching_bracket(), None);
        // Caret on `(` inside `"hello ("` string literal produces None.
        ed.cursor_line = 1;
        ed.cursor_col = 17;
        assert_eq!(ed.matching_bracket(), None);

        // 2. Odd quote parity inside an open string inserts single `"` instead of `""`.
        let mut qed = CodeEditor::open("s.ent".into(), false, "let s = \"hello ");
        qed.move_end(false);
        qed.type_text("\"");
        assert_eq!(qed.lines[0], "let s = \"hello \"");

        // 3. Narrow viewport (1x & 2x Retina) with error col underline + selection + search
        //    + wide CJK never panics or underflows.
        let mut ned = CodeEditor::open("n.ent".into(), false, "let 光 = vec3(1.0, 2.0, 3.0);");
        ned.set_error("1:24: bad expr".into());
        ned.select_all();
        let pal = crate::theme::InspectorTheme::Soul.palette();
        for s in [1u32, 2u32] {
            let mut panel = hud::Panel::default();
            hud::reset_panel(&mut panel, 80 * s, 60 * s, 0, false, Some((0, 0)));
            let (st, sc) = ned.render(&mut panel, 0, 0, 0, 0, 36 * s, 28 * s, s, pal, "vec3", 0);
            assert_eq!((st, sc), (1, 1));
        }

        // 4. 2,000-line kernel render at 2x Retina with active `Ctrl+F` search + matching
        //    bracket + LCS diff stays well within steady-frame budget (O(1) cached hits).
        let mut big = String::with_capacity(96_000);
        big.push_str("kernel huge.k@1 {\n");
        for i in 0..1998 {
            big.push_str(&format!(
                "    let v{i} = vec3({i}.0, 0.5, 1.0) * sin(t); // comment {i}\n"
            ));
        }
        big.push_str("}\n");
        let big_hash = fnv_str(&big);
        let mut bed = CodeEditor::open("kernels/huge.ent".into(), false, &big);
        bed.cursor_line = 1;
        bed.cursor_col = 4;
        bed.type_text(" ");
        assert!(!bed.sync_external(&big, big_hash)); // O(1) hash hit!

        let mut panel = hud::Panel::default();
        hud::reset_panel(&mut panel, 1000, 900, 0, false, Some((0, 0)));
        // Warm caches once.
        let (tot, _) = bed.render(&mut panel, 0, 0, 0, 0, 1000, 900, 2, pal, "vec3", 0);
        assert_eq!(tot, 1998);

        let t0 = std::time::Instant::now();
        for frame in 0..20 {
            let _ = bed.sync_external(&big, big_hash);
            let _ = bed.render(&mut panel, 0, 0, 0, 0, 1000, 900, 2, pal, "vec3", frame);
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
        // Generous debug-mode ceiling (release runs ~0.15ms/frame).
        assert!(
            avg_ms < 25.0,
            "2000-line Retina editor steady frame too slow: {avg_ms:.2} ms"
        );

        // 5. JSON mode auto-closes `{}`/`[]`/`""` and matches brackets while keeping
        //    `Ctrl+/` a safe no-op; CSV and TXT modes never auto-insert stray brackets/quotes.
        let mut jed = CodeEditor::open("data/cfg.json".into(), false, "");
        jed.type_text("{");
        assert_eq!(jed.lines[0], "{}");
        jed.newline();
        assert_eq!(jed.lines, vec!["{", "    ", "}"]);
        jed.toggle_comment();
        assert_eq!(jed.lines[1], "    ");

        let mut ced = CodeEditor::open("data/table.csv".into(), false, "a,b");
        ced.move_end(false);
        ced.type_text("\"");
        assert_eq!(ced.lines[0], "a,b\"");
        ced.toggle_comment();
        assert_eq!(ced.lines[0], "a,b\"");

        let mut ted = CodeEditor::open("data/notes.txt".into(), false, "note (");
        ted.move_end(false);
        ted.newline();
        assert_eq!(ted.lines, vec!["note (", ""]);
    }
}
