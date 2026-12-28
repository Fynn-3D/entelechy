//! Minimalist Soul live code editor for the `CAPSULE` tab.
//!
//! Pure-Rust, zero-dependency, hardware-independent multi-line text buffer with
//! syntax highlighting, selection, smart auto-pairs, coalesced undo/redo,
//! live diff markers, and atomic session hot-reload.

mod editing;
mod render;
#[cfg(test)]
mod tests;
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
pub(in crate::inspector) struct EditorViewMetrics {
    pub(in crate::inspector) ox: u32,
    pub(in crate::inspector) oy: u32,
    pub(in crate::inspector) text_x: u32,
    pub(in crate::inspector) text_y: u32,
    pub(in crate::inspector) line_h: u32,
    pub(in crate::inspector) char_w: u32,
    pub(in crate::inspector) visible_rows: usize,
    pub(in crate::inspector) visible_cols: usize,
    pub(in crate::inspector) ribbon_rect: Option<Rect>,
    pub(in crate::inspector) scrollbar_x: u32,
    pub(in crate::inspector) scrollbar_y: u32,
    pub(in crate::inspector) scrollbar_h: u32,
}

/// Active in-place multiline code editing buffer inside `CAPSULE`.
#[derive(Clone, Debug)]
pub(in crate::inspector) struct CodeEditor {
    /// Relative capsule document path (`scene.esn`, `kernels/paint.ent`, ...).
    pub(in crate::inspector) relative: String,
    /// True when editing the active root scene `.esn` document.
    #[cfg_attr(not(feature = "documents"), allow(dead_code))]
    pub(in crate::inspector) is_root_scene: bool,
    /// Document syntax & editing behavior mode (`Code`, `Json`, `Csv`, `Plain`).
    pub(in crate::inspector) syntax_mode: SyntaxMode,
    /// Last saved/live baseline lines for O(N) live gutter diff markers.
    base_lines: Vec<String>,
    /// FNV hash of the live baseline content for O(1) zero-alloc `sync_external`.
    base_content_hash: u64,
    /// Current editable line buffer (always non-empty).
    pub(in crate::inspector) lines: Vec<String>,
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
    pub(in crate::inspector) cursor_line: usize,
    /// 0-based cursor scalar column index.
    pub(in crate::inspector) cursor_col: usize,
    /// Optional selection anchor `(line, char_col)`. Always `None` when equal to caret.
    pub(in crate::inspector) anchor: Option<(usize, usize)>,
    /// First visible line index (vertical scroll).
    pub(in crate::inspector) scroll_y: usize,
    /// First visible display column (horizontal scroll).
    pub(in crate::inspector) scroll_x: usize,
    /// Only scroll the viewport to keep caret visible after keyboard/jump actions
    /// so mouse-wheel and scrollbar browsing never snap back to the caret.
    pub(in crate::inspector) follow_cursor: bool,
    undo: Vec<UndoSnapshot>,
    redo: Vec<UndoSnapshot>,
    undo_group: UndoGroup,
    /// 1-based line number extracted from the latest refused compiler diagnostic.
    pub(in crate::inspector) error_line: Option<usize>,
    /// Optional 1-based column number extracted from the latest refused diagnostic.
    pub(in crate::inspector) error_col: Option<usize>,
    /// Concise compiler diagnostic message displayed in the inline error ribbon.
    pub(in crate::inspector) error_msg: Option<String>,
    /// Brief confirmation or warning banner in the inline status ribbon.
    pub(in crate::inspector) status_ok: Option<String>,
    /// True when the status ribbon carries a cautionary notice (amber tint).
    pub(in crate::inspector) status_warn: bool,
    /// True after the first `Escape` / `[close]` on a dirty buffer.
    pub(in crate::inspector) warn_discard: bool,
    /// Cached viewport metrics from the latest render pass.
    pub(in crate::inspector) view_metrics: Option<EditorViewMetrics>,
}

impl CodeEditor {
    /// Opens an editable buffer initialized from `content`.
    #[cfg_attr(not(feature = "documents"), allow(dead_code))]
    pub(in crate::inspector) fn open(relative: String, is_root_scene: bool, content: &str) -> Self {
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
    pub(in crate::inspector) fn is_dirty(&self) -> bool {
        if !self.diff_stale && self.diff_modified.len() == self.lines.len() {
            return self.diff_changed > 0 || self.diff_removed > 0;
        }
        self.lines != self.base_lines
    }

    /// Returns `(changed_or_added_lines, removed_lines)` relative to `base_lines`
    /// using prefix/suffix-stripped LCS line diffing so inserting or deleting a
    /// line never shifts false diff markers onto unchanged lines below.
    pub(in crate::inspector) fn diff_counts(&mut self) -> (usize, usize) {
        self.ensure_diff_fresh();
        (self.diff_changed, self.diff_removed)
    }

    /// Returns `true` when line `idx` was added or modified relative to `base_lines`.
    #[cfg(test)]
    #[inline]
    pub(in crate::inspector) fn line_is_modified(&mut self, idx: usize) -> bool {
        self.ensure_diff_fresh();
        self.diff_modified.get(idx).copied().unwrap_or(false)
    }

    #[inline]
    pub(in crate::inspector) fn edit_rev(&self) -> u64 {
        self.edit_rev
    }

    #[inline]
    pub(in crate::inspector) fn mark_diff_stale(&mut self) {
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
    pub(in crate::inspector) fn selection_summary(&self) -> Option<String> {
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
    pub(in crate::inspector) fn text(&self) -> String {
        self.lines.join("\n")
    }

    /// Returns ordered selection bounds `((start_line, start_col), (end_line, end_col))`
    /// when a non-empty selection is active.
    pub(in crate::inspector) fn selection_range(&self) -> Option<((usize, usize), (usize, usize))> {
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
    pub(in crate::inspector) fn selected_text(&self) -> Option<String> {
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
    pub(in crate::inspector) fn copy_selection_or_line(&self) -> String {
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
    pub(in crate::inspector) fn cut_selection_or_line(&mut self) -> String {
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
    pub(in crate::inspector) fn mark_committed(&mut self, status: String) {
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
    pub(in crate::inspector) fn set_error(&mut self, err: String) {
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
    pub(in crate::inspector) fn sync_external(
        &mut self,
        live_content: &str,
        content_hash: u64,
    ) -> bool {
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
    pub(in crate::inspector) fn jump_to_line_col(
        &mut self,
        line_1based: usize,
        col_1based: Option<usize>,
    ) {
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
    #[cfg_attr(not(feature = "documents"), allow(dead_code))]
    pub(in crate::inspector) fn jump_to_node_decl(&mut self, node_id: &str) {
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
    pub(in crate::inspector) fn jump_to_match(
        &mut self,
        line_idx: usize,
        start_col: usize,
        char_len: usize,
    ) {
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
    pub(in crate::inspector) fn cached_matches(
        &mut self,
        query_lower: &str,
    ) -> &[(usize, usize, usize)] {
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
    pub(in crate::inspector) fn find_all_matches(
        &self,
        query_lower: &str,
    ) -> Vec<(usize, usize, usize)> {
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
    pub(in crate::inspector) fn break_undo_group(&mut self) {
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

    pub(in crate::inspector) fn ensure_cursor_visible(
        &mut self,
        visible_rows: usize,
        visible_cols: usize,
    ) {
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

    /// Atomically compiles, validates, writes, and hot-swaps this buffer into
    /// `session`. Leaves the live world untouched if compilation fails.
    pub(in crate::inspector) fn apply_to_session(
        &mut self,
        session: &mut Session,
    ) -> Result<String, String> {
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
    pub(in crate::inspector) fn target_path(&self, session: &Session) -> PathBuf {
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
pub(in crate::inspector) fn parse_diagnostic_location(
    diag: &str,
) -> (Option<usize>, Option<usize>) {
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
