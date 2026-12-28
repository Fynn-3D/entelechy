//! Shared read-only Entelechy code viewer with top-level block folding,
//! O(1)-cached visual line wrapping, and in-document search highlighting.
//!
//! Shared identically by `CAPSULE` and `GRAPH [kernel]` so humans get one
//! consistent reading, folding, and search experience everywhere.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::Arc;

use entelechy_stage::hud;

use crate::theme::{InspectorTheme, ThemePalette};

use super::helpers::wrap_text_cols;
use super::render::{blend_rect_argb, draw_tapered_v};
use super::{HitTarget, Inspector, Rect, ScrollKind};

pub(super) fn fnv_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

pub(super) fn fnv_str(s: &str) -> u64 {
    fnv_bytes(0xcbf2_9ce4_8422_2325u64, s.as_bytes())
}

/// Case-insensitive substring check (fast ASCII path with full Unicode fallback).
pub(super) fn contains_ci(haystack: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    if haystack.is_ascii() && needle_lower.is_ascii() {
        let h = haystack.as_bytes();
        let n = needle_lower.as_bytes();
        if n.len() > h.len() {
            return false;
        }
        return h
            .windows(n.len())
            .any(|w| w.iter().zip(n).all(|(a, b)| a.to_ascii_lowercase() == *b));
    }
    haystack.to_lowercase().contains(needle_lower)
}

/// Top-level foldable brace block (`kernel`, `fn`, `struct`, `node`, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CodeBlock {
    /// 1-based opening line containing the `{`.
    pub(super) start_line: usize,
    /// 1-based closing line containing the matching `}` (`end_line > start_line`).
    pub(super) end_line: usize,
}

/// Visual line prepared for the shared read-only code / capsule viewer.
#[derive(Debug)]
pub(super) struct CodeVisualLine {
    /// 1-based source line number for the first wrapped segment (`None` on continuations).
    pub(super) line_no: Option<usize>,
    /// Always-populated 1-based source line number (for search match highlighting & jumps).
    pub(super) src_line: usize,
    /// When this visual row is the opening header of a foldable block:
    /// `(start_line, is_folded, hidden_line_count)`.
    pub(super) fold: Option<(usize, bool, usize)>,
    /// Display text for this visual row.
    pub(super) text: String,
    /// ARGB color tinted according to lightweight Entelechy syntax cues.
    pub(super) color: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CodeLayoutKey {
    text_hash: u64,
    text_len: usize,
    text_cols: usize,
    theme: InspectorTheme,
    is_code: bool,
    folds_sig: u64,
}

#[derive(Debug)]
pub(super) struct CodeLayoutCache {
    key: CodeLayoutKey,
    pub(super) digits: usize,
    pub(super) blocks: Vec<CodeBlock>,
    pub(super) visual_lines: Vec<CodeVisualLine>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CodeSearchKey {
    text_hash: u64,
    text_len: usize,
    query_hash: u64,
}

#[derive(Debug)]
pub(super) struct CodeSearchCache {
    key: CodeSearchKey,
    /// 1-based source line numbers containing the search query.
    pub(super) match_lines: Vec<usize>,
}

/// Detects top-level brace-delimited blocks (`depth 0 -> >0 -> 0`) spanning at
/// least two lines, accurately skipping strings and `//` / `/* */` comments.
pub(super) fn detect_code_blocks(text: &str, is_code: bool) -> Vec<CodeBlock> {
    if !is_code {
        return Vec::new();
    }
    let mut blocks = Vec::new();
    let mut depth: i32 = 0;
    let mut open_line: Option<usize> = None;
    let mut in_block_comment = false;

    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let bytes = line.as_bytes();
        let mut i = 0usize;
        let mut in_string = false;
        while i < bytes.len() {
            if in_block_comment {
                if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if in_string {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    in_string = false;
                }
                i += 1;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                in_block_comment = true;
                i += 2;
                continue;
            }
            match bytes[i] {
                b'"' => in_string = true,
                b'{' => {
                    if depth == 0 {
                        open_line = Some(line_no);
                    }
                    depth += 1;
                }
                b'}' if depth > 0 => {
                    depth -= 1;
                    if depth == 0
                        && let Some(start) = open_line.take()
                        && line_no > start
                    {
                        blocks.push(CodeBlock {
                            start_line: start,
                            end_line: line_no,
                        });
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    blocks
}

/// Lightweight, allocation-free Entelechy syntax tinting using `ThemePalette` tokens.
pub(super) fn syntax_line_color(raw: &str, pal: &ThemePalette, is_code: bool) -> u32 {
    if !is_code {
        return pal.text;
    }
    let trimmed = raw.trim_start();
    if trimmed.is_empty() {
        return pal.text;
    }
    if trimmed.starts_with("//") || trimmed.starts_with('#') {
        return pal.muted;
    }
    if trimmed.starts_with("kernel ")
        || trimmed.starts_with("fn ")
        || trimmed.starts_with("struct ")
        || trimmed.starts_with("type ")
        || trimmed.starts_with("node ")
        || trimmed.starts_with("use ")
        || trimmed.starts_with("scene ")
        || trimmed.starts_with("package ")
    {
        return pal.accent;
    }
    if trimmed.starts_with("requires")
        || trimmed.starts_with("input ")
        || trimmed.starts_with("param ")
        || trimmed.starts_with("output ")
        || trimmed.starts_with("domain")
        || trimmed.starts_with("budget")
        || trimmed.starts_with("compute")
        || trimmed.starts_with("scan")
        || trimmed.starts_with("scatter")
        || trimmed.starts_with("prefix")
        || trimmed.starts_with("group")
        || trimmed.starts_with("merge")
        || trimmed.starts_with("expect ")
        || trimmed.starts_with("frame ")
        || trimmed.starts_with("window ")
    {
        return pal.secondary;
    }
    if trimmed.starts_with("return ")
        || trimmed.starts_with("return;")
        || trimmed.starts_with("loop ")
        || trimmed.contains("<~")
    {
        return pal.ok;
    }
    pal.text
}

/// Expands source `text` into wrapped, line-numbered visual rows sized for
/// `content_cols`, skipping hidden interiors of folded top-level blocks.
pub(super) fn build_code_visual_lines(
    text: &str,
    content_cols: usize,
    pal: &ThemePalette,
    is_code: bool,
    blocks: &[CodeBlock],
    folded_starts: Option<&BTreeSet<usize>>,
) -> (Vec<CodeVisualLine>, usize) {
    let cols = content_cols.max(10);
    let mut out = Vec::new();
    let mut raw_count = 0usize;
    let mut block_idx = 0usize;
    let mut skip_until_line = 0usize;

    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        raw_count = line_no;
        if line_no <= skip_until_line {
            continue;
        }

        while block_idx < blocks.len() && blocks[block_idx].start_line < line_no {
            block_idx += 1;
        }
        let block_here = blocks
            .get(block_idx)
            .copied()
            .filter(|b| b.start_line == line_no);

        let color = syntax_line_color(line, pal, is_code);
        if let Some(blk) = block_here {
            let hidden = blk.end_line.saturating_sub(blk.start_line);
            let is_folded = folded_starts.is_some_and(|set| set.contains(&blk.start_line));
            if is_folded {
                skip_until_line = blk.end_line;
                let expanded: Cow<'_, str> = if line.contains('\t') {
                    Cow::Owned(line.replace('\t', "    "))
                } else {
                    Cow::Borrowed(line)
                };
                let summary = format!("{} ... {hidden}L }}", expanded.trim_end());
                out.push(CodeVisualLine {
                    line_no: Some(line_no),
                    src_line: line_no,
                    fold: Some((blk.start_line, true, hidden)),
                    text: summary,
                    color,
                });
                continue;
            }
        }

        let fold_tag = block_here.map(|b| (b.start_line, false, b.end_line - b.start_line));
        let expanded: Cow<'_, str> = if line.contains('\t') {
            Cow::Owned(line.replace('\t', "    "))
        } else {
            Cow::Borrowed(line)
        };
        if expanded.is_empty() {
            out.push(CodeVisualLine {
                line_no: Some(line_no),
                src_line: line_no,
                fold: fold_tag,
                text: String::new(),
                color,
            });
            continue;
        }
        // Fast path for the common case: pure ASCII line that already fits in `cols`.
        if expanded.is_ascii() && expanded.len() <= cols {
            out.push(CodeVisualLine {
                line_no: Some(line_no),
                src_line: line_no,
                fold: fold_tag,
                text: expanded.into_owned(),
                color,
            });
            continue;
        }
        let wrapped = wrap_text_cols(&expanded, cols, "");
        for (seg_i, seg) in wrapped.into_iter().enumerate() {
            out.push(CodeVisualLine {
                line_no: (seg_i == 0).then_some(line_no),
                src_line: line_no,
                fold: (seg_i == 0).then_some(fold_tag).flatten(),
                text: seg,
                color,
            });
        }
    }

    let num_digits = raw_count.max(1).to_string().len().max(2);
    if out.is_empty() {
        out.push(CodeVisualLine {
            line_no: Some(1),
            src_line: 1,
            fold: None,
            text: "(empty)".to_owned(),
            color: pal.muted,
        });
    }
    (out, num_digits)
}

fn folds_signature(set: Option<&BTreeSet<usize>>) -> u64 {
    let Some(set) = set else {
        return 0;
    };
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (set.len() as u64);
    for &line in set {
        h = fnv_bytes(h, &line.to_le_bytes());
    }
    h
}

/// Summary returned by [`render_code_viewport`] for scroll clamping and header `[fold]` state.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CodeViewportStats {
    pub(super) visible: usize,
    pub(super) total: usize,
    pub(super) foldable_blocks: usize,
    pub(super) all_folded: bool,
}

impl Inspector {
    pub(super) fn ensure_code_layout(
        &mut self,
        text: &str,
        content_hash: u64,
        text_cols: usize,
        is_code: bool,
    ) -> Arc<CodeLayoutCache> {
        let folded = self.capsule_ui.folded_blocks.get(&content_hash);
        let folds_sig = folds_signature(folded);
        let key = CodeLayoutKey {
            text_hash: content_hash,
            text_len: text.len(),
            text_cols,
            theme: self.theme,
            is_code,
            folds_sig,
        };
        if let Some(cached) = &self.capsule_ui.code_layout_cache
            && cached.key == key
        {
            return Arc::clone(cached);
        }
        // During active splitter or dock-edge drags, reuse the existing wrapped
        // lines for the same document instead of re-wrapping and allocating on
        // every pixel of width change (`draw_text_argb` clips cleanly to `text_cols`).
        if (self.splitter_drag.is_some() || self.panel_resize.is_some())
            && let Some(cached) = &self.capsule_ui.code_layout_cache
            && cached.key.text_hash == content_hash
            && cached.key.text_len == text.len()
            && cached.key.theme == self.theme
            && cached.key.is_code == is_code
            && cached.key.folds_sig == folds_sig
        {
            return Arc::clone(cached);
        }
        // Reuse block list when only `folds_sig` / `text_cols` / `theme` changed for the same doc.
        let blocks = if let Some(prev) = &self.capsule_ui.code_layout_cache
            && prev.key.text_hash == content_hash
            && prev.key.text_len == text.len()
            && prev.key.is_code == is_code
        {
            prev.blocks.clone()
        } else {
            detect_code_blocks(text, is_code)
        };
        let pal = self.theme.palette();
        let (visual_lines, digits) =
            build_code_visual_lines(text, text_cols, pal, is_code, &blocks, folded);
        let built = Arc::new(CodeLayoutCache {
            key,
            digits,
            blocks,
            visual_lines,
        });
        self.capsule_ui.code_layout_cache = Some(Arc::clone(&built));
        built
    }

    pub(super) fn ensure_code_matches(
        &mut self,
        text: &str,
        content_hash: u64,
        query_lower: &str,
    ) -> Arc<CodeSearchCache> {
        let query_hash = fnv_str(query_lower);
        let key = CodeSearchKey {
            text_hash: content_hash,
            text_len: text.len(),
            query_hash,
        };
        if let Some(cached) = &self.capsule_ui.code_search_cache
            && cached.key == key
        {
            return Arc::clone(cached);
        }
        let mut match_lines = Vec::new();
        if !query_lower.is_empty() {
            for (idx, line) in text.lines().enumerate() {
                if contains_ci(line, query_lower) {
                    match_lines.push(idx + 1);
                }
            }
        }
        let built = Arc::new(CodeSearchCache { key, match_lines });
        self.capsule_ui.code_search_cache = Some(Arc::clone(&built));
        built
    }

    /// Toggles folding of a single top-level block `start_line` in document `doc_hash`.
    pub(super) fn toggle_code_fold(&mut self, doc_hash: u64, start_line: usize) {
        let set = self.capsule_ui.folded_blocks.entry(doc_hash).or_default();
        if !set.remove(&start_line) {
            set.insert(start_line);
        }
        if set.is_empty() {
            self.capsule_ui.folded_blocks.remove(&doc_hash);
        }
        self.bump();
    }

    /// Toggles fold-all / unfold-all for every top-level block of the currently
    /// cached code document `doc_hash`.
    pub(super) fn toggle_code_fold_all(&mut self, doc_hash: u64) {
        let blocks: Vec<usize> = self
            .capsule_ui
            .code_layout_cache
            .as_ref()
            .filter(|c| c.key.text_hash == doc_hash)
            .map(|c| c.blocks.iter().map(|b| b.start_line).collect())
            .unwrap_or_default();
        if blocks.is_empty() {
            return;
        }
        let all_folded = self
            .capsule_ui
            .folded_blocks
            .get(&doc_hash)
            .is_some_and(|set| blocks.iter().all(|l| set.contains(l)));
        if all_folded {
            self.capsule_ui.folded_blocks.remove(&doc_hash);
        } else {
            self.capsule_ui
                .folded_blocks
                .insert(doc_hash, blocks.into_iter().collect());
        }
        self.bump();
    }

    /// Ensures `src_line` is visible by unfolding any enclosing folded top-level
    /// block in `doc_hash`. Returns `true` if a block was unfolded.
    pub(super) fn unfold_code_line(&mut self, doc_hash: u64, src_line: usize) -> bool {
        let enclosing: Vec<usize> = self
            .capsule_ui
            .code_layout_cache
            .as_ref()
            .filter(|c| c.key.text_hash == doc_hash)
            .map(|c| {
                c.blocks
                    .iter()
                    .filter(|b| b.start_line < src_line && src_line <= b.end_line)
                    .map(|b| b.start_line)
                    .collect()
            })
            .unwrap_or_default();
        if enclosing.is_empty() {
            return false;
        }
        let mut changed = false;
        if let Some(set) = self.capsule_ui.folded_blocks.get_mut(&doc_hash) {
            for start in enclosing {
                changed |= set.remove(&start);
            }
            if set.is_empty() {
                self.capsule_ui.folded_blocks.remove(&doc_hash);
            }
        }
        changed
    }

    /// Computes whether all foldable top-level blocks in `doc_hash` are currently
    /// folded, plus the count of foldable blocks (from the latest code layout).
    pub(super) fn code_fold_status(&self, doc_hash: u64) -> (usize, bool) {
        let Some(cache) = self
            .capsule_ui
            .code_layout_cache
            .as_ref()
            .filter(|c| c.key.text_hash == doc_hash)
        else {
            return (0, false);
        };
        let n = cache.blocks.len();
        if n == 0 {
            return (0, false);
        }
        let all_folded = self
            .capsule_ui
            .folded_blocks
            .get(&doc_hash)
            .is_some_and(|set| cache.blocks.iter().all(|b| set.contains(&b.start_line)));
        (n, all_folded)
    }

    /// Scrolls `scroll` so 1-based `src_line` appears cleanly near the top of the
    /// code viewport (auto-unfolding its enclosing block when needed).
    pub(super) fn reveal_code_line(
        &mut self,
        doc_hash: u64,
        text: &str,
        is_code: bool,
        src_line: usize,
        is_capsule: bool,
    ) {
        let text_cols = self
            .capsule_ui
            .code_layout_cache
            .as_ref()
            .filter(|c| c.key.text_hash == doc_hash)
            .map(|c| c.key.text_cols)
            .unwrap_or(80);
        // Ensure blocks exist before unfolding.
        let _ = self.ensure_code_layout(text, doc_hash, text_cols, is_code);
        self.unfold_code_line(doc_hash, src_line);
        let layout = self.ensure_code_layout(text, doc_hash, text_cols, is_code);
        if let Some(v_idx) = layout
            .visual_lines
            .iter()
            .position(|vl| vl.src_line == src_line)
        {
            let target = v_idx.saturating_sub(3);
            if is_capsule {
                self.capsule_ui.view_scroll = target;
            } else {
                self.graph_ui.kernel_scroll = target;
            }
        }
    }
}

/// Renders a scrollable, line-numbered, block-foldable, and search-highlighted
/// read-only code/text pane with gutter and scrollbar.
#[allow(clippy::too_many_arguments)]
pub(super) fn render_code_viewport(
    inspector: &mut Inspector,
    panel: &mut hud::Panel,
    ox: u32,
    oy: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    text: &str,
    content_hash: u64,
    raw_lines: usize,
    scroll: usize,
    syntax_mode: super::syntax::SyntaxMode,
    scroll_kind: ScrollKind,
    area_hit: HitTarget,
    s: u32,
) -> CodeViewportStats {
    let is_code = syntax_mode.is_code();
    let pal = inspector.theme.palette();
    let (cell_w, _) = hud::glyph_cell();
    let char_w = cell_w * s;
    let line_h = 10 * s;
    if h < line_h + 4 * s || w < 40 * s {
        return CodeViewportStats::default();
    }

    blend_rect_argb(
        panel,
        x,
        y,
        w,
        h,
        crate::theme::scale_alpha(pal.card_bg, 3, 5),
    );

    let pad = 5 * s;
    let sb_reserve = 8 * s;
    let inner_y = y + pad;
    let inner_h = h.saturating_sub(pad * 2);
    let visible = (inner_h / line_h).max(1) as usize;

    let digits_est = raw_lines.max(1).to_string().len().max(2);
    let fold_col_w = if is_code { char_w + 2 * s } else { 0 };
    let gutter_w = (digits_est as u32) * char_w + fold_col_w + 5 * s;
    let text_x = x + pad + gutter_w + 4 * s;
    let text_w = w.saturating_sub(pad + gutter_w + 4 * s + sb_reserve);
    let text_cols = (text_w / char_w).max(8) as usize;

    let layout = inspector.ensure_code_layout(text, content_hash, text_cols, is_code);
    let digits = layout.digits.max(digits_est);
    let total = layout.visual_lines.len();
    let max_scroll = total.saturating_sub(visible);
    let start = scroll.min(max_scroll);

    // Compute cached in-document search matches when Studio Search is active.
    let query_lower = if inspector.search.open && !inspector.search.query.trim().is_empty() {
        inspector.search.query.trim().to_lowercase()
    } else {
        String::new()
    };
    let search_cache = if !query_lower.is_empty() {
        Some(inspector.ensure_code_matches(text, content_hash, &query_lower))
    } else {
        None
    };
    let active_match_line = search_cache.as_ref().and_then(|sc| {
        if sc.match_lines.is_empty() {
            None
        } else {
            let idx = inspector.search.match_idx % sc.match_lines.len();
            Some(sc.match_lines[idx])
        }
    });
    if let Some(sc) = &search_cache {
        inspector.layout.search_total = sc.match_lines.len();
        inspector.layout.search_current = if sc.match_lines.is_empty() {
            0
        } else {
            (inspector.search.match_idx % sc.match_lines.len()) + 1
        };
    }

    // Subtle tapered vertical gutter hairline.
    let rule_x = x + pad + gutter_w;
    draw_tapered_v(
        panel,
        rule_x,
        y + 4 * s,
        s,
        h.saturating_sub(8 * s),
        crate::theme::scale_alpha(pal.muted, 1, 4),
    );

    let fold_x = x + pad + (digits as u32) * char_w + 2 * s;
    let code_row_w = w.saturating_sub(pad + gutter_w + 2 * s + sb_reserve);
    for (i, vline) in layout
        .visual_lines
        .iter()
        .skip(start)
        .take(visible)
        .enumerate()
    {
        let ry = inner_y + i as u32 * line_h;
        let is_active_match = active_match_line == Some(vline.src_line);
        let is_match = is_active_match
            || search_cache
                .as_ref()
                .is_some_and(|sc| sc.match_lines.binary_search(&vline.src_line).is_ok());

        if is_active_match {
            blend_rect_argb(
                panel,
                rule_x + s,
                ry,
                code_row_w,
                line_h,
                crate::theme::scale_alpha(pal.row_sel_bg, 5, 6),
            );
            hud::fill_rect_argb(panel, rule_x + s, ry, 2 * s, line_h, pal.accent);
        } else if is_match {
            blend_rect_argb(
                panel,
                rule_x + s,
                ry,
                code_row_w,
                line_h,
                crate::theme::scale_alpha(pal.row_hover_bg, 3, 4),
            );
        }

        if let Some(n) = vline.line_no {
            let num = format!("{n:>digits$}");
            let num_col = if is_active_match {
                pal.accent
            } else {
                pal.muted
            };
            hud::draw_text_argb(panel, &num, x + pad, ry + s, s, digits, num_col);
        }

        if let Some((start_line, is_folded, _hidden)) = vline.fold {
            let chevron = if is_folded { ">" } else { "v" };
            let fold_rect = if is_folded {
                // Clicking anywhere on a folded summary line expands it cleanly.
                Rect {
                    x: ox + x + pad,
                    y: oy + ry,
                    w: w.saturating_sub(pad + sb_reserve),
                    h: line_h,
                }
            } else {
                Rect {
                    x: ox + fold_x.saturating_sub(2 * s),
                    y: oy + ry,
                    w: char_w + 5 * s,
                    h: line_h,
                }
            };
            let hovered = inspector
                .hover_pos
                .is_some_and(|(hx, hy)| fold_rect.contains(hx, hy));
            let ch_col = if is_folded || hovered {
                pal.accent
            } else {
                pal.muted
            };
            if is_folded {
                hud::fill_rect_argb(
                    panel,
                    rule_x + s,
                    ry,
                    code_row_w,
                    line_h,
                    if hovered {
                        pal.row_sel_bg
                    } else {
                        pal.row_hover_bg
                    },
                );
            }
            hud::draw_text_argb(panel, chevron, fold_x, ry + s, s, 1, ch_col);
            inspector.layout.hits.push((
                fold_rect,
                HitTarget::ToggleCodeFold {
                    doc_hash: content_hash,
                    start_line,
                },
            ));
        }

        if !vline.text.is_empty() {
            let force_col = if is_active_match {
                Some(pal.ivory)
            } else if syntax_mode == super::syntax::SyntaxMode::Plain
                || (is_code && vline.color == pal.muted)
            {
                Some(vline.color)
            } else {
                None
            };
            super::syntax::draw_highlighted_line_mode(
                panel,
                &vline.text,
                vline.src_line.saturating_sub(1),
                text_x,
                ry + s,
                s,
                0,
                text_cols,
                pal,
                syntax_mode,
                force_col,
            );
        }
    }

    let sb_x = x + w.saturating_sub(6 * s);
    inspector.draw_scrollbar(
        panel,
        ox,
        oy,
        sb_x,
        inner_y,
        inner_h,
        total,
        visible,
        start,
        false,
        scroll_kind,
        s,
    );
    inspector.layout.hits.push((
        Rect {
            x: ox + x,
            y: oy + y,
            w,
            h,
        },
        area_hit,
    ));

    let (foldable_blocks, all_folded) = inspector.code_fold_status(content_hash);
    CodeViewportStats {
        visible,
        total,
        foldable_blocks,
        all_folded,
    }
}
