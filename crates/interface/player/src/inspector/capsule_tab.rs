//! `CAPSULE` tab rendering & shared read-only Entelechy code viewer primitives.
//!
//! Displays the active universe's living capsule contents (`scene.esn`,
//! `kernels/*.ent`, `data/*.csv|.json|.txt|.field`, `tests/*.replay`) — whether
//! in-memory (`RAM`), CoW-forked (`FORK`), signed (`SEALED`), or disk-backed
//! (`DISK`) — alongside a line-numbered, syntax-tinted read-only X-Ray viewer
//! with one-click clipboard copy.

use std::collections::BTreeSet;
use std::path::Path;

use entelechy_session::Session;
use entelechy_session::play::hud;

use crate::theme::ThemePalette;

use super::helpers::{fmt_bytes, wrap_text_cols};
use super::{
    HitTarget, Inspector, InspectorFrameInfo, InspectorTab, Rect, ScrollKind, SplitterKind,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum CapsuleGroup {
    Scene,
    Kernels,
    Data,
    Replays,
    Assets,
}

impl CapsuleGroup {
    const fn label(self) -> &'static str {
        match self {
            Self::Scene => "scene",
            Self::Kernels => "kernels",
            Self::Data => "data",
            Self::Replays => "replays",
            Self::Assets => "assets",
        }
    }
}

#[derive(Clone, Debug)]
struct CapsuleEntry {
    relative: String,
    group: CapsuleGroup,
    hint: String,
    meta: String,
    content: String,
    in_memory: bool,
    syntax: bool,
}

#[derive(Clone, Debug)]
enum TreeRow {
    Header(CapsuleGroup, usize),
    Item(usize),
}

/// Visual line prepared for the shared read-only code / capsule viewer.
pub(super) struct CodeVisualLine {
    /// 1-based source line number for the first wrapped segment (`None` on continuations).
    pub(super) line_no: Option<usize>,
    /// Display text for this visual row.
    pub(super) text: String,
    /// ARGB color tinted according to lightweight Entelechy syntax cues.
    pub(super) color: u32,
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

/// Expands source `text` into wrapped, line-numbered visual rows sized for `content_cols`.
pub(super) fn build_code_visual_lines(
    text: &str,
    content_cols: usize,
    pal: &ThemePalette,
    is_code: bool,
) -> (Vec<CodeVisualLine>, usize) {
    let raw_lines: Vec<&str> = text.lines().collect();
    let total_raw = raw_lines.len().max(1);
    let num_digits = total_raw.to_string().len().max(2);
    let cols = content_cols.max(10);
    let mut out = Vec::with_capacity(raw_lines.len());
    for (idx, line) in raw_lines.iter().enumerate() {
        let color = syntax_line_color(line, pal, is_code);
        let expanded = line.replace('\t', "    ");
        if expanded.is_empty() {
            out.push(CodeVisualLine {
                line_no: Some(idx + 1),
                text: String::new(),
                color,
            });
            continue;
        }
        let wrapped = wrap_text_cols(&expanded, cols, "");
        for (seg_i, seg) in wrapped.into_iter().enumerate() {
            out.push(CodeVisualLine {
                line_no: (seg_i == 0).then_some(idx + 1),
                text: seg,
                color,
            });
        }
    }
    if out.is_empty() {
        out.push(CodeVisualLine {
            line_no: Some(1),
            text: "(empty)".to_owned(),
            color: pal.muted,
        });
    }
    (out, num_digits)
}

/// Renders a scrollable, line-numbered read-only code/text pane with gutter and scrollbar.
/// Returns `(visible_rows, total_rows)`.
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
    scroll: usize,
    is_code: bool,
    scroll_kind: ScrollKind,
    area_hit: HitTarget,
    s: u32,
) -> (usize, usize) {
    let pal = inspector.theme.palette();
    let (cell_w, _) = hud::glyph_cell();
    let char_w = cell_w * s;
    let line_h = 10 * s;
    if h < line_h + 4 * s || w < 40 * s {
        return (0, 0);
    }

    hud::fill_rect_argb(panel, x, y, w, h, pal.card_bg);
    hud::stroke_rect_argb(panel, x, y, w, h, s, pal.border_subtle);

    let pad = 5 * s;
    let sb_reserve = 8 * s;
    let inner_y = y + pad;
    let inner_h = h.saturating_sub(pad * 2);
    let visible = (inner_h / line_h).max(1) as usize;

    let raw_count = text.lines().count().max(1);
    let digits = raw_count.to_string().len().max(2);
    let gutter_w = (digits as u32 + 1) * char_w + 4 * s;
    let text_x = x + pad + gutter_w + 4 * s;
    let text_w = w.saturating_sub(pad + gutter_w + 4 * s + sb_reserve);
    let text_cols = (text_w / char_w).max(8) as usize;

    let (visual_lines, _) = build_code_visual_lines(text, text_cols, pal, is_code);
    let total = visual_lines.len();
    let max_scroll = total.saturating_sub(visible);
    let start = scroll.min(max_scroll);

    // Subtle vertical gutter separator line.
    let rule_x = x + pad + gutter_w;
    hud::fill_rect_argb(
        panel,
        rule_x,
        y + s,
        s,
        h.saturating_sub(2 * s),
        pal.divider,
    );

    for (i, vline) in visual_lines.iter().skip(start).take(visible).enumerate() {
        let ry = inner_y + i as u32 * line_h;
        if let Some(n) = vline.line_no {
            let num = format!("{n:>digits$}");
            hud::draw_text_argb(panel, &num, x + pad, ry + s, s, digits, pal.muted);
        }
        if !vline.text.is_empty() {
            hud::draw_text_argb(
                panel,
                &vline.text,
                text_x,
                ry + s,
                s,
                text_cols,
                vline.color,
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

    (visible, total)
}

fn classify_entry(relative: &str, root_relative: &str) -> (CapsuleGroup, bool) {
    if relative == root_relative {
        return (CapsuleGroup::Scene, true);
    }
    match Path::new(relative)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("ent" | "esn") => (CapsuleGroup::Kernels, true),
        Some("replay") => (CapsuleGroup::Replays, true),
        Some("csv" | "json" | "txt" | "field") => (CapsuleGroup::Data, false),
        _ => (CapsuleGroup::Assets, false),
    }
}

fn format_domain_short(domain: entelechy_kernel::Domain) -> String {
    match domain {
        entelechy_kernel::Domain::Rows(n) => format!("Rows({n})"),
        entelechy_kernel::Domain::Grid(width, height) => format!("Grid({width}x{height})"),
        entelechy_kernel::Domain::Volume(width, height, depth) => {
            format!("Volume({width}x{height}x{depth})")
        }
    }
}

#[cfg(feature = "documents")]
fn collect_capsule_entries(session: &Session) -> (Vec<CapsuleEntry>, &'static str) {
    let mode = session.storage_mode();
    let mut entries = Vec::new();
    let mut seen = BTreeSet::new();

    if let Ok(snap) = session.project_documents(true) {
        let overlay_set: BTreeSet<&str> = snap.overlay_files.iter().map(String::as_str).collect();
        let mem_default = snap.memory_backed || matches!(mode, "memory" | "fork");

        for doc in &snap.documents {
            if !seen.insert(doc.relative.clone()) {
                continue;
            }
            let (group, syntax) = classify_entry(&doc.relative, &snap.root_relative);
            let lines = doc.text.lines().count();
            let bytes = doc.text.len() as u64;
            entries.push(CapsuleEntry {
                relative: doc.relative.clone(),
                group,
                hint: format!("{lines}L"),
                meta: format!("{lines} lines · {}", fmt_bytes(bytes)),
                content: doc.text.clone(),
                in_memory: mem_default || overlay_set.contains(doc.relative.as_str()),
                syntax,
            });
        }

        for inp in &snap.editable_inputs {
            if !seen.insert(inp.relative.clone()) {
                continue;
            }
            let lines = inp.text.lines().count();
            let bytes = inp.text.len() as u64;
            entries.push(CapsuleEntry {
                relative: inp.relative.clone(),
                group: CapsuleGroup::Data,
                hint: format!("{lines}L"),
                meta: format!("data · {lines} lines · {}", fmt_bytes(bytes)),
                content: inp.text.clone(),
                in_memory: mem_default || overlay_set.contains(inp.relative.as_str()),
                syntax: false,
            });
        }

        for field in &snap.field_inputs {
            if !seen.insert(field.relative.clone()) {
                continue;
            }
            let (hint, meta, body) = describe_field_entry(session, &field.name, &field.relative);
            entries.push(CapsuleEntry {
                relative: field.relative.clone(),
                group: CapsuleGroup::Data,
                hint,
                meta,
                content: body,
                in_memory: mem_default || overlay_set.contains(field.relative.as_str()),
                syntax: false,
            });
        }

        // Include additional staged overlay files (e.g. freshly `:adopt`ed `.ent`
        // Kernels or `:bake`d `.field` files not yet wired into `scene.esn`).
        for rel in &snap.overlay_files {
            if !seen.insert(rel.clone()) {
                continue;
            }
            let (group, syntax) = classify_entry(rel, &snap.root_relative);
            if rel.to_ascii_lowercase().ends_with(".field") {
                entries.push(CapsuleEntry {
                    relative: rel.clone(),
                    group: CapsuleGroup::Data,
                    hint: ".field".to_owned(),
                    meta: "Typed Field binary asset (in RAM overlay)".to_owned(),
                    content: format!(
                        "# Typed Field Asset (.field)\npath: {rel}\nstatus: staged in active universe RAM overlay\n\nBind in scene.esn with:\n  input my_field: Grid<Vec4> = \"{rel}\";\n"
                    ),
                    in_memory: true,
                    syntax: false,
                });
            } else if let Ok(text) = session.read_project_relative(rel) {
                let lines = text.lines().count();
                let bytes = text.len() as u64;
                entries.push(CapsuleEntry {
                    relative: rel.clone(),
                    group,
                    hint: format!("{lines}L"),
                    meta: format!("{lines} lines · {} · staged", fmt_bytes(bytes)),
                    content: text,
                    in_memory: true,
                    syntax,
                });
            }
        }

        for asset in &snap.assets {
            if !seen.insert(asset.clone()) {
                continue;
            }
            entries.push(CapsuleEntry {
                relative: asset.clone(),
                group: CapsuleGroup::Assets,
                hint: "bin".to_owned(),
                meta: "read-only capsule asset".to_owned(),
                content: format!(
                    "# Capsule Asset\npath: {asset}\nmode: {mode}\n\nBinary / read-only asset referenced by the active world.\n"
                ),
                in_memory: false,
                syntax: false,
            });
        }
    } else {
        // Fallback for sealed compiled `.entc` capsules / bundles without a document snapshot.
        for version in session.runtime().kernels() {
            if version.native().is_some() {
                continue;
            }
            let id = version.id().to_string();
            let src = version.source();
            if src.is_empty() {
                continue;
            }
            let lines = src.lines().count();
            let hash = version
                .semantic_hash()
                .map(|h| format!(" · #{}", h.short()))
                .unwrap_or_default();
            entries.push(CapsuleEntry {
                relative: format!("kernels/{id}.ent"),
                group: CapsuleGroup::Kernels,
                hint: format!("{lines}L"),
                meta: format!("g{}{hash} · {lines} lines", version.generation().0),
                content: src.to_owned(),
                in_memory: true,
                syntax: true,
            });
        }
    }

    entries.sort_by(|a, b| {
        a.group
            .cmp(&b.group)
            .then_with(|| a.relative.cmp(&b.relative))
    });
    (entries, mode)
}

#[cfg(not(feature = "documents"))]
fn collect_capsule_entries(session: &Session) -> (Vec<CapsuleEntry>, &'static str) {
    let mut entries = Vec::new();
    for version in session.runtime().kernels() {
        if version.native().is_some() {
            continue;
        }
        let src = version.source();
        if src.is_empty() {
            continue;
        }
        let id = version.id().to_string();
        let lines = src.lines().count();
        entries.push(CapsuleEntry {
            relative: format!("kernels/{id}.ent"),
            group: CapsuleGroup::Kernels,
            hint: format!("{lines}L"),
            meta: format!("g{} · {lines} lines", version.generation().0),
            content: src.to_owned(),
            in_memory: true,
            syntax: true,
        });
    }
    (entries, "bundle")
}

#[cfg(feature = "documents")]
fn describe_field_entry(session: &Session, name: &str, relative: &str) -> (String, String, String) {
    if let Some(handle) = session.external(name) {
        let host = session.runtime().host();
        if let (Ok(schema), Ok(domain)) = (host.schema(handle), host.domain(handle)) {
            let bytes = host
                .field_bytes(handle)
                .map(|b| b.host.max(b.device))
                .unwrap_or(0);
            let dom_str = format_domain_short(domain);
            let hint = ".field".to_owned();
            let meta = format!("input {name} · {dom_str} · {}", fmt_bytes(bytes));
            let body = format!(
                "# Typed Field (.field)\n\
                 path:      {relative}\n\
                 binding:   input {name}\n\
                 domain:    {dom_str} ({} elements)\n\
                 schema:    {}\n\
                 size:      {}\n\
                 residency: Host / GPU native Field handle\n",
                domain.count(),
                schema.describe(),
                fmt_bytes(bytes),
            );
            return (hint, meta, body);
        }
    }
    (
        ".field".to_owned(),
        format!("input {name} · Typed Field"),
        format!("# Typed Field (.field)\npath: {relative}\nbinding: input {name}\n"),
    )
}

impl Inspector {
    /// Opens the `CAPSULE` tab and focuses the specified relative capsule path.
    pub fn open_capsule_item(&mut self, relative: &str) {
        self.open = true;
        self.tab = InspectorTab::Capsule;
        self.param_edit = None;
        self.scrub = None;
        self.cmd_focused = false;
        let clean = relative.trim().replace('\\', "/");
        if !clean.is_empty() {
            self.selected_capsule_item = Some(clean);
        }
        self.capsule_view_scroll = 0;
        self.bump();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_capsule_tab(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        ox: u32,
        oy: u32,
        body_y: u32,
        body_h: u32,
        width: u32,
        s: u32,
    ) {
        let pal = self.theme.palette();
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;
        let pad_x = 8 * s;
        let full_w = width.saturating_sub(pad_x * 2);
        let top_y = body_y + 4 * s;
        let avail_h = body_h.saturating_sub(8 * s);
        if avail_h < 36 * s || full_w < 80 * s {
            return;
        }

        // Sync selected item cleanly when active Multiverse branch changes.
        let active_u = session
            .multiverse_head()
            .and_then(|(b, ..)| b.map(str::to_owned))
            .unwrap_or_else(|| {
                if info.stage_branch.is_empty() {
                    "main".to_owned()
                } else {
                    info.stage_branch.clone()
                }
            });
        if self.capsule_universe.as_deref() != Some(active_u.as_str()) {
            self.capsule_universe = Some(active_u.clone());
            self.capsule_tree_scroll = 0;
            self.capsule_view_scroll = 0;
        }

        let (entries, mode) = collect_capsule_entries(session);
        self.capsule_count_cache = entries.len();

        if entries.is_empty() {
            self.capsule_copy_cache = None;
            self.layout.capsule_tree_total = 0;
            self.layout.capsule_content_total = 0;
            hud::draw_text_argb(
                panel,
                "empty capsule (use :open, :spawn, or @agent to create)",
                pad_x,
                top_y + 6 * s,
                s,
                (full_w / char_w).max(12) as usize,
                pal.muted,
            );
            return;
        }

        // Resolve active selection (exact match -> suffix match -> first entry).
        let sel_idx = self
            .selected_capsule_item
            .as_deref()
            .and_then(|wanted| {
                entries
                    .iter()
                    .position(|e| e.relative == wanted)
                    .or_else(|| entries.iter().position(|e| e.relative.ends_with(wanted)))
            })
            .unwrap_or(0);
        let sel_rel = entries[sel_idx].relative.clone();
        if self.selected_capsule_item.as_deref() != Some(sel_rel.as_str()) {
            self.selected_capsule_item = Some(sel_rel);
            self.capsule_view_scroll = 0;
        }

        // Build grouped tree rows.
        let mut tree_rows: Vec<TreeRow> = Vec::new();
        for group in [
            CapsuleGroup::Scene,
            CapsuleGroup::Kernels,
            CapsuleGroup::Data,
            CapsuleGroup::Replays,
            CapsuleGroup::Assets,
        ] {
            let group_indices: Vec<usize> = entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.group == group)
                .map(|(i, _)| i)
                .collect();
            if !group_indices.is_empty() {
                tree_rows.push(TreeRow::Header(group, group_indices.len()));
                for idx in group_indices {
                    tree_rows.push(TreeRow::Item(idx));
                }
            }
        }

        let wide = width >= 480 * s;
        let (tree_x, tree_y, tree_w, tree_h, view_x, view_y, view_w, view_h) = if wide {
            let gap = 10 * s;
            let usable_w = full_w.saturating_sub(gap);
            self.layout.split_span = usable_w;
            let min_tree = 108 * s;
            let max_tree = usable_w.saturating_sub(140 * s).max(min_tree);
            let tw = ((usable_w as f32 * self.capsule_split_ratio).round() as u32)
                .clamp(min_tree, max_tree);
            let vx = pad_x + tw + gap;
            let vw = usable_w.saturating_sub(tw);
            self.draw_pane_splitter(
                panel,
                ox,
                oy,
                pad_x + tw,
                top_y,
                gap,
                avail_h,
                true,
                SplitterKind::Capsule,
                s,
            );
            (pad_x, top_y, tw, avail_h, vx, top_y, vw, avail_h)
        } else {
            let gap = 9 * s;
            let usable_h = avail_h.saturating_sub(gap);
            self.layout.split_span = usable_h;
            let min_tree = 48 * s;
            let max_tree = usable_h.saturating_sub(64 * s).max(min_tree);
            let th = ((usable_h as f32 * self.capsule_split_ratio).round() as u32)
                .clamp(min_tree, max_tree);
            let vy = top_y + th + gap;
            let vh = usable_h.saturating_sub(th);
            self.draw_pane_splitter(
                panel,
                ox,
                oy,
                pad_x,
                top_y + th,
                full_w,
                gap,
                false,
                SplitterKind::Capsule,
                s,
            );
            (pad_x, top_y, full_w, th, pad_x, vy, full_w, vh)
        };

        // ---- 1. Left Living Capsule Tree Pane ----
        let hdr_h = 13 * s;
        let mode_badge = match mode {
            "memory" => ("RAM", pal.accent),
            "fork" => ("FORK", pal.accent),
            "capsule" => ("SEALED", pal.ok),
            "disk" => ("DISK", pal.secondary),
            "organ" => ("ORGAN", pal.secondary),
            _ => ("MEM", pal.muted),
        };
        let badge_w = (mode_badge.0.len() as u32 * cell_w + 6) * s;
        hud::fill_rect_argb(panel, tree_x, tree_y, badge_w, hdr_h, pal.btn_bg);
        hud::stroke_rect_argb(panel, tree_x, tree_y, badge_w, hdr_h, s, mode_badge.1);
        hud::draw_text_argb(
            panel,
            mode_badge.0,
            tree_x + 3 * s,
            tree_y + 3 * s,
            s,
            mode_badge.0.len(),
            mode_badge.1,
        );
        let scope_lbl = if info.stage_worlds >= 2 {
            format!("{active_u} · {}", entries.len())
        } else {
            format!("{} items", entries.len())
        };
        let scope_x = tree_x + badge_w + 5 * s;
        let scope_cols = (tree_w.saturating_sub(badge_w + 5 * s) / char_w).max(4) as usize;
        hud::draw_text_argb(
            panel,
            &scope_lbl,
            scope_x,
            tree_y + 3 * s,
            s,
            scope_cols,
            pal.muted,
        );

        let list_y = tree_y + hdr_h + 4 * s;
        let list_h = tree_h.saturating_sub(hdr_h + 4 * s);
        let row_h = 13 * s;
        let visible_tree = (list_h / row_h).max(1) as usize;
        let total_tree = tree_rows.len();
        self.layout.capsule_tree_visible = visible_tree;
        self.layout.capsule_tree_total = total_tree;
        let max_tree_scroll = total_tree.saturating_sub(visible_tree);
        if self.capsule_tree_scroll > max_tree_scroll {
            self.capsule_tree_scroll = max_tree_scroll;
        }
        let sb_pad = if total_tree > visible_tree { 8 * s } else { 0 };
        let row_w = tree_w.saturating_sub(sb_pad);

        for (vi, row) in tree_rows
            .iter()
            .skip(self.capsule_tree_scroll)
            .take(visible_tree)
            .enumerate()
        {
            let ry = list_y + vi as u32 * row_h;
            match *row {
                TreeRow::Header(group, count) => {
                    let lbl = format!("{} ({count})", group.label());
                    hud::draw_text_argb(
                        panel,
                        &lbl,
                        tree_x + 2 * s,
                        ry + 3 * s,
                        s,
                        (row_w / char_w).max(6) as usize,
                        pal.muted,
                    );
                }
                TreeRow::Item(idx) => {
                    let entry = &entries[idx];
                    let is_sel = idx == sel_idx;
                    let rect = Rect {
                        x: ox + tree_x,
                        y: oy + ry,
                        w: row_w,
                        h: row_h.saturating_sub(s),
                    };
                    let hovered = self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                    let bg = if is_sel {
                        pal.row_sel_bg
                    } else if hovered {
                        pal.row_hover_bg
                    } else {
                        pal.card_bg
                    };
                    hud::fill_rect_argb(panel, tree_x, ry, row_w, row_h.saturating_sub(s), bg);
                    if is_sel {
                        hud::fill_rect_argb(
                            panel,
                            tree_x,
                            ry,
                            2 * s,
                            row_h.saturating_sub(s),
                            pal.accent,
                        );
                    }

                    let display = if entry.group == CapsuleGroup::Scene {
                        entry.relative.as_str()
                    } else {
                        entry
                            .relative
                            .rsplit('/')
                            .next()
                            .unwrap_or(entry.relative.as_str())
                    };
                    let hint_w = (entry.hint.len() as u32) * char_w;
                    let hint_x = tree_x + row_w.saturating_sub(hint_w + 4 * s);
                    let name_x = tree_x + 6 * s;
                    let name_cols =
                        (hint_x.saturating_sub(name_x + 3 * s) / char_w).max(4) as usize;
                    let ink = if is_sel {
                        pal.accent
                    } else if hovered {
                        pal.ivory
                    } else {
                        pal.text
                    };
                    hud::draw_text_argb(panel, display, name_x, ry + 3 * s, s, name_cols, ink);
                    if hint_x > name_x + 12 * s {
                        hud::draw_text_argb(
                            panel,
                            &entry.hint,
                            hint_x,
                            ry + 3 * s,
                            s,
                            entry.hint.len(),
                            pal.muted,
                        );
                    }
                    self.layout
                        .hits
                        .push((rect, HitTarget::SelectCapsuleItem(entry.relative.clone())));
                }
            }
        }

        if total_tree > visible_tree {
            let sb_x = tree_x + tree_w.saturating_sub(5 * s);
            self.draw_scrollbar(
                panel,
                ox,
                oy,
                sb_x,
                list_y,
                list_h,
                total_tree,
                visible_tree,
                self.capsule_tree_scroll,
                false,
                ScrollKind::CapsuleTree,
                s,
            );
        }
        self.layout.hits.push((
            Rect {
                x: ox + tree_x,
                y: oy + tree_y,
                w: tree_w,
                h: tree_h,
            },
            HitTarget::CapsuleTreeArea,
        ));

        // ---- 2. Right Read-Only X-Ray Viewer ----
        let entry = &entries[sel_idx];
        self.capsule_copy_cache = Some(entry.content.clone());

        let copy_w = (4 * cell_w + 8) * s;
        let copy_x = view_x + view_w.saturating_sub(copy_w);
        self.draw_button(
            panel,
            ox,
            oy,
            copy_x,
            view_y,
            copy_w,
            hdr_h,
            "copy",
            s,
            false,
            HitTarget::CopyCapsuleItem,
        );

        let ram_tag = if entry.in_memory && mode == "disk" {
            " · ram"
        } else {
            ""
        };
        let title = format!("{} · {}{ram_tag}", entry.relative, entry.meta);
        let title_cols = (copy_x.saturating_sub(view_x + 4 * s) / char_w).max(6) as usize;
        hud::draw_text_argb(
            panel,
            &title,
            view_x,
            view_y + 3 * s,
            s,
            title_cols,
            pal.ivory,
        );

        let code_y = view_y + hdr_h + 4 * s;
        let code_h = view_h.saturating_sub(hdr_h + 4 * s);
        let (vis_lines, tot_lines) = render_code_viewport(
            self,
            panel,
            ox,
            oy,
            view_x,
            code_y,
            view_w,
            code_h,
            &entry.content,
            self.capsule_view_scroll,
            entry.syntax,
            ScrollKind::CapsuleContent,
            HitTarget::CapsuleContentArea,
            s,
        );
        self.layout.capsule_content_visible = vis_lines;
        self.layout.capsule_content_total = tot_lines;
        let max_code_scroll = tot_lines.saturating_sub(vis_lines.max(1));
        if self.capsule_view_scroll > max_code_scroll {
            self.capsule_view_scroll = max_code_scroll;
        }
    }
}
