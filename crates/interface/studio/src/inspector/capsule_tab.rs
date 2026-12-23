//! `CAPSULE` tab rendering & shared read-only Entelechy code viewer primitives.
//!
//! Displays the active universe's living capsule contents (`scene.esn`,
//! `kernels/*.ent`, `data/*.csv|.json|.txt|.field`, `tests/*.replay`) — whether
//! in-memory (`RAM`), CoW-forked (`FORK`), signed (`SEALED`), or disk-backed
//! (`DISK`) — alongside a line-numbered, syntax-tinted read-only X-Ray viewer
//! with one-click clipboard copy.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use entelechy_session::Session;
use entelechy_session::play::hud;

use crate::theme::{InspectorTheme, ThemePalette};

use super::helpers::{fmt_bytes, wrap_text_cols};
use super::{
    HitTarget, Inspector, InspectorFrameInfo, InspectorTab, Rect, ScrollKind, SplitterKind,
};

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
    content_hash: u64,
    raw_lines: usize,
    in_memory: bool,
    syntax: bool,
}

#[derive(Clone, Debug)]
enum TreeRow {
    Header(CapsuleGroup, usize),
    Item(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CapsuleCacheKey {
    storage_mode: &'static str,
    root_sig: u64,
    history_rev: u64,
    runtime_rev: u64,
    graph_ptr: usize,
    universe_sig: u64,
    capsule_sig: u64,
    overlay_sig: u64,
}

#[derive(Debug)]
pub(super) struct CapsuleSnapshotCache {
    key: CapsuleCacheKey,
    mode: &'static str,
    entries: Vec<CapsuleEntry>,
    tree_rows: Vec<TreeRow>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CodeLayoutKey {
    text_hash: u64,
    text_len: usize,
    text_cols: usize,
    theme: InspectorTheme,
    is_code: bool,
}

#[derive(Debug)]
pub(super) struct CodeLayoutCache {
    key: CodeLayoutKey,
    digits: usize,
    visual_lines: Vec<CodeVisualLine>,
}

/// Visual line prepared for the shared read-only code / capsule viewer.
#[derive(Debug)]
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
    let cols = content_cols.max(10);
    let mut out = Vec::new();
    let mut raw_count = 0usize;
    for (idx, line) in text.lines().enumerate() {
        raw_count = idx + 1;
        let color = syntax_line_color(line, pal, is_code);
        let expanded: Cow<'_, str> = if line.contains('\t') {
            Cow::Owned(line.replace('\t', "    "))
        } else {
            Cow::Borrowed(line)
        };
        if expanded.is_empty() {
            out.push(CodeVisualLine {
                line_no: Some(idx + 1),
                text: String::new(),
                color,
            });
            continue;
        }
        // Fast path for the common case: pure ASCII line that already fits in `cols`.
        if expanded.is_ascii() && expanded.len() <= cols {
            out.push(CodeVisualLine {
                line_no: Some(idx + 1),
                text: expanded.into_owned(),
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
    let num_digits = raw_count.max(1).to_string().len().max(2);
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
    content_hash: u64,
    raw_lines: usize,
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

    let digits_est = raw_lines.max(1).to_string().len().max(2);
    let gutter_w = (digits_est as u32 + 1) * char_w + 4 * s;
    let text_x = x + pad + gutter_w + 4 * s;
    let text_w = w.saturating_sub(pad + gutter_w + 4 * s + sb_reserve);
    let text_cols = (text_w / char_w).max(8) as usize;

    let layout = inspector.ensure_code_layout(text, content_hash, text_cols, is_code);
    let digits = layout.digits.max(digits_est);
    let total = layout.visual_lines.len();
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

    for (i, vline) in layout
        .visual_lines
        .iter()
        .skip(start)
        .take(visible)
        .enumerate()
    {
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

#[cfg(feature = "documents")]
fn format_domain_short(domain: entelechy_kernel::Domain) -> String {
    match domain {
        entelechy_kernel::Domain::Rows(n) => format!("Rows({n})"),
        entelechy_kernel::Domain::Grid(width, height) => format!("Grid({width}x{height})"),
        entelechy_kernel::Domain::Volume(width, height, depth) => {
            format!("Volume({width}x{height}x{depth})")
        }
    }
}

fn make_entry(
    relative: String,
    group: CapsuleGroup,
    hint: String,
    meta: String,
    content: String,
    in_memory: bool,
    syntax: bool,
) -> CapsuleEntry {
    let content_hash = fnv_str(&content);
    let raw_lines = content.lines().count().max(1);
    CapsuleEntry {
        relative,
        group,
        hint,
        meta,
        content,
        content_hash,
        raw_lines,
        in_memory,
        syntax,
    }
}

fn build_tree_rows(entries: &[CapsuleEntry]) -> Vec<TreeRow> {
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
    tree_rows
}

fn capsule_cache_key(session: &Session, active_u: &str) -> CapsuleCacheKey {
    #[cfg(feature = "documents")]
    let storage_mode = session.storage_mode();
    #[cfg(not(feature = "documents"))]
    let storage_mode = "bundle";

    #[cfg(feature = "documents")]
    let root_sig = fnv_bytes(
        0xcbf2_9ce4_8422_2325u64,
        session.root().as_os_str().as_encoded_bytes(),
    );
    #[cfg(not(feature = "documents"))]
    let root_sig = 0;

    #[cfg(feature = "documents")]
    let history_rev = session.position().0;
    #[cfg(not(feature = "documents"))]
    let history_rev = 0;

    let runtime_rev = session.runtime().revision();
    let graph_ptr = session
        .graph()
        .map_or(0, |g| std::ptr::from_ref(g) as usize);

    let mut universe_sig = fnv_str(active_u);
    if let Some((branch, uid, ir_hash, ..)) = session.multiverse_head() {
        if let Some(b) = branch {
            universe_sig = fnv_bytes(universe_sig ^ 0x1F, b.as_bytes());
        }
        universe_sig = fnv_bytes(universe_sig, &uid.0.to_le_bytes());
        universe_sig = fnv_bytes(universe_sig, ir_hash.as_bytes());
    }

    let capsule_sig = session
        .capsule_trust()
        .map(|t| u64::from_le_bytes(t.world_hash[..8].try_into().unwrap_or([0; 8])))
        .or_else(|| {
            session
                .forked_from()
                .map(|h| u64::from_le_bytes(h[..8].try_into().unwrap_or([0; 8])) ^ 1)
        })
        .unwrap_or(0);

    #[cfg(feature = "documents")]
    let overlay_sig = session.overlay_stamp_signature();
    #[cfg(not(feature = "documents"))]
    let overlay_sig = 0;

    CapsuleCacheKey {
        storage_mode,
        root_sig,
        history_rev,
        runtime_rev,
        graph_ptr,
        universe_sig,
        capsule_sig,
        overlay_sig,
    }
}

fn format_capsule_manifest(trust: &entelechy_session::capsule::CapsuleTrust) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Sealed World Capsule · {}\n", trust.title));
    out.push_str(&format!("uri:          ent://{}\n", trust.world_hash_hex()));
    out.push_str(&format!("author:       {}\n", trust.author_fingerprint));
    out.push_str(&format!("suite:        {}\n", trust.suite.name()));
    if let Some(parent) = trust.parent_world_hash {
        let hex: String = parent.iter().map(|b| format!("{b:02x}")).collect();
        out.push_str(&format!("parent:       ent://{hex}\n"));
    }
    out.push_str(&format!(
        "forkable:     {} ({} signed source files)\n",
        trust.forkable, trust.source_count
    ));
    out.push_str(&format!("sandboxed:    {}\n", trust.sandboxed));
    out.push_str(&format!("max-budget:   {}\n", trust.max_budget));
    if !trust.capabilities.is_empty() {
        out.push_str(&format!(
            "capabilities: {}\n",
            trust.capabilities.join(", ")
        ));
    }
    if !trust.packages.is_empty() {
        out.push_str(&format!("\n# Package Lineage ({})\n", trust.packages.len()));
        for pkg in &trust.packages {
            let auth = pkg
                .author_fingerprint()
                .map(|fp| format!(" · {fp}"))
                .unwrap_or_default();
            out.push_str(&format!(
                "  {}@{}  {}{auth}\n",
                pkg.name,
                pkg.edition,
                pkg.uri()
            ));
        }
    }
    if !trust.proofs.is_empty() {
        out.push_str(&format!(
            "\n# Compile-Time IR Proofs ({})\n",
            trust.proofs.len()
        ));
        for p in &trust.proofs {
            out.push_str(&format!("  {} [{}] {}\n", p.kernel_id, p.kind, p.summary));
        }
    }
    if !trust.ir_hashes.is_empty() {
        out.push_str(&format!(
            "\n# Verified IR Modules ({})\n",
            trust.ir_hashes.len()
        ));
        for (id, hash) in &trust.ir_hashes {
            out.push_str(&format!("  {id}  #{}\n", hash.short()));
        }
    }
    out
}

fn collect_sealed_capsule_entries(
    session: &Session,
    entries: &mut Vec<CapsuleEntry>,
    seen: &mut BTreeSet<String>,
) {
    if let Some(trust) = session.capsule_trust() {
        let manifest = format_capsule_manifest(trust);
        let meta = format!(
            "{} · {} IR · {} pkgs · {} proofs",
            trust.author_fingerprint,
            trust.ir_hashes.len(),
            trust.packages.len(),
            trust.proofs.len()
        );
        if seen.insert("capsule.manifest".to_owned()) {
            entries.push(make_entry(
                "capsule.manifest".to_owned(),
                CapsuleGroup::Scene,
                "PQ".to_owned(),
                meta,
                manifest,
                false,
                false,
            ));
        }
    }

    let sources = session.capsule_sources();
    let root_rel = sources
        .first()
        .map(|(r, _)| r.as_str())
        .unwrap_or("scene.esn");
    for (rel, text) in sources {
        if !seen.insert(rel.clone()) {
            continue;
        }
        let (group, syntax) = classify_entry(rel, root_rel);
        let lines = text.lines().count();
        let bytes = text.len() as u64;
        entries.push(make_entry(
            rel.clone(),
            group,
            format!("{lines}L"),
            format!("{lines} lines · {} · signed", fmt_bytes(bytes)),
            text.clone(),
            false,
            syntax,
        ));
    }

    if sources.is_empty() {
        for version in session.runtime().kernels() {
            if version.native().is_some() {
                continue;
            }
            let id = version.id().to_string();
            let src = version.source();
            if src.is_empty() {
                continue;
            }
            let rel = format!("kernels/{id}.ent");
            if !seen.insert(rel.clone()) {
                continue;
            }
            let lines = src.lines().count();
            let hash = version
                .semantic_hash()
                .map(|h| format!(" · #{}", h.short()))
                .unwrap_or_default();
            entries.push(make_entry(
                rel,
                CapsuleGroup::Kernels,
                format!("{lines}L"),
                format!("g{}{hash} · {lines} lines", version.generation().0),
                src.to_owned(),
                true,
                true,
            ));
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
            entries.push(make_entry(
                doc.relative.clone(),
                group,
                format!("{lines}L"),
                format!("{lines} lines · {}", fmt_bytes(bytes)),
                doc.text.clone(),
                mem_default || overlay_set.contains(doc.relative.as_str()),
                syntax,
            ));
        }

        for inp in &snap.editable_inputs {
            if !seen.insert(inp.relative.clone()) {
                continue;
            }
            let lines = inp.text.lines().count();
            let bytes = inp.text.len() as u64;
            entries.push(make_entry(
                inp.relative.clone(),
                CapsuleGroup::Data,
                format!("{lines}L"),
                format!("data · {lines} lines · {}", fmt_bytes(bytes)),
                inp.text.clone(),
                mem_default || overlay_set.contains(inp.relative.as_str()),
                false,
            ));
        }

        for field in &snap.field_inputs {
            if !seen.insert(field.relative.clone()) {
                continue;
            }
            let (hint, meta, body) = describe_field_entry(session, &field.name, &field.relative);
            entries.push(make_entry(
                field.relative.clone(),
                CapsuleGroup::Data,
                hint,
                meta,
                body,
                mem_default || overlay_set.contains(field.relative.as_str()),
                false,
            ));
        }

        // Include additional staged overlay files (e.g. freshly `:adopt`ed `.ent`
        // Kernels or `:bake`d `.field` files not yet wired into `scene.esn`).
        for rel in &snap.overlay_files {
            if !seen.insert(rel.clone()) {
                continue;
            }
            let (group, syntax) = classify_entry(rel, &snap.root_relative);
            if rel.to_ascii_lowercase().ends_with(".field") {
                entries.push(make_entry(
                    rel.clone(),
                    CapsuleGroup::Data,
                    ".field".to_owned(),
                    "Typed Field binary asset (in RAM overlay)".to_owned(),
                    format!(
                        "# Typed Field Asset (.field)\npath: {rel}\nstatus: staged in active universe RAM overlay\n\nBind in scene.esn with:\n  input my_field: Grid<Vec4> = \"{rel}\";\n"
                    ),
                    true,
                    false,
                ));
            } else if let Ok(text) = session.read_project_relative(rel) {
                let lines = text.lines().count();
                let bytes = text.len() as u64;
                entries.push(make_entry(
                    rel.clone(),
                    group,
                    format!("{lines}L"),
                    format!("{lines} lines · {} · staged", fmt_bytes(bytes)),
                    text,
                    true,
                    syntax,
                ));
            }
        }

        for asset in &snap.assets {
            if !seen.insert(asset.clone()) {
                continue;
            }
            entries.push(make_entry(
                asset.clone(),
                CapsuleGroup::Assets,
                "bin".to_owned(),
                "read-only capsule asset".to_owned(),
                format!(
                    "# Capsule Asset\npath: {asset}\nmode: {mode}\n\nBinary / read-only asset referenced by the active world.\n"
                ),
                false,
                false,
            ));
        }
    } else {
        // Fallback for sealed compiled `.entc` capsules / bundles without a document snapshot.
        collect_sealed_capsule_entries(session, &mut entries, &mut seen);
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
    let mut seen = BTreeSet::new();
    collect_sealed_capsule_entries(session, &mut entries, &mut seen);
    entries.sort_by(|a, b| {
        a.group
            .cmp(&b.group)
            .then_with(|| a.relative.cmp(&b.relative))
    });
    let mode = if session.capsule_trust().is_some() {
        "capsule"
    } else {
        "bundle"
    };
    (entries, mode)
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
    fn ensure_capsule_cache(
        &mut self,
        session: &Session,
        active_u: &str,
    ) -> Arc<CapsuleSnapshotCache> {
        let key = capsule_cache_key(session, active_u);
        if let Some(cached) = &self.capsule_cache
            && cached.key == key
        {
            return Arc::clone(cached);
        }
        let (entries, mode) = collect_capsule_entries(session);
        let tree_rows = build_tree_rows(&entries);
        let snap = Arc::new(CapsuleSnapshotCache {
            key,
            mode,
            entries,
            tree_rows,
        });
        self.capsule_cache = Some(Arc::clone(&snap));
        snap
    }

    fn ensure_code_layout(
        &mut self,
        text: &str,
        content_hash: u64,
        text_cols: usize,
        is_code: bool,
    ) -> Arc<CodeLayoutCache> {
        let key = CodeLayoutKey {
            text_hash: content_hash,
            text_len: text.len(),
            text_cols,
            theme: self.theme,
            is_code,
        };
        if let Some(cached) = &self.code_layout_cache
            && cached.key == key
        {
            return Arc::clone(cached);
        }
        let pal = self.theme.palette();
        let (visual_lines, digits) = build_code_visual_lines(text, text_cols, pal, is_code);
        let built = Arc::new(CodeLayoutCache {
            key,
            digits,
            visual_lines,
        });
        self.code_layout_cache = Some(Arc::clone(&built));
        built
    }

    /// Returns the currently selected `CAPSULE` document text directly from the
    /// snapshot cache for one-click clipboard copy without per-frame cloning.
    pub(super) fn selected_capsule_text(&self) -> Option<String> {
        let cache = self.capsule_cache.as_ref()?;
        if cache.entries.is_empty() {
            return None;
        }
        let idx = self
            .selected_capsule_item
            .as_deref()
            .and_then(|wanted| {
                cache
                    .entries
                    .iter()
                    .position(|e| e.relative == wanted)
                    .or_else(|| {
                        cache
                            .entries
                            .iter()
                            .position(|e| e.relative.ends_with(wanted))
                    })
            })
            .unwrap_or(0);
        Some(cache.entries[idx].content.clone())
    }

    /// Opens the `CAPSULE` tab and focuses the specified relative capsule path.
    pub fn open_capsule_item(&mut self, relative: &str) {
        self.open = true;
        self.tab = InspectorTab::Capsule;
        self.param_edit = None;
        self.scrub = None;
        self.cmd_focused = false;
        self.capsule_cache = None;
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

        let cache = self.ensure_capsule_cache(session, &active_u);
        let entries = &cache.entries;
        let tree_rows = &cache.tree_rows;
        let mode = cache.mode;
        self.capsule_count_cache = entries.len();

        if entries.is_empty() {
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
        let sel_rel = entries[sel_idx].relative.as_str();
        if self.selected_capsule_item.as_deref() != Some(sel_rel) {
            self.selected_capsule_item = Some(sel_rel.to_owned());
            self.capsule_view_scroll = 0;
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
            entry.content_hash,
            entry.raw_lines,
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
