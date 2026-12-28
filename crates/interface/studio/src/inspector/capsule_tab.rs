//! `CAPSULE` tab rendering: living capsule file tree (with collapsible groups,
//! collapsible edge rail, and live file + content search) paired with the
//! shared line-numbered, block-foldable read-only code X-Ray viewer.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use entelechy_session::Session;
use entelechy_stage::hud;

use super::code_view::{contains_ci, fnv_bytes, fnv_str, render_code_viewport};
use super::helpers::fmt_bytes;
use super::icons::{StudioIcon, draw_icon};
use super::render::{blend_rect_argb, draw_tapered_h, draw_tapered_v};
use super::syntax::SyntaxMode;
use super::{
    CollapsedEdgeSide, HitTarget, Inspector, InspectorFrameInfo, InspectorTab, PaneCollapse, Rect,
    ScrollKind, SplitterKind,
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
    const fn id(self) -> u8 {
        match self {
            Self::Scene => 0,
            Self::Kernels => 1,
            Self::Data => 2,
            Self::Replays => 3,
            Self::Assets => 4,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Scene => "scene",
            Self::Kernels => "kernels",
            Self::Data => "data",
            Self::Replays => "replays",
            Self::Assets => "assets",
        }
    }

    const fn icon(self) -> StudioIcon {
        match self {
            Self::Scene => StudioIcon::DocScene,
            Self::Kernels => StudioIcon::DocKernel,
            Self::Data => StudioIcon::DocField,
            Self::Replays => StudioIcon::DocReplay,
            Self::Assets => StudioIcon::DocAsset,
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
    syntax: SyntaxMode,
    #[cfg_attr(not(feature = "documents"), allow(dead_code))]
    editable: bool,
}

#[derive(Clone, Copy, Debug)]
enum TreeRow {
    Header(CapsuleGroup, usize, bool),
    Item(usize, usize),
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CapsuleSearchCacheKey {
    snap_key: CapsuleCacheKey,
    query_hash: u64,
}

#[derive(Debug)]
pub(super) struct CapsuleTreeSearchCache {
    key: CapsuleSearchCacheKey,
    /// Matched `(entry_idx, content_match_lines)` pairs.
    matches: Vec<(usize, usize)>,
}

fn classify_entry(relative: &str, root_relative: &str) -> (CapsuleGroup, SyntaxMode) {
    if relative == root_relative {
        return (CapsuleGroup::Scene, SyntaxMode::Code);
    }
    let mode = SyntaxMode::for_path(relative);
    let group = match Path::new(relative)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("ent" | "esn") => CapsuleGroup::Kernels,
        Some("replay") => CapsuleGroup::Replays,
        Some("csv" | "json" | "txt" | "cad" | "field") => CapsuleGroup::Data,
        _ => CapsuleGroup::Assets,
    };
    (group, mode)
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

#[allow(clippy::too_many_arguments)]
fn make_entry(
    relative: String,
    group: CapsuleGroup,
    hint: String,
    meta: String,
    content: String,
    in_memory: bool,
    syntax: SyntaxMode,
    #[cfg_attr(not(feature = "documents"), allow(dead_code))] editable: bool,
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
        editable,
    }
}

fn build_tree_rows(
    entries: &[CapsuleEntry],
    folded_groups: &BTreeSet<u8>,
    filtered: Option<&[(usize, usize)]>,
) -> Vec<TreeRow> {
    let mut tree_rows: Vec<TreeRow> = Vec::new();
    for group in [
        CapsuleGroup::Scene,
        CapsuleGroup::Kernels,
        CapsuleGroup::Data,
        CapsuleGroup::Replays,
        CapsuleGroup::Assets,
    ] {
        let group_items: Vec<(usize, usize)> = if let Some(matches) = filtered {
            matches
                .iter()
                .copied()
                .filter(|(idx, _)| entries[*idx].group == group)
                .collect()
        } else {
            entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.group == group)
                .map(|(i, _)| (i, 0))
                .collect()
        };
        if !group_items.is_empty() {
            // While searching, auto-peek folded groups so matching files are never hidden.
            let is_folded = filtered.is_none() && folded_groups.contains(&group.id());
            tree_rows.push(TreeRow::Header(group, group_items.len(), is_folded));
            if !is_folded {
                for (idx, content_hits) in group_items {
                    tree_rows.push(TreeRow::Item(idx, content_hits));
                }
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
                SyntaxMode::Plain,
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
            false,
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
                SyntaxMode::Code,
                false,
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
                true,
            ));
        }

        for inp in &snap.editable_inputs {
            if !seen.insert(inp.relative.clone()) {
                continue;
            }
            let syntax = SyntaxMode::for_path(&inp.relative);
            let lines = inp.text.lines().count();
            let bytes = inp.text.len() as u64;
            entries.push(make_entry(
                inp.relative.clone(),
                CapsuleGroup::Data,
                format!("{lines}L"),
                format!("data · {lines} lines · {}", fmt_bytes(bytes)),
                inp.text.clone(),
                mem_default || overlay_set.contains(inp.relative.as_str()),
                syntax,
                true,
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
                SyntaxMode::Plain,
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
                    SyntaxMode::Plain,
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
                    true,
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
                SyntaxMode::Plain,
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
    /// Synchronizes the active Multiverse universe for shared `CAPSULE` /
    /// `GRAPH [kernel]` code editing, clearing per-branch drafts only on an
    /// actual universe transition (never when initializing from `None`, so
    /// editors opened before the first render frame are preserved).
    pub(super) fn sync_capsule_universe(
        &mut self,
        session: &Session,
        info: &InspectorFrameInfo,
    ) -> String {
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
        if let Some(prev_u) = self.capsule_ui.universe.as_deref()
            && prev_u != active_u.as_str()
        {
            self.capsule_ui.editor = None;
            self.capsule_ui.drafts.clear();
            self.capsule_ui.editor_selecting = false;
            self.capsule_ui.tree_scroll = 0;
            self.capsule_ui.view_scroll = 0;
            self.graph_ui.kernel_editing = false;
            self.graph_ui.kernel_edit_target = None;
            self.graph_ui.kernel_focus_cache = None;
        }
        self.capsule_ui.universe = Some(active_u.clone());
        active_u
    }

    /// Returns `true` when `relative` has unsaved changes in either the active
    /// `CodeEditor` or the per-file `drafts` store.
    pub(super) fn has_dirty_draft_for(&self, relative: &str) -> bool {
        self.capsule_ui
            .editor
            .as_ref()
            .is_some_and(|ed| ed.relative == relative && ed.is_dirty())
            || self
                .capsule_ui
                .drafts
                .get(relative)
                .is_some_and(|ed| ed.is_dirty())
    }

    /// Zero-copy external sync of the active `CodeEditor` against the cached
    /// [`CapsuleSnapshotCache`]. Returns `true` when the editor's backing file
    /// still exists and remains editable; `false` if deleted or read-only.
    pub(super) fn sync_active_editor_with_capsule(
        &mut self,
        session: &Session,
        active_u: &str,
    ) -> bool {
        let Some(ed_rel) = self.capsule_ui.editor.as_ref().map(|e| e.relative.clone()) else {
            return false;
        };
        let cache = self.ensure_capsule_cache(session, active_u);
        let Some(entry) = cache
            .entries
            .iter()
            .find(|e| e.relative == ed_rel)
            .or_else(|| cache.entries.iter().find(|e| e.relative.ends_with(&ed_rel)))
        else {
            return false;
        };
        if !entry.editable {
            return false;
        }
        if let Some(ed) = &mut self.capsule_ui.editor {
            let _ = ed.sync_external(&entry.content, entry.content_hash);
        }
        true
    }

    pub(super) fn ensure_capsule_cache(
        &mut self,
        session: &Session,
        active_u: &str,
    ) -> Arc<CapsuleSnapshotCache> {
        let key = capsule_cache_key(session, active_u);
        if let Some(cached) = &self.capsule_ui.cache
            && cached.key == key
        {
            return Arc::clone(cached);
        }
        let (entries, mode) = collect_capsule_entries(session);
        let snap = Arc::new(CapsuleSnapshotCache { key, mode, entries });
        self.capsule_ui.cache = Some(Arc::clone(&snap));
        snap
    }

    fn ensure_capsule_tree_search(
        &mut self,
        snap: &CapsuleSnapshotCache,
        query_lower: &str,
    ) -> Arc<CapsuleTreeSearchCache> {
        let key = CapsuleSearchCacheKey {
            snap_key: snap.key,
            query_hash: fnv_str(query_lower),
        };
        if let Some(cached) = &self.capsule_ui.tree_search_cache
            && cached.key == key
        {
            return Arc::clone(cached);
        }
        let mut matches = Vec::new();
        for (idx, entry) in snap.entries.iter().enumerate() {
            let name_hit = contains_ci(&entry.relative, query_lower);
            let content_hits = entry
                .content
                .lines()
                .filter(|line| contains_ci(line, query_lower))
                .count();
            if name_hit || content_hits > 0 {
                matches.push((idx, content_hits));
            }
        }
        let built = Arc::new(CapsuleTreeSearchCache { key, matches });
        self.capsule_ui.tree_search_cache = Some(Arc::clone(&built));
        built
    }

    /// Steps to the next/previous in-buffer search match inside the active
    /// shared `CodeEditor` (used by both `CAPSULE` and `GRAPH [kernel]`).
    pub(super) fn step_active_editor_search(
        &mut self,
        query_lower: &str,
        forward: bool,
        advance: bool,
    ) -> bool {
        let Some(ed) = &mut self.capsule_ui.editor else {
            return false;
        };
        let matches_len = ed.cached_matches(query_lower).len();
        self.layout.search_total = matches_len;
        if matches_len == 0 {
            self.layout.search_current = 0;
            self.bump();
            return true;
        }
        if advance {
            self.search.match_idx = if forward {
                (self.search.match_idx + 1) % matches_len
            } else {
                (self.search.match_idx + matches_len - 1) % matches_len
            };
        } else {
            self.search.match_idx %= matches_len;
        }
        let (ml, mc, mlen) = ed.cached_matches(query_lower)[self.search.match_idx];
        self.layout.search_current = self.search.match_idx + 1;
        ed.jump_to_match(ml, mc, mlen);
        self.bump();
        true
    }

    /// Jumps to the next/previous in-document search match inside the active
    /// `CAPSULE` item (supporting both the live `CodeEditor` buffer and the
    /// read-only X-Ray viewer with auto-unfolding and cross-file fallback).
    pub(super) fn step_capsule_search(&mut self, forward: bool, advance: bool) {
        let query_lower = self.search.query.trim().to_lowercase();
        if query_lower.is_empty() {
            return;
        }
        if self.step_active_editor_search(&query_lower, forward, advance) {
            return;
        }
        let Some(cache) = self.capsule_ui.cache.clone() else {
            return;
        };
        if cache.entries.is_empty() {
            return;
        }
        let mut sel_idx = self
            .capsule_ui
            .selected_item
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

        let entry = &cache.entries[sel_idx];
        let mut sc = self.ensure_code_matches(&entry.content, entry.content_hash, &query_lower);
        if sc.match_lines.is_empty() {
            let tree_hits = self.ensure_capsule_tree_search(&cache, &query_lower);
            if let Some(&(next_idx, _)) = tree_hits
                .matches
                .iter()
                .find(|(_, hits)| *hits > 0)
                .or_else(|| tree_hits.matches.first())
                && next_idx != sel_idx
            {
                sel_idx = next_idx;
                self.capsule_ui.selected_item = Some(cache.entries[sel_idx].relative.clone());
                self.capsule_ui.view_scroll = 0;
                self.search.match_idx = 0;
                let next_entry = &cache.entries[sel_idx];
                sc = self.ensure_code_matches(
                    &next_entry.content,
                    next_entry.content_hash,
                    &query_lower,
                );
            }
        }
        if sc.match_lines.is_empty() {
            return;
        }
        let len = sc.match_lines.len();
        if advance {
            self.search.match_idx = if forward {
                (self.search.match_idx + 1) % len
            } else {
                (self.search.match_idx + len - 1) % len
            };
        } else {
            self.search.match_idx %= len;
        }
        let target_line = sc.match_lines[self.search.match_idx];
        let active_entry = &cache.entries[sel_idx];
        self.reveal_code_line(
            active_entry.content_hash,
            &active_entry.content,
            active_entry.syntax.is_code(),
            target_line,
            true,
        );
    }

    /// Opens the live in-place code editor for the currently selected `CAPSULE`
    /// `.ent` / `.esn` / `.replay` document (no-op if read-only or binary).
    pub(super) fn start_capsule_edit(&mut self, session: &Session) -> bool {
        self.start_capsule_edit_at(session, None, None)
    }

    /// Opens the live in-place code editor, restoring any stashed dirty draft
    /// for the file, and optionally jumping to a 1-based line or `node <id>`.
    pub(super) fn start_capsule_edit_at(
        &mut self,
        session: &Session,
        line_1based: Option<usize>,
        node_id: Option<&str>,
    ) -> bool {
        #[cfg(feature = "documents")]
        if !session.scene_is_writable() {
            return false;
        }
        #[cfg(not(feature = "documents"))]
        {
            let _ = (session, line_1based, node_id);
            false
        }
        #[cfg(feature = "documents")]
        {
            let active_u = session
                .multiverse_head()
                .and_then(|(b, ..)| b.map(str::to_owned))
                .or_else(|| self.capsule_ui.universe.clone())
                .unwrap_or_else(|| "main".to_owned());
            self.capsule_ui.universe = Some(active_u.clone());
            let cache = self.ensure_capsule_cache(session, &active_u);
            if cache.entries.is_empty() {
                return false;
            }
            let idx = self
                .capsule_ui
                .selected_item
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
            let entry = &cache.entries[idx];
            if !entry.editable {
                return false;
            }
            let is_root = entry.group == CapsuleGroup::Scene;
            let mut ed = if let Some(mut draft) = self.capsule_ui.drafts.remove(&entry.relative) {
                let _ = draft.sync_external(&entry.content, entry.content_hash);
                draft
            } else {
                super::code_editor::CodeEditor::open(
                    entry.relative.clone(),
                    is_root,
                    &entry.content,
                )
            };
            if let Some(l) = line_1based {
                ed.jump_to_line_col(l, Some(1));
            } else if let Some(nid) = node_id {
                ed.jump_to_node_decl(nid);
            }
            self.capsule_ui.selected_item = Some(entry.relative.clone());
            self.capsule_ui.editor = Some(ed);
            self.capsule_ui.editor_selecting = false;
            self.search.focused = false;
            self.session_ui.cmd_focused = false;
            self.graph_ui.param_edit = None;
            self.bump();
            true
        }
    }

    /// Exits inline `GRAPH [kernel]` edit mode without discarding unsaved
    /// changes: any dirty buffer is stashed into `capsule_ui.drafts` so
    /// resuming later or opening `CAPSULE` preserves every edit seamlessly.
    pub(super) fn stash_graph_kernel_edit(&mut self) -> bool {
        if !self.graph_ui.kernel_editing {
            return false;
        }
        self.graph_ui.kernel_editing = false;
        self.graph_ui.kernel_edit_target = None;
        self.graph_ui.kernel_focus_cache = None;
        self.capsule_ui.editor_selecting = false;
        if let Some(ed) = self.capsule_ui.editor.take()
            && ed.is_dirty()
        {
            self.capsule_ui.drafts.insert(ed.relative.clone(), ed);
        }
        true
    }

    /// Mounts the shared [`CodeEditor`] inline inside `GRAPH -> [kernel]` on
    /// the selected node's writable owning document (or root `scene.esn` when
    /// no node is selected), adopting any open/stashed draft and focusing the
    /// active `kernel <id> { ... }` block. Returns `false` for read-only
    /// `.entpkg`, sealed `.entc`, `native.*`, and uncommitted draft nodes.
    pub(super) fn start_graph_kernel_edit(
        &mut self,
        session: &Session,
        clicked_line_1based: Option<usize>,
    ) -> bool {
        #[cfg(feature = "documents")]
        if !session.scene_is_writable() {
            return false;
        }
        #[cfg(not(feature = "documents"))]
        {
            let _ = (session, clicked_line_1based);
            false
        }
        #[cfg(feature = "documents")]
        {
            self.graph.sync_layout(session);
            let detail = self
                .graph
                .selected()
                .and_then(|id| self.graph.inspect_node(session, id, &[]));
            let kview = self.ensure_kernel_view(session, detail.as_ref());
            if !kview.inline_editable {
                return false;
            }
            let Some(rel) = kview.owner_item.clone() else {
                return false;
            };
            self.invalidate_disk_capsule_cache();
            let active_u = session
                .multiverse_head()
                .and_then(|(b, ..)| b.map(str::to_owned))
                .or_else(|| self.capsule_ui.universe.clone())
                .unwrap_or_else(|| "main".to_owned());
            self.capsule_ui.universe = Some(active_u.clone());
            let cache = self.ensure_capsule_cache(session, &active_u);
            let Some(entry) = cache
                .entries
                .iter()
                .find(|e| e.relative == rel)
                .or_else(|| cache.entries.iter().find(|e| e.relative.ends_with(&rel)))
            else {
                return false;
            };
            if !entry.editable {
                return false;
            }
            let target_rel = entry.relative.clone();
            let is_root = entry.group == CapsuleGroup::Scene;
            let live_content = entry.content.clone();
            let live_hash = entry.content_hash;

            // Single Source of Truth: adopt active editor if already open on this
            // file, otherwise stash any other dirty editor and restore/open target.
            let mut resumed_existing = false;
            let mut ed = if self
                .capsule_ui
                .editor
                .as_ref()
                .is_some_and(|e| e.relative == target_rel)
            {
                resumed_existing = true;
                let mut cur = self.capsule_ui.editor.take().expect("checked");
                let _ = cur.sync_external(&live_content, live_hash);
                cur
            } else {
                if let Some(prev) = self.capsule_ui.editor.take()
                    && prev.is_dirty()
                {
                    self.capsule_ui.drafts.insert(prev.relative.clone(), prev);
                }
                if let Some(mut draft) = self.capsule_ui.drafts.remove(&target_rel) {
                    resumed_existing = true;
                    let _ = draft.sync_external(&live_content, live_hash);
                    draft
                } else {
                    super::code_editor::CodeEditor::open(target_rel.clone(), is_root, &live_content)
                }
            };

            let focus_range = kview
                .kernel_id
                .as_deref()
                .and_then(|kid| super::graph_tab::find_kernel_line_range(&ed.lines, kid))
                .or_else(|| {
                    detail.as_ref().and_then(|d| {
                        super::graph_tab::find_scene_decl_line_range(&ed.lines, d.kind, &d.id)
                    })
                });

            if let Some(clicked_l) = clicked_line_1based {
                if kview.content_hash == live_hash {
                    ed.jump_to_line_col(clicked_l, Some(1));
                } else if let Some((s0, s1)) = focus_range {
                    let src_lines: Vec<String> = kview
                        .source
                        .split('\n')
                        .map(|l| l.trim_end_matches('\r').to_owned())
                        .collect();
                    let src_k_start = kview
                        .kernel_id
                        .as_deref()
                        .and_then(|kid| super::graph_tab::find_kernel_line_range(&src_lines, kid))
                        .map(|(a, _)| a)
                        .unwrap_or(0);
                    let rel_off = clicked_l.saturating_sub(1).saturating_sub(src_k_start);
                    let target_line = (s0 + rel_off + 1).clamp(s0 + 1, s1 + 1);
                    ed.jump_to_line_col(target_line, Some(1));
                } else {
                    ed.jump_to_line_col(clicked_l, Some(1));
                }
            } else if let Some((s0, s1)) = focus_range {
                let inside_focus = resumed_existing && ed.cursor_line >= s0 && ed.cursor_line <= s1;
                if !inside_focus {
                    ed.jump_to_line_col(s0 + 1, Some(1));
                }
            } else if !resumed_existing && let Some(d) = detail.as_ref() {
                ed.jump_to_node_decl(&d.id);
            }

            self.capsule_ui.selected_item = Some(target_rel);
            self.capsule_ui.editor = Some(ed);
            self.capsule_ui.editor_selecting = false;
            self.graph_ui.pane_mode = super::GraphPaneMode::Kernel;
            self.graph_ui.params_collapsed = false;
            self.graph_ui.kernel_editing = true;
            self.graph_ui.kernel_edit_target = detail.map(|d| d.id);
            self.graph_ui.kernel_focus_cache = None;
            self.search.focused = false;
            self.session_ui.cmd_focused = false;
            self.graph_ui.param_edit = None;
            self.graph_ui.param_popover = None;
            self.graph_ui.scrub = None;
            self.bump();
            true
        }
    }

    /// Returns the currently selected `CAPSULE` document text directly from the
    /// snapshot cache for one-click clipboard copy without per-frame cloning.
    pub(super) fn selected_capsule_text(&self) -> Option<String> {
        let cache = self.capsule_ui.cache.as_ref()?;
        if cache.entries.is_empty() {
            return None;
        }
        let idx = self
            .capsule_ui
            .selected_item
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

    /// Drops the cached capsule snapshot only when backed by mutable disk files
    /// (where external edits can occur between tab visits). Immutable sealed
    /// `.entc` capsules and RAM/fork worlds already track every mutation via
    /// [`CapsuleCacheKey`] and stay O(1)-warm across tab switches.
    pub(super) fn invalidate_disk_capsule_cache(&mut self) {
        if self
            .capsule_ui
            .cache
            .as_ref()
            .is_some_and(|c| c.mode == "disk")
        {
            self.capsule_ui.cache = None;
        }
    }

    /// Opens the `CAPSULE` tab and focuses the specified relative capsule path.
    pub fn open_capsule_item(&mut self, relative: &str) {
        let clean = relative.trim().replace('\\', "/");
        if !clean.is_empty()
            && self
                .capsule_ui
                .editor
                .as_ref()
                .is_some_and(|ed| ed.relative != clean)
            && let Some(prev) = self.capsule_ui.editor.take()
        {
            if prev.is_dirty() {
                self.capsule_ui.drafts.insert(prev.relative.clone(), prev);
            }
            self.capsule_ui.editor_selecting = false;
        }
        self.open = true;
        self.tab = InspectorTab::Capsule;
        self.graph_ui.kernel_editing = false;
        self.graph_ui.kernel_edit_target = None;
        self.graph_ui.kernel_focus_cache = None;
        self.graph_ui.param_edit = None;
        self.graph_ui.scrub = None;
        self.session_ui.cmd_focused = false;
        self.search.focused = false;
        self.invalidate_disk_capsule_cache();
        if !clean.is_empty() {
            self.capsule_ui.selected_item = Some(clean.clone());
            if self.capsule_ui.editor.is_none()
                && let Some(draft) = self.capsule_ui.drafts.remove(&clean)
            {
                self.capsule_ui.editor = Some(draft);
            }
        }
        self.capsule_ui.view_scroll = 0;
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
        let active_u = self.sync_capsule_universe(session, info);

        let cache = self.ensure_capsule_cache(session, &active_u);
        let entries = &cache.entries;
        let mode = cache.mode;
        self.capsule_ui.count_cache = entries.len();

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

        let search_lower = if self.search.open && !self.search.query.trim().is_empty() {
            self.search.query.trim().to_lowercase()
        } else {
            String::new()
        };
        let tree_search = if !search_lower.is_empty() {
            Some(self.ensure_capsule_tree_search(&cache, &search_lower))
        } else {
            None
        };
        let tree_rows = build_tree_rows(
            entries,
            &self.capsule_ui.folded_groups,
            tree_search.as_ref().map(|c| c.matches.as_slice()),
        );

        // Resolve active selection (exact match -> suffix match -> first entry).
        let sel_idx = self
            .capsule_ui
            .selected_item
            .as_deref()
            .and_then(|wanted| {
                entries
                    .iter()
                    .position(|e| e.relative == wanted)
                    .or_else(|| entries.iter().position(|e| e.relative.ends_with(wanted)))
            })
            .unwrap_or(0);
        let sel_rel = entries[sel_idx].relative.as_str();
        if self.capsule_ui.selected_item.as_deref() != Some(sel_rel) {
            self.capsule_ui.selected_item = Some(sel_rel.to_owned());
            self.capsule_ui.view_scroll = 0;
        }

        let wide = width >= 480 * s;
        let edge_t = 8 * s;
        let edge_gap = 2 * s;
        let (tree_pane, view_pane) = if self.capsule_ui.tree_collapsed {
            if wide {
                self.draw_collapsed_pane_edge(
                    panel,
                    ox,
                    oy,
                    pad_x,
                    top_y,
                    edge_t,
                    avail_h,
                    CollapsedEdgeSide::Left,
                    false,
                    HitTarget::ToggleCapsuleTree,
                    s,
                );
                let vx = pad_x + edge_t + edge_gap;
                let vw = full_w.saturating_sub(edge_t + edge_gap);
                (None, Some((vx, top_y, vw, avail_h)))
            } else {
                self.draw_collapsed_pane_edge(
                    panel,
                    ox,
                    oy,
                    pad_x,
                    top_y,
                    full_w,
                    edge_t,
                    CollapsedEdgeSide::Top,
                    false,
                    HitTarget::ToggleCapsuleTree,
                    s,
                );
                let vy = top_y + edge_t + edge_gap;
                let vh = avail_h.saturating_sub(edge_t + edge_gap);
                (None, Some((pad_x, vy, full_w, vh)))
            }
        } else if self.capsule_ui.view_collapsed {
            if wide {
                let tw = full_w.saturating_sub(edge_t + edge_gap).max(48 * s);
                self.draw_collapsed_pane_edge(
                    panel,
                    ox,
                    oy,
                    pad_x + tw + edge_gap,
                    top_y,
                    edge_t,
                    avail_h,
                    CollapsedEdgeSide::Right,
                    false,
                    HitTarget::SplitterFold {
                        kind: SplitterKind::Capsule,
                        side: PaneCollapse::None,
                    },
                    s,
                );
                (Some((pad_x, top_y, tw, avail_h)), None)
            } else {
                let th = avail_h.saturating_sub(edge_t + edge_gap).max(48 * s);
                self.draw_collapsed_pane_edge(
                    panel,
                    ox,
                    oy,
                    pad_x,
                    top_y + th + edge_gap,
                    full_w,
                    edge_t,
                    CollapsedEdgeSide::Bottom,
                    false,
                    HitTarget::SplitterFold {
                        kind: SplitterKind::Capsule,
                        side: PaneCollapse::None,
                    },
                    s,
                );
                (Some((pad_x, top_y, full_w, th)), None)
            }
        } else if wide {
            let gap = 10 * s;
            let usable_w = full_w.saturating_sub(gap);
            self.layout.split_span = usable_w;
            let min_tree = 108 * s;
            let max_tree = usable_w.saturating_sub(140 * s).max(min_tree);
            let tw = ((usable_w as f32 * self.dock_geom.capsule_split_ratio).round() as u32)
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
            (
                Some((pad_x, top_y, tw, avail_h)),
                Some((vx, top_y, vw, avail_h)),
            )
        } else {
            let gap = 9 * s;
            let usable_h = avail_h.saturating_sub(gap);
            self.layout.split_span = usable_h;
            let min_tree = 48 * s;
            let max_tree = usable_h.saturating_sub(64 * s).max(min_tree);
            let th = ((usable_h as f32 * self.dock_geom.capsule_split_ratio).round() as u32)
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
            (
                Some((pad_x, top_y, full_w, th)),
                Some((pad_x, vy, full_w, vh)),
            )
        };

        let hdr_h = 13 * s;

        // ---- 1. Left Living Capsule Tree Pane (when unfolded) ----
        if let Some((tree_x, tree_y, tree_w, tree_h)) = tree_pane {
            let mode_badge = match mode {
                "memory" => ("RAM", StudioIcon::TabCapsule, pal.accent),
                "fork" => ("FORK", StudioIcon::Universe, pal.accent),
                "capsule" => ("SEALED", StudioIcon::Shield, pal.ok),
                "disk" => ("DISK", StudioIcon::TabCapsule, pal.secondary),
                "organ" => ("ORGAN", StudioIcon::TabCapsule, pal.secondary),
                _ => ("MEM", StudioIcon::TabCapsule, pal.muted),
            };
            let badge_w = (mode_badge.0.len() as u32 * cell_w + 15) * s;
            blend_rect_argb(
                panel,
                tree_x,
                tree_y,
                badge_w,
                hdr_h,
                crate::theme::scale_alpha(pal.btn_bg, 1, 2),
            );
            draw_tapered_h(
                panel,
                tree_x + s,
                tree_y + hdr_h.saturating_sub(s),
                badge_w.saturating_sub(2 * s),
                s,
                mode_badge.2,
            );
            draw_icon(
                panel,
                tree_x + 3 * s,
                tree_y + hdr_h.saturating_sub(7 * s) / 2,
                s,
                mode_badge.2,
                mode_badge.1,
            );
            hud::draw_text_argb(
                panel,
                mode_badge.0,
                tree_x + 12 * s,
                tree_y + 3 * s,
                s,
                mode_badge.0.len(),
                mode_badge.2,
            );
            let fold_btn_w = 13 * s;
            let fold_btn_x = tree_x + tree_w.saturating_sub(fold_btn_w);
            self.draw_icon_button(
                panel,
                ox,
                oy,
                fold_btn_x,
                tree_y,
                fold_btn_w,
                hdr_h,
                if wide {
                    StudioIcon::ChevronLeft
                } else {
                    StudioIcon::ChevronUp
                },
                s,
                false,
                HitTarget::ToggleCapsuleTree,
            );
            let scope_lbl = if let Some(ts) = &tree_search {
                format!("{}/{} match", ts.matches.len(), entries.len())
            } else if info.stage_worlds >= 2 {
                format!("{active_u} · {}", entries.len())
            } else {
                format!("{} items", entries.len())
            };
            let scope_x = tree_x + badge_w + 5 * s;
            let scope_cols = (fold_btn_x.saturating_sub(scope_x + 3 * s) / char_w).max(3) as usize;
            hud::draw_text_argb(
                panel,
                &scope_lbl,
                scope_x,
                tree_y + 3 * s,
                s,
                scope_cols,
                if tree_search.is_some() {
                    pal.accent
                } else {
                    pal.muted
                },
            );

            let list_y = tree_y + hdr_h + 4 * s;
            let list_h = tree_h.saturating_sub(hdr_h + 4 * s);
            let row_h = 13 * s;
            let visible_tree = (list_h / row_h).max(1) as usize;
            let total_tree = tree_rows.len();
            self.layout.capsule_tree_visible = visible_tree;
            self.layout.capsule_tree_total = total_tree;
            let max_tree_scroll = total_tree.saturating_sub(visible_tree);
            if self.capsule_ui.tree_scroll > max_tree_scroll {
                self.capsule_ui.tree_scroll = max_tree_scroll;
            }
            let sb_pad = if total_tree > visible_tree { 8 * s } else { 0 };
            let row_w = tree_w.saturating_sub(sb_pad);

            if tree_rows.is_empty() {
                hud::draw_text_argb(
                    panel,
                    "no matching files",
                    tree_x + 4 * s,
                    list_y + 3 * s,
                    s,
                    (row_w / char_w).max(6) as usize,
                    pal.muted,
                );
            } else {
                for (vi, row) in tree_rows
                    .iter()
                    .skip(self.capsule_ui.tree_scroll)
                    .take(visible_tree)
                    .enumerate()
                {
                    let ry = list_y + vi as u32 * row_h;
                    match *row {
                        TreeRow::Header(group, count, is_folded) => {
                            let hrect = Rect {
                                x: ox + tree_x,
                                y: oy + ry,
                                w: row_w,
                                h: row_h.saturating_sub(s),
                            };
                            let hovered = self
                                .hover_pos
                                .is_some_and(|(hx, hy)| hrect.contains(hx, hy));
                            if hovered {
                                blend_rect_argb(
                                    panel,
                                    tree_x,
                                    ry,
                                    row_w,
                                    row_h.saturating_sub(s),
                                    crate::theme::scale_alpha(pal.row_hover_bg, 3, 4),
                                );
                            }
                            let col = if is_folded || hovered {
                                pal.ivory
                            } else {
                                pal.muted
                            };
                            let icon_y = ry + row_h.saturating_sub(8 * s) / 2;
                            draw_icon(
                                panel,
                                tree_x + 2 * s,
                                icon_y,
                                s,
                                col,
                                if is_folded {
                                    StudioIcon::ChevronRight
                                } else {
                                    StudioIcon::ChevronDown
                                },
                            );
                            let grp_ink = match group {
                                CapsuleGroup::Scene => pal.accent,
                                CapsuleGroup::Kernels => pal.node_normal,
                                CapsuleGroup::Data => pal.secondary,
                                CapsuleGroup::Replays => pal.node_output,
                                CapsuleGroup::Assets => pal.muted,
                            };
                            draw_icon(panel, tree_x + 11 * s, icon_y, s, grp_ink, group.icon());
                            let lbl = format!("{} ({count})", group.label());
                            let txt_x = tree_x + 21 * s;
                            hud::draw_text_argb(
                                panel,
                                &lbl,
                                txt_x,
                                ry + 3 * s,
                                s,
                                (row_w.saturating_sub(23 * s) / char_w).max(4) as usize,
                                col,
                            );
                            if tree_search.is_none() {
                                self.layout
                                    .hits
                                    .push((hrect, HitTarget::ToggleCapsuleGroup(group.id())));
                            }
                        }
                        TreeRow::Item(idx, content_hits) => {
                            let entry = &entries[idx];
                            let is_sel = idx == sel_idx;
                            let rect = Rect {
                                x: ox + tree_x,
                                y: oy + ry,
                                w: row_w,
                                h: row_h.saturating_sub(s),
                            };
                            let hovered =
                                self.hover_pos.is_some_and(|(hx, hy)| rect.contains(hx, hy));
                            let bg = if is_sel {
                                crate::theme::scale_alpha(pal.row_sel_bg, 5, 6)
                            } else if hovered {
                                crate::theme::scale_alpha(pal.row_hover_bg, 3, 4)
                            } else {
                                crate::theme::scale_alpha(pal.card_bg, 1, 3)
                            };
                            blend_rect_argb(panel, tree_x, ry, row_w, row_h.saturating_sub(s), bg);
                            if is_sel {
                                draw_tapered_v(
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
                            let file_icon = StudioIcon::for_capsule_path(&entry.relative);
                            let icon_ink = match file_icon {
                                StudioIcon::Shield => pal.ok,
                                StudioIcon::DocScene => pal.accent,
                                StudioIcon::DocKernel => pal.node_normal,
                                StudioIcon::DocField => pal.secondary,
                                StudioIcon::DocTable => pal.ok,
                                StudioIcon::DocReplay => pal.node_output,
                                _ => pal.muted,
                            };
                            let icon_x = tree_x + 5 * s;
                            let icon_y = ry + row_h.saturating_sub(8 * s) / 2;
                            draw_icon(panel, icon_x, icon_y, s, icon_ink, file_icon);
                            let has_dirty_draft =
                                self.capsule_ui.editor.as_ref().is_some_and(|ed| {
                                    ed.relative == entry.relative && ed.is_dirty()
                                }) || self
                                    .capsule_ui
                                    .drafts
                                    .get(&entry.relative)
                                    .is_some_and(|ed| ed.is_dirty());
                            if has_dirty_draft {
                                // Crisp amber dot signaling unsaved live edits in this file.
                                hud::fill_rect_argb(
                                    panel,
                                    icon_x + 6 * s,
                                    icon_y,
                                    2 * s,
                                    2 * s,
                                    pal.node_output,
                                );
                            } else if entry.in_memory && mode == "disk" {
                                // Subtle RAM overlay indicator dot on disk-backed projects.
                                hud::fill_rect_argb(
                                    panel,
                                    icon_x + 6 * s,
                                    icon_y,
                                    2 * s,
                                    2 * s,
                                    pal.accent,
                                );
                            }
                            let hit_badge = if content_hits > 0 {
                                format!("{content_hits}m")
                            } else if has_dirty_draft {
                                format!("~{}", entry.hint)
                            } else {
                                entry.hint.clone()
                            };
                            let hint_w = (hit_badge.len() as u32) * char_w;
                            let hint_x = tree_x + row_w.saturating_sub(hint_w + 4 * s);
                            let name_x = tree_x + 15 * s;
                            let name_cols =
                                (hint_x.saturating_sub(name_x + 3 * s) / char_w).max(4) as usize;
                            let ink = if is_sel {
                                pal.accent
                            } else if hovered {
                                pal.ivory
                            } else {
                                pal.text
                            };
                            hud::draw_text_argb(
                                panel,
                                display,
                                name_x,
                                ry + 3 * s,
                                s,
                                name_cols,
                                ink,
                            );
                            if hint_x > name_x + 12 * s {
                                let h_col = if content_hits > 0 {
                                    pal.accent
                                } else {
                                    pal.muted
                                };
                                hud::draw_text_argb(
                                    panel,
                                    &hit_badge,
                                    hint_x,
                                    ry + 3 * s,
                                    s,
                                    hit_badge.len(),
                                    h_col,
                                );
                            }
                            self.layout
                                .hits
                                .push((rect, HitTarget::SelectCapsuleItem(entry.relative.clone())));
                        }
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
                    self.capsule_ui.tree_scroll,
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
        } else {
            self.layout.capsule_tree_total = 0;
            self.layout.capsule_tree_visible = 0;
        }

        // ---- 2. Right Read-Only X-Ray Viewer OR Live Code Editor (when unfolded) ----
        let Some((view_x, view_y, view_w, view_h)) = view_pane else {
            self.layout.capsule_content_visible = 0;
            self.layout.capsule_content_total = 0;
            return;
        };
        let entry = &entries[sel_idx];
        let code_y = view_y + hdr_h + 4 * s;
        let code_h = view_h.saturating_sub(hdr_h + 4 * s);

        let editing_this = self
            .capsule_ui
            .editor
            .as_ref()
            .is_some_and(|ed| ed.relative == entry.relative);
        if editing_this {
            let query_lower = if self.search.open && !self.search.query.trim().is_empty() {
                self.search.query.trim().to_lowercase()
            } else {
                String::new()
            };
            let (
                dirty,
                changed_n,
                removed_n,
                total_lines,
                visible_rows,
                scroll_y,
                cursor_l,
                cursor_c,
                sel_tag,
                has_err,
                metrics,
                search_total,
                search_cur,
            ) = {
                let ed = self.capsule_ui.editor.as_mut().expect("checked");
                let _ = ed.sync_external(&entry.content, entry.content_hash);
                let (s_total, s_cur) = ed.render(
                    panel,
                    ox,
                    oy,
                    view_x,
                    code_y,
                    view_w,
                    code_h,
                    s,
                    pal,
                    &query_lower,
                    self.search.match_idx,
                    None,
                );
                let (c, r) = ed.diff_counts();
                let vis = ed
                    .view_metrics
                    .map(|m| m.visible_rows)
                    .unwrap_or_else(|| (code_h / (10 * s)).max(1) as usize);
                (
                    ed.is_dirty(),
                    c,
                    r,
                    ed.lines.len(),
                    vis,
                    ed.scroll_y,
                    ed.cursor_line + 1,
                    ed.cursor_col + 1,
                    ed.selection_summary(),
                    ed.error_line.is_some(),
                    ed.view_metrics,
                    s_total,
                    s_cur,
                )
            };
            if !query_lower.is_empty() {
                self.layout.search_total = search_total;
                self.layout.search_current = search_cur;
            }
            self.layout.capsule_content_total = total_lines;
            self.layout.capsule_content_visible = visible_rows;
            if let Some(vm) = metrics {
                if total_lines > visible_rows {
                    self.draw_scrollbar(
                        panel,
                        ox,
                        oy,
                        vm.scrollbar_x,
                        vm.scrollbar_y,
                        vm.scrollbar_h,
                        total_lines,
                        visible_rows,
                        scroll_y,
                        false,
                        ScrollKind::CapsuleContent,
                        s,
                    );
                }
                if has_err && let Some(rrect) = vm.ribbon_rect {
                    self.layout
                        .hits
                        .push((rrect, HitTarget::CapsuleEditorDiagnostic));
                }
            }
            self.layout.hits.push((
                Rect {
                    x: ox + view_x,
                    y: oy + code_y,
                    w: view_w,
                    h: code_h,
                },
                HitTarget::CapsuleEditorArea,
            ));

            // Editor header toolbar: `[apply]` (`Ctrl+S`), `[revert]`, `[close]`.
            let extra_dirty_files = self
                .capsule_ui
                .drafts
                .iter()
                .filter(|(k, d)| *k != &entry.relative && d.is_dirty())
                .count();
            let total_dirty_files = usize::from(dirty) + extra_dirty_files;
            let icon_w = 14 * s;
            let close_x = view_x + view_w.saturating_sub(icon_w);
            self.draw_icon_button(
                panel,
                ox,
                oy,
                close_x,
                view_y,
                icon_w,
                hdr_h,
                StudioIcon::Close,
                s,
                false,
                HitTarget::CapsuleCloseEdit,
            );
            let mut hdr_right = close_x.saturating_sub(3 * s);
            if dirty {
                let rev_x = hdr_right.saturating_sub(icon_w);
                if rev_x > view_x + 48 * s {
                    self.draw_icon_button(
                        panel,
                        ox,
                        oy,
                        rev_x,
                        view_y,
                        icon_w,
                        hdr_h,
                        StudioIcon::Undo,
                        s,
                        false,
                        HitTarget::CapsuleRevertEdit,
                    );
                    hdr_right = rev_x.saturating_sub(3 * s);
                }
            }
            let apply_lbl = if total_dirty_files > 1 {
                format!("apply ({total_dirty_files})")
            } else if total_dirty_files == 1 {
                "apply".to_owned()
            } else {
                "saved".to_owned()
            };
            let apply_w = (apply_lbl.len() as u32 * cell_w + 17) * s;
            let apply_x = hdr_right.saturating_sub(apply_w);
            if apply_x > view_x + 44 * s {
                self.draw_icon_label_button(
                    panel,
                    ox,
                    oy,
                    apply_x,
                    view_y,
                    apply_w,
                    hdr_h,
                    StudioIcon::Bolt,
                    Some(&apply_lbl),
                    s,
                    total_dirty_files > 0,
                    HitTarget::CapsuleApplyEdit,
                );
                hdr_right = apply_x.saturating_sub(4 * s);
            }
            draw_icon(
                panel,
                view_x,
                view_y + hdr_h.saturating_sub(7 * s) / 2,
                s,
                pal.accent,
                StudioIcon::ToolBrush,
            );
            let diff_tag = if dirty {
                if removed_n > 0 {
                    format!(" · ~{changed_n} -{removed_n}")
                } else {
                    format!(" · ~{changed_n}")
                }
            } else {
                String::new()
            };
            let sel_str = sel_tag
                .as_deref()
                .map(|t| format!(" ({t})"))
                .unwrap_or_default();
            let title = format!(
                "edit {} · L{cursor_l}:C{cursor_c}{sel_str}{diff_tag}",
                entry.relative
            );
            let title_x = view_x + 10 * s;
            let title_cols = (hdr_right.saturating_sub(title_x + 2 * s) / char_w).max(6) as usize;
            hud::draw_text_argb(
                panel,
                &title,
                title_x,
                view_y + 3 * s,
                s,
                title_cols,
                if dirty { pal.accent } else { pal.ivory },
            );
            return;
        }

        let stats = render_code_viewport(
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
            self.capsule_ui.view_scroll,
            entry.syntax,
            ScrollKind::CapsuleContent,
            HitTarget::CapsuleContentArea,
            s,
        );
        self.layout.capsule_content_visible = stats.visible;
        self.layout.capsule_content_total = stats.total;
        let max_code_scroll = stats.total.saturating_sub(stats.visible.max(1));
        if self.capsule_ui.view_scroll > max_code_scroll {
            self.capsule_ui.view_scroll = max_code_scroll;
        }

        let icon_w = 14 * s;
        let copy_x = view_x + view_w.saturating_sub(icon_w);
        self.draw_icon_button(
            panel,
            ox,
            oy,
            copy_x,
            view_y,
            icon_w,
            hdr_h,
            StudioIcon::Copy,
            s,
            false,
            HitTarget::CopyCapsuleItem,
        );

        let mut hdr_right = copy_x.saturating_sub(3 * s);
        if stats.foldable_blocks > 0 {
            let fold_x = hdr_right.saturating_sub(icon_w);
            if fold_x > view_x + 48 * s {
                self.draw_icon_button(
                    panel,
                    ox,
                    oy,
                    fold_x,
                    view_y,
                    icon_w,
                    hdr_h,
                    if stats.all_folded {
                        StudioIcon::UnfoldAll
                    } else {
                        StudioIcon::FoldAll
                    },
                    s,
                    stats.all_folded,
                    HitTarget::ToggleCodeFoldAll(entry.content_hash),
                );
                hdr_right = fold_x.saturating_sub(4 * s);
            }
        }
        #[cfg(feature = "documents")]
        let can_edit = entry.editable && session.scene_is_writable();
        #[cfg(not(feature = "documents"))]
        let can_edit = false;
        if can_edit {
            let edit_w = (4 * cell_w + 17) * s;
            let edit_x = hdr_right.saturating_sub(edit_w);
            if edit_x > view_x + 48 * s {
                self.draw_icon_label_button(
                    panel,
                    ox,
                    oy,
                    edit_x,
                    view_y,
                    edit_w,
                    hdr_h,
                    StudioIcon::ToolBrush,
                    Some("edit"),
                    s,
                    false,
                    HitTarget::CapsuleStartEdit,
                );
                hdr_right = edit_x.saturating_sub(4 * s);
            }
        }

        let ram_tag = if entry.in_memory && mode == "disk" {
            " · ram"
        } else {
            ""
        };
        let doc_icon = StudioIcon::for_capsule_path(&entry.relative);
        let doc_icon_ink = match doc_icon {
            StudioIcon::Shield => pal.ok,
            StudioIcon::DocScene => pal.accent,
            StudioIcon::DocKernel => pal.node_normal,
            StudioIcon::DocField => pal.secondary,
            StudioIcon::DocTable => pal.ok,
            StudioIcon::DocReplay => pal.node_output,
            _ => pal.muted,
        };
        draw_icon(
            panel,
            view_x,
            view_y + hdr_h.saturating_sub(7 * s) / 2,
            s,
            doc_icon_ink,
            doc_icon,
        );
        let title = format!("{} · {}{ram_tag}", entry.relative, entry.meta);
        let title_x = view_x + 10 * s;
        let title_cols = (hdr_right.saturating_sub(title_x + 2 * s) / char_w).max(6) as usize;
        hud::draw_text_argb(
            panel,
            &title,
            title_x,
            view_y + 3 * s,
            s,
            title_cols,
            pal.ivory,
        );
    }
}
