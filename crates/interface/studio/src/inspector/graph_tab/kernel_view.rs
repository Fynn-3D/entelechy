//! Kernel source/IR view caching, scene parameter UI metadata extraction, and
//! graph search helpers for the `GRAPH` tab.

use std::sync::Arc;

use entelechy_session::Session;

use crate::graph_canvas::GraphNodeKind;

use super::super::code_view::{contains_ci, fnv_str};
use super::super::{GraphPaneMode, Inspector};
#[derive(Clone, Debug, PartialEq, Eq)]
struct KernelViewKey {
    selected_id: Option<String>,
    runtime_rev: u64,
    history_rev: u64,
    graph_ptr: usize,
    capsule_sig: u64,
    writable: bool,
}

#[derive(Debug)]
pub(in crate::inspector) struct KernelViewCache {
    key: KernelViewKey,
    pub(in crate::inspector) meta_line: String,
    pub(in crate::inspector) source: String,
    pub(in crate::inspector) content_hash: u64,
    pub(in crate::inspector) raw_lines: usize,
    pub(in crate::inspector) owner_item: Option<String>,
    pub(in crate::inspector) kernel_id: Option<String>,
    pub(in crate::inspector) inline_editable: bool,
    pub(in crate::inspector) readonly_tag: Option<&'static str>,
}

/// Returns `true` when `rel` is a UTF-8 text document editable in Studio's shared `CodeEditor`.
pub(in crate::inspector) fn is_editable_text_path(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    lower.ends_with(".ent")
        || lower.ends_with(".esn")
        || lower.ends_with(".replay")
        || lower.ends_with(".csv")
        || lower.ends_with(".json")
        || lower.ends_with(".txt")
}

impl Inspector {
    pub(super) fn ensure_scene_param_ui_meta(
        &mut self,
        session: &Session,
    ) -> Arc<std::collections::HashMap<String, entelechy_session::ParamUiMeta>> {
        let graph_ptr = session
            .graph()
            .map_or(0, |g| std::ptr::from_ref(g) as usize);
        let runtime_rev = session.runtime().revision();
        if let Some((gp, rev, ref cached)) = self.graph_ui.scene_param_ui_cache
            && gp == graph_ptr
            && rev == runtime_rev
        {
            return Arc::clone(cached);
        }
        let mut map = std::collections::HashMap::new();
        if let Some(graph) = session.graph() {
            let mut kernel_cache: std::collections::HashMap<
                &entelechy_kernel::KernelId,
                entelechy_session::KernelUiMeta,
            > = std::collections::HashMap::new();
            for node in &graph.nodes {
                let has_graph_param = node
                    .params
                    .values()
                    .any(|v| matches!(v, entelechy_graph::ParamValue::Graph(_)));
                if !has_graph_param {
                    continue;
                }
                let kui = kernel_cache
                    .entry(&node.kernel)
                    .or_insert_with(|| session.kernel_ui_meta(&node.kernel));
                if kui.params.is_empty() {
                    continue;
                }
                for (kname, pval) in &node.params {
                    if let entelechy_graph::ParamValue::Graph(gname) = pval
                        && let Some(pmeta) = kui.params.get(kname)
                    {
                        map.entry(gname.clone())
                            .and_modify(|existing: &mut entelechy_session::ParamUiMeta| {
                                if existing.widget.is_none() {
                                    existing.widget = pmeta.widget.clone();
                                }
                                if existing.icon.is_none() {
                                    existing.icon = pmeta.icon.clone();
                                }
                                if existing.group.is_none() {
                                    existing.group = pmeta.group.clone();
                                }
                                if existing.min.is_none() {
                                    existing.min = pmeta.min;
                                }
                                if existing.max.is_none() {
                                    existing.max = pmeta.max;
                                }
                                if existing.step.is_none() {
                                    existing.step = pmeta.step;
                                }
                                if existing.enum_variants.is_empty() {
                                    existing.enum_variants = pmeta.enum_variants.clone();
                                }
                                if existing.struct_name.is_none() {
                                    existing.struct_name = pmeta.struct_name.clone();
                                }
                                if existing.struct_fields.is_empty() {
                                    existing.struct_fields = pmeta.struct_fields.clone();
                                }
                            })
                            .or_insert_with(|| pmeta.clone());
                    }
                }
            }
        }
        let arc = Arc::new(map);
        self.graph_ui.scene_param_ui_cache = Some((graph_ptr, runtime_rev, Arc::clone(&arc)));
        arc
    }

    /// Resolves cached declarative [`entelechy_session::ParamUiMeta`] for either
    /// a scene parameter (`node == None`) or a node-local parameter (`Some(nid)`).
    pub(in crate::inspector) fn lookup_param_ui_meta(
        &mut self,
        session: &Session,
        node: Option<&str>,
        name: &str,
    ) -> Option<entelechy_session::ParamUiMeta> {
        if let Some(nid) = node {
            let graph = session.graph()?;
            let gnode = graph.nodes.iter().find(|n| &*n.id.0 == nid)?;
            return session
                .kernel_ui_meta(&gnode.kernel)
                .params
                .get(name)
                .cloned();
        }
        self.ensure_scene_param_ui_meta(session).get(name).cloned()
    }

    pub(in crate::inspector) fn ensure_kernel_view(
        &mut self,
        session: &Session,
        detail: Option<&crate::graph_canvas::GraphNodeDetail>,
    ) -> Arc<KernelViewCache> {
        #[cfg(feature = "documents")]
        let history_rev = session.position().0;
        #[cfg(not(feature = "documents"))]
        let history_rev = 0;

        let capsule_sig = session
            .capsule_trust()
            .map(|t| u64::from_le_bytes(t.world_hash[..8].try_into().unwrap_or([0; 8])))
            .unwrap_or(0)
            ^ ((session.capsule_sources().len() as u64) << 32);

        #[cfg(feature = "documents")]
        let writable = session.scene_is_writable();
        #[cfg(not(feature = "documents"))]
        let writable = false;

        let key = KernelViewKey {
            selected_id: detail.map(|d| d.id.clone()),
            runtime_rev: session.runtime().revision(),
            history_rev,
            graph_ptr: session
                .graph()
                .map_or(0, |g| std::ptr::from_ref(g) as usize),
            capsule_sig,
            writable,
        };
        if let Some(cached) = &self.graph_ui.kernel_view_cache
            && cached.key == key
        {
            return Arc::clone(cached);
        }
        let resolved = resolve_selected_kernel(session, detail, writable);
        let content_hash = fnv_str(&resolved.source);
        let raw_lines = resolved.source.lines().count().max(1);
        let built = Arc::new(KernelViewCache {
            key,
            meta_line: resolved.meta_line,
            source: resolved.source,
            content_hash,
            raw_lines,
            owner_item: resolved.owner_item,
            kernel_id: resolved.kernel_id,
            inline_editable: resolved.inline_editable,
            readonly_tag: resolved.readonly_tag,
        });
        self.graph_ui.kernel_view_cache = Some(Arc::clone(&built));
        built
    }

    /// Steps to the next/previous match in `GRAPH`: either focusing & centering
    /// matching nodes on the canvas (`Params` mode) or jumping & auto-unfolding
    /// inside the active Kernel source (`Kernel` mode).
    pub(in crate::inspector) fn step_graph_search(
        &mut self,
        session: &Session,
        forward: bool,
        advance: bool,
    ) {
        let query = self.search.query.trim().to_owned();
        if query.is_empty() {
            return;
        }
        if self.graph_ui.pane_mode == GraphPaneMode::Kernel && !self.graph_ui.params_collapsed {
            let query_lower = query.to_lowercase();
            if self.is_code_editor_active()
                && self.step_active_editor_search(&query_lower, forward, advance)
            {
                return;
            }
            let detail = self
                .graph
                .selected()
                .and_then(|id| self.graph.inspect_node(session, id, &[]));
            let kview = self.ensure_kernel_view(session, detail.as_ref());
            let sc = self.ensure_code_matches(&kview.source, kview.content_hash, &query_lower);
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
            self.reveal_code_line(kview.content_hash, &kview.source, true, target_line, false);
            return;
        }

        if self.graph_ui.canvas_collapsed {
            self.graph_ui.param_scroll = 0;
            return;
        }

        self.graph.set_search_query(&query);
        let matches = self.graph.search_matches(session, &query);
        if matches.is_empty() {
            let q_lower = query.to_lowercase();
            let hits_scene_param = session.graph().is_some_and(|g| {
                g.params.iter().any(|p| {
                    contains_ci(&p.name, &q_lower) || contains_ci(&p.ty.to_string(), &q_lower)
                })
            });
            if hits_scene_param && self.graph.selected().is_some() {
                self.graph.select(None);
                self.graph_ui.param_scroll = 0;
            }
            return;
        }
        let len = matches.len();
        if advance {
            self.search.match_idx = if forward {
                (self.search.match_idx + 1) % len
            } else {
                (self.search.match_idx + len - 1) % len
            };
        } else {
            self.search.match_idx %= len;
        }
        let target = &matches[self.search.match_idx];
        if self.graph.focus_node(session, target) {
            self.graph_ui.param_scroll = 0;
            self.graph_ui.kernel_scroll = 0;
        }
    }

    /// Returns the currently displayed `GRAPH [kernel]` source directly from
    /// the live inline editor or cache for clipboard copy without per-frame cloning.
    pub(in crate::inspector) fn selected_kernel_text(&self) -> Option<String> {
        if self.is_graph_kernel_editing()
            && let Some(ed) = &self.capsule_ui.editor
        {
            return Some(ed.text());
        }
        self.graph_ui
            .kernel_view_cache
            .as_ref()
            .map(|v| v.source.clone())
    }
}

struct ResolvedKernelView {
    meta_line: String,
    source: String,
    owner_item: Option<String>,
    kernel_id: Option<String>,
    inline_editable: bool,
    readonly_tag: Option<&'static str>,
}

fn resolve_selected_kernel(
    session: &Session,
    detail: Option<&crate::graph_canvas::GraphNodeDetail>,
    writable: bool,
) -> ResolvedKernelView {
    let sealed_tag = if session.capsule_trust().is_some() {
        "sealed"
    } else {
        "read-only"
    };
    let scene_owner = || -> Option<String> {
        #[cfg(feature = "documents")]
        if let Ok(snap) = session.project_documents(false) {
            return Some(snap.root_relative);
        }
        find_capsule_scene_source(session.capsule_sources()).map(|(rel, _)| rel)
    };

    if let Some(detail) = detail {
        match detail.kind {
            GraphNodeKind::Node => {
                if let Some(graph) = session.graph()
                    && let Some(node) = graph.nodes.iter().find(|n| &*n.id.0 == detail.id.as_str())
                    && let Some(version) = session.runtime().kernel(&node.kernel)
                {
                    if let Some(native) = version.native() {
                        let ins = if detail.inputs.is_empty() {
                            "(none)".to_owned()
                        } else {
                            detail
                                .inputs
                                .iter()
                                .map(|(p, s, st)| {
                                    format!("{p} {} {s}", if *st { "<~" } else { "<-" })
                                })
                                .collect::<Vec<_>>()
                                .join("\n  ")
                        };
                        let outs = if detail.outputs.is_empty() {
                            "(none)".to_owned()
                        } else {
                            detail.outputs.join(", ")
                        };
                        let body = format!(
                            "// Built-in Host Native Operation\n\
                             node {}: {} {{\n\
                               {}\n\
                             }}\n\
                             // outputs: {outs}\n",
                            detail.id, node.kernel, ins
                        );
                        return ResolvedKernelView {
                            meta_line: format!("native host op · {native:?} · read-only"),
                            source: body,
                            owner_item: scene_owner(),
                            kernel_id: None,
                            inline_editable: false,
                            readonly_tag: Some("native"),
                        };
                    }

                    let generation = version.generation().0;
                    let hash = version
                        .semantic_hash()
                        .map(|h| format!(" · #{}", h.short()))
                        .unwrap_or_default();
                    let caps = version
                        .module()
                        .map(|m| m.manifest.requires.to_string())
                        .filter(|s| !s.is_empty())
                        .map(|s| format!(" · {s}"))
                        .unwrap_or_default();
                    #[cfg(feature = "documents")]
                    let local_owner = session.kernel_owner_relative(version.id());
                    #[cfg(not(feature = "documents"))]
                    let local_owner: Option<String> = None;

                    let mut owner = local_owner.clone();
                    let kid_str = version.id().to_string();
                    let src = if !version.source().trim().is_empty() {
                        version.source().to_owned()
                    } else if let Some((found_rel, found_src)) =
                        find_kernel_in_capsule_sources(session.capsule_sources(), &kid_str)
                    {
                        if owner.is_none() {
                            owner = Some(found_rel);
                        }
                        found_src
                    } else {
                        format_compiled_ir_law(session, &version)
                    };

                    // Inline edit is strictly enabled only for writable local project owners
                    // (never for external `.entpkg` packages or sealed `.entc` capsules).
                    let inline_editable =
                        writable && local_owner.as_deref().is_some_and(is_editable_text_path);
                    let readonly_tag = if inline_editable {
                        None
                    } else if !writable {
                        Some(sealed_tag)
                    } else if local_owner.is_none() {
                        Some("pkg")
                    } else {
                        Some("read-only")
                    };

                    let owner_tag = owner
                        .as_deref()
                        .map(|o| format!(" · {o}"))
                        .unwrap_or_default();
                    let ro_suffix = readonly_tag.map(|t| format!(" · {t}")).unwrap_or_default();
                    let meta = format!("g{generation}{hash}{caps}{owner_tag}{ro_suffix}");
                    return ResolvedKernelView {
                        meta_line: meta,
                        source: src,
                        owner_item: owner,
                        kernel_id: Some(kid_str),
                        inline_editable,
                        readonly_tag,
                    };
                }
            }
            GraphNodeKind::Subgraph => {
                let mut lines = vec![format!(
                    "// Subgraph `{}` ({} nodes)",
                    detail.id.trim_start_matches("grp:"),
                    detail.child_nodes.len()
                )];
                for child in &detail.child_nodes {
                    let k = session
                        .graph()
                        .and_then(|g| g.nodes.iter().find(|n| &*n.id.0 == child.as_str()))
                        .map(|n| format!(" : {}", n.kernel))
                        .unwrap_or_default();
                    lines.push(format!("node {child}{k}"));
                }
                let owner = scene_owner();
                let inline_editable =
                    writable && owner.as_deref().is_some_and(is_editable_text_path);
                return ResolvedKernelView {
                    meta_line: format!("subgraph · {} nodes", detail.child_nodes.len()),
                    source: lines.join("\n"),
                    owner_item: owner,
                    kernel_id: None,
                    inline_editable,
                    readonly_tag: (!inline_editable).then_some(sealed_tag),
                };
            }
            GraphNodeKind::Input => {
                let name = detail.id.trim_start_matches("in:");
                #[cfg(feature = "documents")]
                let (owner, is_binary_field) = session
                    .project_documents(false)
                    .ok()
                    .map(|snap| {
                        if let Some(f) = snap.field_inputs.iter().find(|f| f.name == name) {
                            (Some(f.relative.clone()), true)
                        } else if let Some(ed_inp) = snap.editable_inputs.iter().find(|d| {
                            std::path::Path::new(&d.relative)
                                .file_stem()
                                .and_then(|s| s.to_str())
                                == Some(name)
                        }) {
                            (Some(ed_inp.relative.clone()), false)
                        } else {
                            (Some(snap.root_relative), false)
                        }
                    })
                    .unwrap_or_else(|| (scene_owner(), false));
                #[cfg(not(feature = "documents"))]
                let (owner, is_binary_field) = (scene_owner(), false);
                let inline_editable = !is_binary_field
                    && writable
                    && owner.as_deref().is_some_and(is_editable_text_path);
                let readonly_tag = if inline_editable {
                    None
                } else if is_binary_field {
                    Some("field")
                } else {
                    Some(sealed_tag)
                };
                let body = format!("// Scene External Input\ninput {name};\n");
                return ResolvedKernelView {
                    meta_line: format!("scene input · {name}"),
                    source: body,
                    owner_item: owner,
                    kernel_id: None,
                    inline_editable,
                    readonly_tag,
                };
            }
            GraphNodeKind::Draft => {
                let target = detail.kernel.as_deref().unwrap_or("?");
                let ins: Vec<String> = detail
                    .inputs
                    .iter()
                    .map(|(p, src, _)| format!("    {p} <- {src};"))
                    .collect();
                let body = format!(
                    "// Uncommitted Canvas Draft Node\n\
                     // Connect all required input sockets on the graph canvas to commit.\n\
                     node {}: {target} {{\n{}\n}}\n",
                    detail.id,
                    ins.join("\n")
                );
                return ResolvedKernelView {
                    meta_line: format!("draft · {target} · uncommitted"),
                    source: body,
                    owner_item: scene_owner(),
                    kernel_id: None,
                    inline_editable: false,
                    readonly_tag: Some("draft"),
                };
            }
            GraphNodeKind::Output => {
                let name = detail.id.trim_start_matches("out:");
                let src = detail
                    .inputs
                    .first()
                    .map(|(_, s, _)| s.as_str())
                    .unwrap_or("?");
                let owner = scene_owner();
                let inline_editable =
                    writable && owner.as_deref().is_some_and(is_editable_text_path);
                let body = format!("// Scene Output\noutput {name} <- {src};\n");
                return ResolvedKernelView {
                    meta_line: format!("scene output · {name}"),
                    source: body,
                    owner_item: owner,
                    kernel_id: None,
                    inline_editable,
                    readonly_tag: (!inline_editable).then_some(sealed_tag),
                };
            }
        }
    }

    #[cfg(feature = "documents")]
    if let Ok(text) = session.scene_text() {
        let root_rel = session
            .root()
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "scene.esn".to_owned());
        let lines = text.lines().count();
        let inline_editable = writable && is_editable_text_path(&root_rel);
        return ResolvedKernelView {
            meta_line: format!("{root_rel} · {lines} lines · select a node for its kernel"),
            source: text,
            owner_item: Some(root_rel),
            kernel_id: None,
            inline_editable,
            readonly_tag: (!inline_editable).then_some(sealed_tag),
        };
    }

    if let Some((rel, text)) = find_capsule_scene_source(session.capsule_sources()) {
        let lines = text.lines().count();
        return ResolvedKernelView {
            meta_line: format!("{rel} · {lines} lines · select a node for its kernel"),
            source: text,
            owner_item: Some(rel),
            kernel_id: None,
            inline_editable: false,
            readonly_tag: Some(sealed_tag),
        };
    }

    ResolvedKernelView {
        meta_line: "select a graph node to inspect its Kernel law".to_owned(),
        source:
            "// Select any compute node on the graph canvas to inspect its `.ent` Kernel source.\n"
                .to_owned(),
        owner_item: None,
        kernel_id: None,
        inline_editable: false,
        readonly_tag: Some("read-only"),
    }
}

/// Locates the 0-based inclusive `(start_line, end_line)` range of a top-level
/// `kernel <kernel_id> { ... }` declaration inside `lines`, skipping strings
/// and `//` / `/* */` comments. Tolerates an unclosed brace while typing.
pub(in crate::inspector) fn find_kernel_line_range(
    lines: &[String],
    kernel_id: &str,
) -> Option<(usize, usize)> {
    if kernel_id.is_empty() || lines.is_empty() {
        return None;
    }
    let unversioned = kernel_id.strip_suffix("@1");
    let mut depth: i32 = 0;
    let mut in_block_comment = false;
    let mut found_start: Option<usize> = None;
    let mut entered_body = false;

    for (line_idx, line) in lines.iter().enumerate() {
        let bytes = line.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        while i < len {
            if in_block_comment {
                if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            }
            if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                in_block_comment = true;
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' && i + 1 < len {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }

            if found_start.is_none() && depth == 0 && bytes[i] == b'k' {
                let at_word_start = i == 0 || !is_ident_char(bytes[i - 1]);
                if at_word_start
                    && i + 6 < len
                    && &bytes[i..i + 6] == b"kernel"
                    && bytes[i + 6].is_ascii_whitespace()
                {
                    let mut j = i + 6;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    let id_start = j;
                    while j < len && is_ident_char(bytes[j]) {
                        j += 1;
                    }
                    let ident = &line[id_start..j];
                    let matched =
                        ident == kernel_id || unversioned.is_some_and(|base| ident == base);
                    if matched {
                        found_start = Some(line_idx);
                        entered_body = false;
                        i = j;
                        continue;
                    }
                }
            }

            match bytes[i] {
                b'{' => {
                    depth += 1;
                    if found_start.is_some() && !entered_body && depth == 1 {
                        entered_body = true;
                    }
                }
                b'}' if depth > 0 => {
                    depth -= 1;
                    if let Some(start) = found_start
                        && entered_body
                        && depth == 0
                    {
                        return Some((start, line_idx));
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    found_start.map(|s| (s, lines.len().saturating_sub(1)))
}

/// Locates the 0-based inclusive line span of a `node`, `input`, or `output`
/// declaration inside a `.esn` scene file for Option C focus highlighting.
pub(in crate::inspector) fn find_scene_decl_line_range(
    lines: &[String],
    kind: GraphNodeKind,
    id: &str,
) -> Option<(usize, usize)> {
    let (keyword, target_name) = match kind {
        GraphNodeKind::Input => ("input", id.strip_prefix("in:").unwrap_or(id)),
        GraphNodeKind::Output => ("output", id.strip_prefix("out:").unwrap_or(id)),
        GraphNodeKind::Subgraph => ("node", id.strip_prefix("grp:").unwrap_or(id)),
        GraphNodeKind::Node | GraphNodeKind::Draft => ("node", id),
    };
    if target_name.is_empty() {
        return None;
    }
    let start = lines.iter().position(|line| {
        let Some(rest) = line.trim_start().strip_prefix(keyword) else {
            return false;
        };
        if !rest.starts_with(char::is_whitespace) {
            return false;
        }
        let after_ws = rest.trim_start();
        let Some(after_id) = after_ws.strip_prefix(target_name) else {
            return false;
        };
        after_id.is_empty()
            || after_id.starts_with(':')
            || after_id.starts_with('{')
            || after_id.starts_with('<')
            || after_id.starts_with('=')
            || after_id.starts_with(';')
            || after_id.starts_with(char::is_whitespace)
    })?;

    // Track single-line statement (`;`) or brace-delimited block (`{ ... }`),
    // skipping `//` comments, `/* */` block comments, and `"..."` strings.
    let mut depth = 0i32;
    let mut saw_brace = false;
    let mut in_block_comment = false;
    for (idx, line) in lines.iter().enumerate().skip(start) {
        let bytes = line.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        while i < len {
            if in_block_comment {
                if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            }
            if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                in_block_comment = true;
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' && i + 1 < len {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            match bytes[i] {
                b'{' => {
                    depth += 1;
                    saw_brace = true;
                }
                b'}' if depth > 0 => {
                    depth -= 1;
                    if saw_brace && depth == 0 {
                        return Some((start, idx));
                    }
                }
                b';' if !saw_brace && depth == 0 => {
                    return Some((start, idx));
                }
                _ => {}
            }
            i += 1;
        }
    }
    Some((start, start))
}

fn find_capsule_scene_source(sources: &[(String, String)]) -> Option<(String, String)> {
    sources
        .iter()
        .find(|(rel, _)| rel.to_ascii_lowercase().ends_with(".esn"))
        .map(|(rel, text)| (rel.clone(), text.clone()))
}

/// Locates a `kernel <id> { ... }` declaration inside a sealed capsule's signed
/// `.ent` / `.esn` sources, returning `(owner_relative, source_block)` including
/// immediately preceding doc-comment lines.
fn find_kernel_in_capsule_sources(
    sources: &[(String, String)],
    kernel_id: &str,
) -> Option<(String, String)> {
    if sources.is_empty() || kernel_id.is_empty() {
        return None;
    }
    let unversioned = kernel_id.strip_suffix("@1");
    // Search `.ent` kernel modules first, then `.esn` scene files (inline kernels).
    for prefer_ent in [true, false] {
        for (rel, text) in sources {
            let is_ent = rel.to_ascii_lowercase().ends_with(".ent");
            let is_esn = rel.to_ascii_lowercase().ends_with(".esn");
            if prefer_ent && !is_ent {
                continue;
            }
            if !prefer_ent && !is_esn {
                continue;
            }
            if let Some(block) = extract_kernel_block(text, kernel_id, unversioned) {
                return Some((rel.clone(), block));
            }
        }
    }
    None
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'@')
}

fn extract_kernel_block(text: &str, kernel_id: &str, unversioned: Option<&str>) -> Option<String> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut depth: i32 = 0;

    while i < len {
        // Skip line comments
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Skip block comments
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        // Skip string literals
        if bytes[i] == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }

        if depth == 0 && bytes[i] == b'k' {
            let at_word_start = i == 0 || !is_ident_char(bytes[i - 1]);
            if at_word_start
                && i + 6 < len
                && &bytes[i..i + 6] == b"kernel"
                && bytes[i + 6].is_ascii_whitespace()
            {
                let kw_start = i;
                let mut j = i + 6;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let id_start = j;
                while j < len && is_ident_char(bytes[j]) {
                    j += 1;
                }
                let ident = &text[id_start..j];
                let matched = ident == kernel_id || unversioned.is_some_and(|base| ident == base);
                if matched {
                    // Advance past optional whitespace/comments to opening `{`.
                    while j < len {
                        if bytes[j].is_ascii_whitespace() {
                            j += 1;
                        } else if j + 1 < len && bytes[j] == b'/' && bytes[j + 1] == b'/' {
                            j += 2;
                            while j < len && bytes[j] != b'\n' {
                                j += 1;
                            }
                        } else {
                            break;
                        }
                    }
                    if j < len && bytes[j] == b'{' {
                        let block_start = include_preceding_doc_comments(text, kw_start);
                        let mut k = j + 1;
                        let mut kdepth: i32 = 1;
                        while k < len && kdepth > 0 {
                            if k + 1 < len && bytes[k] == b'/' && bytes[k + 1] == b'/' {
                                k += 2;
                                while k < len && bytes[k] != b'\n' {
                                    k += 1;
                                }
                                continue;
                            }
                            if k + 1 < len && bytes[k] == b'/' && bytes[k + 1] == b'*' {
                                k += 2;
                                while k + 1 < len && !(bytes[k] == b'*' && bytes[k + 1] == b'/') {
                                    k += 1;
                                }
                                k = (k + 2).min(len);
                                continue;
                            }
                            if bytes[k] == b'"' {
                                k += 1;
                                while k < len {
                                    if bytes[k] == b'\\' && k + 1 < len {
                                        k += 2;
                                        continue;
                                    }
                                    if bytes[k] == b'"' {
                                        k += 1;
                                        break;
                                    }
                                    k += 1;
                                }
                                continue;
                            }
                            match bytes[k] {
                                b'{' => kdepth += 1,
                                b'}' => kdepth -= 1,
                                _ => {}
                            }
                            k += 1;
                        }
                        if kdepth == 0 {
                            if k < len && bytes[k] == b'\r' {
                                k += 1;
                            }
                            if k < len && bytes[k] == b'\n' {
                                k += 1;
                            }
                            return Some(text[block_start..k].to_owned());
                        }
                    }
                }
            }
        }

        match bytes[i] {
            b'{' => depth += 1,
            b'}' if depth > 0 => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    None
}

fn include_preceding_doc_comments(text: &str, kw_start: usize) -> usize {
    let bytes = text.as_bytes();
    // Snap to start of the `kernel` keyword's own line.
    let mut line_start = kw_start;
    while line_start > 0 && bytes[line_start - 1] != b'\n' {
        line_start -= 1;
    }
    let mut start = line_start;
    while start > 0 {
        // Walk back over the previous line's newline (`\n` or `\r\n`).
        let mut prev_end = start - 1;
        if prev_end > 0 && bytes[prev_end - 1] == b'\r' {
            prev_end -= 1;
        }
        let mut prev_start = prev_end;
        while prev_start > 0 && bytes[prev_start - 1] != b'\n' {
            prev_start -= 1;
        }
        let trimmed = text[prev_start..prev_end].trim();
        if trimmed.starts_with("//") {
            start = prev_start;
        } else {
            break;
        }
    }
    start
}

fn resolve_struct_type_names(raw: &str, struct_names: &[&str]) -> String {
    if struct_names.is_empty() || !raw.contains('S') {
        return raw.to_owned();
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_';
        if prev_ok && bytes[i] == b'S' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            let next_ok =
                j == bytes.len() || (!bytes[j].is_ascii_alphanumeric() && bytes[j] != b'_');
            if next_ok
                && let Ok(idx) = raw[i + 1..j].parse::<usize>()
                && let Some(name) = struct_names.get(idx)
            {
                out.push_str(name);
                i = j;
                continue;
            }
        }
        let ch = raw[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Synthesizes a readable, syntax-highlighted Compiled IR Kernel Law summary
/// from the validated IR [`entelechy_kernel::Manifest`] / `Module` and capsule
/// proofs whenever original `.ent` source text is not bundled (package Kernels,
/// `--no-source` capsules, or `--strip-symbols` builds).
fn format_compiled_ir_law(session: &Session, version: &entelechy_kernel::KernelVersion) -> String {
    let id_str = version.id().to_string();
    let Some(module) = version.module() else {
        return format!("// Compiled Kernel `{id_str}` (no IR or source attached)\n");
    };
    let manifest = &module.manifest;
    let struct_names: Vec<&str> = module.structs.iter().map(|s| s.name.as_str()).collect();
    let fmt_ty = |s: String| resolve_struct_type_names(&s, &struct_names);

    let mut out = String::new();
    let has_sources = !session.capsule_sources().is_empty();
    let note = if has_sources {
        "compiled package/external IR — source outside capsule"
    } else {
        "sealed binary IR — source omitted (--no-source)"
    };
    out.push_str(&format!("// Compiled IR Kernel Law ({note})\n"));
    out.push_str(&format!(
        "// mode: {} · budget: {} · worst_work: {} · entry: {} ops",
        manifest.mode,
        manifest.budget,
        module.worst_work(),
        module.entry.body.len(),
    ));
    if !module.functions.is_empty() {
        out.push_str(&format!(" · helpers: {}", module.functions.len()));
    }
    if !module.structs.is_empty() {
        out.push_str(&format!(" · structs: {}", module.structs.len()));
    }
    out.push('\n');

    if let Some(trust) = session.capsule_trust() {
        for proof in trust.proofs.iter().filter(|p| p.kernel_id == id_str) {
            out.push_str(&format!("// proof [{}]: {}\n", proof.kind, proof.summary));
        }
    }

    out.push_str(&format!("\nkernel {id_str} {{\n"));
    let req = manifest.requires.to_string();
    if !req.is_empty() {
        let joined = req
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| format!("{t};"))
            .collect::<Vec<_>>()
            .join(" ");
        out.push_str(&format!("    requires {{ {joined} }}\n"));
    }
    for port in &manifest.inputs {
        let ty = fmt_ty(port.ty.to_string());
        out.push_str(&format!("    input {}: {ty};\n", port.name));
    }
    for param in &manifest.params {
        let ty = fmt_ty(param.ty.to_string());
        out.push_str(&format!(
            "    param {}: {ty} = {};\n",
            param.name, param.default
        ));
    }
    for port in &manifest.outputs {
        let ty = fmt_ty(port.ty.to_string());
        out.push_str(&format!("    output {}: {ty};\n", port.name));
    }
    if !manifest.memories.is_empty() {
        out.push_str(&format!(
            "    // memories: {}\n",
            manifest.memories.join(", ")
        ));
    }
    if !module.structs.is_empty() {
        out.push_str("\n    // Struct layouts:\n");
        for st in module.structs.iter().take(8) {
            let fields = st
                .fields
                .iter()
                .map(|f| format!("{}: {}", f.name, fmt_ty(f.ty.to_string())))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!("    //   struct {} {{ {fields} }}\n", st.name));
        }
        if module.structs.len() > 8 {
            out.push_str(&format!(
                "    //   ... +{} more structs\n",
                module.structs.len() - 8
            ));
        }
    }
    if !module.functions.is_empty() {
        out.push_str("\n    // Compiled helpers:\n");
        for f in module.functions.iter().take(12) {
            let args = f
                .args
                .iter()
                .map(|a| fmt_ty(a.to_string()))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!(
                "    //   fn {}({args})  [{} ops]\n",
                f.name,
                f.body.len()
            ));
        }
        if module.functions.len() > 12 {
            out.push_str(&format!(
                "    //   ... +{} more helpers\n",
                module.functions.len() - 12
            ));
        }
    }
    out.push_str(&format!(
        "\n    // Validated IR body ({} mode, {} top-level ops",
        manifest.mode,
        module.entry.body.len()
    ));
    if module.merge.is_some() {
        out.push_str(", +merge");
    }
    if module.init.is_some() {
        out.push_str(", +init");
    }
    out.push_str(")\n}\n");
    out
}
