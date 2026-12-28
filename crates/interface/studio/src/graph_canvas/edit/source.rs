//! Pure .esn source inspection, port type compatibility, schema formatting,
//! identifier allocation, and lex-safe declaration parsing for [GraphCanvas].

use super::*;

/// Normalizes a declared Field type string for compatibility checks
/// (`Image` matches `Grid<Vec4>` transparently, whitespace and case ignored).
pub fn normalize_field_type(ty: &str) -> String {
    let compact: String = ty
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    if compact == "image" {
        "grid<vec4>".to_owned()
    } else if compact.is_empty() || compact == "field" || compact == "*" {
        "*".to_owned()
    } else {
        compact
    }
}

/// Canonical structural layout key for a compiled Field `(Shape, Schema)`.
/// Structurally identical structs across different `.ent` files or `.entpkg`
/// packages produce the exact same key, matching Entelechy IR semantics.
pub(in crate::graph_canvas) fn structural_schema_key(
    shape: entelechy_kernel::Shape,
    schema: &entelechy_kernel::Schema,
) -> String {
    let shape_s = match shape {
        entelechy_kernel::Shape::Grid => "grid",
        entelechy_kernel::Shape::Rows => "rows",
        entelechy_kernel::Shape::Volume => "volume",
    };
    let scalars: Vec<&'static str> = schema
        .scalars()
        .iter()
        .map(|s| match s {
            entelechy_kernel::Scalar::Float => "float",
            entelechy_kernel::Scalar::Int => "int",
            entelechy_kernel::Scalar::Bool => "bool",
            entelechy_kernel::Scalar::Double => "double",
            entelechy_kernel::Scalar::Long => "long",
        })
        .collect();
    let elem = match scalars.as_slice() {
        ["float"] => "float".to_owned(),
        ["float", "float"] => "vec2".to_owned(),
        ["float", "float", "float"] => "vec3".to_owned(),
        ["float", "float", "float", "float"] => "vec4".to_owned(),
        ["int"] => "int".to_owned(),
        ["int", "int"] => "ivec2".to_owned(),
        ["int", "int", "int"] => "ivec3".to_owned(),
        ["bool"] => "bool".to_owned(),
        ["double", "double"] => "double".to_owned(),
        ["long", "long"] => "long".to_owned(),
        _ => scalars.join(","),
    };
    if schema.is_wide() {
        format!("{shape_s}<{elem}>")
    } else if let Some(enc) = schema.uniform_encoding() {
        format!("{shape_s}<{elem}as{enc}>")
    } else {
        let encs: Vec<String> = schema.encodings().iter().map(|e| e.to_string()).collect();
        format!("{shape_s}<{elem}as{}>", encs.join(","))
    }
}

/// Canonical structural layout key for a Host-resident `(Domain, Schema)`.
pub(in crate::graph_canvas) fn structural_domain_schema_key(
    dom: entelechy_kernel::Domain,
    schema: &entelechy_kernel::Schema,
) -> String {
    let shape = match dom {
        entelechy_kernel::Domain::Grid(_, _) => entelechy_kernel::Shape::Grid,
        entelechy_kernel::Domain::Rows(_) => entelechy_kernel::Shape::Rows,
        entelechy_kernel::Domain::Volume(_, _, _) => entelechy_kernel::Shape::Volume,
    };
    structural_schema_key(shape, schema)
}

/// Formats a live [`entelechy_kernel::KernelVersion`] port into
/// `(human_display_type, structural_norm_key)`, resolving `Type::Struct(idx)`
/// to the real declared struct name instead of internal `S0`.
pub(in crate::graph_canvas) fn format_manifest_port_type(
    kv: &entelechy_kernel::KernelVersion,
    is_input: bool,
    idx: usize,
) -> (String, String) {
    let port = if is_input {
        &kv.manifest().inputs[idx]
    } else {
        &kv.manifest().outputs[idx]
    };
    let norm = structural_schema_key(port.ty.shape, &port.ty.schema);
    if port.ty.is_image() {
        return ("Image".to_owned(), norm);
    }
    let elem_raw = port.ty.element.to_string();
    let elem_name = elem_raw
        .strip_prefix('S')
        .and_then(|s| s.parse::<usize>().ok())
        .and_then(|si| kv.module().and_then(|m| m.structs.get(si)))
        .map(|sd| sd.name.as_str())
        .unwrap_or(elem_raw.as_str());
    let display = if port.ty.schema.is_wide() {
        format!("{}<{elem_name}>", port.ty.shape)
    } else if let Some(enc) = port.ty.schema.uniform_encoding() {
        format!("{}<{elem_name} as {enc}>", port.ty.shape)
    } else {
        format!("{}<{elem_name} as {}>", port.ty.shape, port.ty.schema)
    };
    (display, norm)
}

/// Returns `true` when two Field port types can be wired together.
pub fn field_types_compatible(a: &str, b: &str) -> bool {
    let na = normalize_field_type(a);
    let nb = normalize_field_type(b);
    na == "*" || nb == "*" || na == nb
}

/// Resolves a semantic ARGB socket accent color for a normalized Field type.
pub(crate) fn port_type_color(norm_ty: &str, pal: &ThemePalette) -> u32 {
    if norm_ty == "grid<vec4>" {
        pal.ok
    } else if norm_ty.starts_with("grid<") {
        pal.node_input
    } else if norm_ty.starts_with("rows<") {
        pal.node_output
    } else if norm_ty.starts_with("volume<") {
        pal.accent
    } else {
        pal.node_normal
    }
}

/// Formats the `.esn` source expression produced by visible node `src_node` and
/// output port `src_port`.
#[cfg(feature = "documents")]
pub fn format_source_expr(src_node: &str, src_port: &str) -> String {
    if let Some(ext) = src_node.strip_prefix("in:") {
        ext.to_owned()
    } else if let Some(pfx) = src_node.strip_prefix("grp:") {
        format!("{pfx}.{src_port}")
    } else {
        format!("{src_node}.{src_port}")
    }
}

/// Short display subtitle for a Kernel id or preset graph path.
pub(crate) fn spawn_subtitle(spec: &NodeSpawnSpec) -> String {
    if spec.is_graph {
        let stem = spec
            .id
            .rsplit('/')
            .next()
            .unwrap_or(&spec.id)
            .strip_suffix(".esn")
            .unwrap_or(&spec.id);
        format!("graph:{stem}")
    } else {
        let no_ver = spec.id.split('@').next().unwrap_or(&spec.id);
        no_ver.rsplit('.').next().unwrap_or(no_ver).to_owned()
    }
}

/// Derives a valid `.esn` identifier base name from a Kernel id or preset graph path.
#[cfg(feature = "documents")]
pub(super) fn base_node_ident(spec: &NodeSpawnSpec) -> String {
    let raw = if spec.is_graph {
        spec.id
            .rsplit('/')
            .next()
            .unwrap_or("fx")
            .strip_suffix(".esn")
            .unwrap_or("fx")
    } else {
        let no_ver = spec.id.split('@').next().unwrap_or(&spec.id);
        no_ver.rsplit('.').next().unwrap_or(no_ver)
    };
    let mut clean = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            clean.push(ch.to_ascii_lowercase());
        } else if ch == '-' || ch == '.' {
            clean.push('_');
        }
    }
    let clean = clean.trim_matches('_').to_owned();
    let candidate = if clean.is_empty() || clean.chars().next().is_some_and(|c| c.is_ascii_digit())
    {
        format!("n_{clean}")
    } else {
        clean
    };
    if matches!(
        candidate.as_str(),
        "node"
            | "kernel"
            | "graph"
            | "use"
            | "input"
            | "output"
            | "param"
            | "require"
            | "struct"
            | "type"
            | "fn"
            | "from"
            | "migrate"
            | "return"
            | "let"
            | "if"
            | "else"
            | "for"
            | "while"
            | "true"
            | "false"
    ) {
        format!("{candidate}_node")
    } else {
        candidate
    }
}

#[cfg(feature = "documents")]
pub(super) fn alloc_unique_node_id(
    base: &str,
    graph: Option<&Graph>,
    drafts: &[DraftNode],
) -> String {
    let mut taken: BTreeSet<String> = BTreeSet::new();
    if let Some(g) = graph {
        for n in &g.nodes {
            taken.insert(n.id.to_string());
            if let Some(pfx) = n.id.0.split('.').next() {
                taken.insert(pfx.to_owned());
            }
        }
        for ext in &g.externals {
            taken.insert(ext.clone());
        }
    }
    for d in drafts {
        taken.insert(d.id.clone());
    }
    if !taken.contains(base) {
        return base.to_owned();
    }
    for idx in 2..10_000 {
        let cand = format!("{base}_{idx}");
        if !taken.contains(&cand) {
            return cand;
        }
    }
    format!("{base}_x")
}

/// Extracts the quoted path inside `use "path";`.
#[cfg(feature = "documents")]
pub(super) fn parse_use_path(use_stmt: &str) -> Option<String> {
    let trimmed = use_stmt.trim();
    let after_use = trimmed.strip_prefix("use")?.trim_start();
    let after_q = after_use.strip_prefix('"')?;
    let end = after_q.find('"')?;
    Some(after_q[..end].to_owned())
}

/// Returns `true` when `scene_text` already imports `use_path` or when the
/// Kernel is already declared inline / loaded via that exact path.
#[cfg(feature = "documents")]
pub(super) fn scene_has_use(scene_text: &str, use_path: &str) -> bool {
    let needle = format!("\"{use_path}\"");
    scene_text.lines().any(|line| {
        let t = line.trim();
        t.starts_with("use ") && t.contains(&needle)
    })
}

/// Picks the most semantic self-feedback output port on a node whose
/// structural type matches `in_norm_ty` (preferring `strokes`, `state`, `next`,
/// `feedback`, `accum`, or `history`, falling back to the first compatible output).
pub(super) fn pick_feedback_output_port(
    outputs: &[(String, String)],
    out_norm_tys: &[String],
    in_norm_ty: &str,
) -> Option<String> {
    let norm_at = |i: usize| -> String {
        out_norm_tys
            .get(i)
            .cloned()
            .unwrap_or_else(|| normalize_field_type(&outputs[i].1))
    };
    const PREFERRED: [&str; 6] = ["strokes", "state", "next", "feedback", "accum", "history"];
    for pref in PREFERRED {
        if let Some((i, (name, _))) = outputs
            .iter()
            .enumerate()
            .find(|(_, (n, _))| n.eq_ignore_ascii_case(pref))
            && field_types_compatible(&norm_at(i), in_norm_ty)
        {
            return Some(name.clone());
        }
    }
    outputs
        .iter()
        .enumerate()
        .find(|(i, _)| field_types_compatible(&norm_at(*i), in_norm_ty))
        .map(|(_, (name, _))| name.clone())
}

/// Returns `true` when an input port name conventionally holds previous-frame
/// temporal feedback state (`prev`, `prev_*`, `state`, `history`).
pub(in crate::graph_canvas) fn is_conventional_feedback_input(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "prev"
        || lower.starts_with("prev_")
        || lower == "state"
        || lower == "history"
        || lower == "feedback"
}

/// Finds a compatible committed non-state input source on `draft` to serve as
/// the initial `from <expr>` seed for a draft self-loop (`<~`) port.
#[cfg(feature = "documents")]
pub(super) fn find_draft_state_init(
    draft: &DraftNode,
    port_name: &str,
    draft_ids: &BTreeSet<&str>,
) -> Option<String> {
    if let Some(init) = draft
        .bound_inputs
        .get(port_name)
        .and_then(|b| b.init_expr.as_ref())
    {
        return Some(init.clone());
    }
    let target_norm = draft
        .in_ports
        .iter()
        .enumerate()
        .find(|(_, (p, _))| p == port_name)
        .map(|(i, _)| draft.in_norm_ty(i))
        .unwrap_or_else(|| "*".to_owned());
    for (idx, (other_port, _)) in draft.in_ports.iter().enumerate() {
        if other_port == port_name {
            continue;
        }
        let Some(b) = draft.bound_inputs.get(other_port) else {
            continue;
        };
        if b.is_state || draft_ids.contains(b.src_node.as_str()) {
            continue;
        }
        if field_types_compatible(&draft.in_norm_ty(idx), &target_norm) {
            return Some(b.src_expr.clone());
        }
    }
    None
}

/// Formats a complete top-level `node <id>: ... { ... }` declaration.
#[cfg(feature = "documents")]
pub(super) fn format_draft_node_decl(draft: &DraftNode, extra_domain_window: bool) -> String {
    let empty_drafts = BTreeSet::new();
    let mut body_lines: Vec<String> = Vec::new();
    let format_bind = |port: &str, bind: &DraftBinding| -> String {
        if bind.is_state
            && let Some(init) = find_draft_state_init(draft, port, &empty_drafts)
        {
            return format!("    {port} <~ {} from {init};", bind.src_expr);
        }
        format!("    {port} <- {};", bind.src_expr)
    };
    for (port, _) in &draft.in_ports {
        if let Some(bind) = draft.bound_inputs.get(port) {
            body_lines.push(format_bind(port, bind));
        }
    }
    // Include any bound input whose port wasn't listed in `in_ports`.
    for (port, bind) in &draft.bound_inputs {
        if !draft.in_ports.iter().any(|(p, _)| p == port) {
            body_lines.push(format_bind(port, bind));
        }
    }
    for member in &draft.extra_members {
        body_lines.push(format!("    {member}"));
    }
    if extra_domain_window
        && !draft
            .extra_members
            .iter()
            .any(|m| m.trim_start().starts_with("domain"))
    {
        let is_rows = draft
            .out_ports
            .first()
            .is_some_and(|(_, ty)| ty.trim().starts_with("Rows<"));
        if is_rows {
            body_lines.push("    domain = 1;".to_owned());
        } else {
            body_lines.push("    domain = window();".to_owned());
        }
    }
    let header = if draft.is_graph {
        format!("node {}: graph \"{}\"", draft.id, draft.target_id)
    } else {
        format!("node {}: {}", draft.id, draft.target_id)
    };
    if body_lines.is_empty() {
        format!("{header} {{}}")
    } else {
        format!("{header} {{\n{}\n}}", body_lines.join("\n"))
    }
}

/// Returns `true` when `draft` has all declared input ports bound to committed
/// (non-draft) sources (or valid `<~` self-loops with a committed initializer).
#[cfg(feature = "documents")]
pub(super) fn draft_is_ready(draft: &DraftNode, all_drafts: &[DraftNode]) -> bool {
    let draft_ids: BTreeSet<&str> = all_drafts.iter().map(|d| d.id.as_str()).collect();
    draft.in_ports.iter().all(|(port, _)| {
        let Some(b) = draft.bound_inputs.get(port) else {
            return false;
        };
        if b.is_state && b.src_node == draft.id {
            find_draft_state_init(draft, port, &draft_ids).is_some()
        } else {
            !draft_ids.contains(b.src_node.as_str())
        }
    })
}

/// Resolves the structural output Field type key of `src` inside `session`.
#[cfg(feature = "documents")]
pub(super) fn resolve_source_type(session: &Session, src: &Source) -> String {
    match src {
        Source::External(name) => {
            if let Some(handle) = session.external(name) {
                let host = session.runtime().host();
                if let (Ok(dom), Ok(schema)) = (host.domain(handle), host.schema(handle)) {
                    return structural_domain_schema_key(dom, schema);
                }
            }
            "*".to_owned()
        }
        Source::Node { node, port } => session
            .graph()
            .and_then(|g| g.node(node))
            .and_then(|n| session.runtime().kernel(&n.kernel))
            .and_then(|kv| {
                kv.manifest()
                    .outputs
                    .iter()
                    .enumerate()
                    .find(|(_, o)| o.name == *port)
                    .map(|(i, _)| format_manifest_port_type(&kv, false, i).1)
            })
            .unwrap_or_else(|| "*".to_owned()),
    }
}

pub(in crate::graph_canvas) fn describe_domain_schema(
    dom: entelechy_kernel::Domain,
    schema: &entelechy_kernel::Schema,
) -> String {
    let elem = schema.describe();
    match dom {
        entelechy_kernel::Domain::Grid(_, _) => {
            if elem.eq_ignore_ascii_case("Vec4") {
                "Image".to_owned()
            } else {
                format!("Grid<{elem}>")
            }
        }
        entelechy_kernel::Domain::Rows(_) => format!("Rows<{elem}>"),
        entelechy_kernel::Domain::Volume(_, _, _) => format!("Volume<{elem}>"),
    }
}

/// Checks whether connecting `from_node -> to_node` would introduce a cycle among
/// non-state edges in the live graph.
#[cfg(feature = "documents")]
pub(super) fn would_create_cycle(graph: &Graph, from_node: &str, to_node: &str) -> bool {
    if from_node == to_node {
        return true;
    }
    let mut stack = vec![to_node.to_owned()];
    let mut visited = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if cur == from_node {
            return true;
        }
        if !visited.insert(cur.clone()) {
            continue;
        }
        for n in &graph.nodes {
            let nid = n.id.to_string();
            let reads_cur = n.inputs.values().any(|bind| match bind {
                Binding::Now(Source::Node { node, .. }) => &*node.0 == cur.as_str(),
                Binding::Previous {
                    initial: Source::Node { node, .. },
                    ..
                } => &*node.0 == cur.as_str(),
                _ => false,
            });
            if reads_cur {
                stack.push(nid);
            }
        }
    }
    false
}

/// Checks whether a node id belongs to a folded/placed subgraph (`prefix.child`).
#[cfg(feature = "documents")]
pub(super) fn is_placed_subgraph_node(node_id: &str) -> bool {
    node_id.contains('.')
        && !node_id.starts_with("in:")
        && !node_id.starts_with("out:")
        && !node_id.starts_with("grp:")
}

pub(super) fn is_placed_subgraph_node_any(node_id: &str) -> bool {
    node_id.contains('.')
        && !node_id.starts_with("in:")
        && !node_id.starts_with("out:")
        && !node_id.starts_with("grp:")
}

/// Allocates a unique scene-level `GraphParam` identifier for promoting
/// `node_id.param_name`.
#[cfg(feature = "documents")]
pub(super) fn alloc_unique_param_name(
    node_id: &str,
    param_name: &str,
    graph: Option<&Graph>,
) -> String {
    let mut taken: BTreeSet<String> = BTreeSet::new();
    if let Some(g) = graph {
        for p in &g.params {
            taken.insert(p.name.clone());
        }
    }
    let clean_base = |raw: &str| -> String {
        let mut s = String::new();
        for ch in raw.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                s.push(ch);
            } else {
                s.push('_');
            }
        }
        let s = s.trim_matches('_').to_owned();
        if s.is_empty() || s.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            format!("p_{s}")
        } else {
            s
        }
    };
    let simple = clean_base(param_name);
    if !taken.contains(&simple) {
        return simple;
    }
    let qualified = clean_base(&format!("{node_id}_{param_name}"));
    if !taken.contains(&qualified) {
        return qualified;
    }
    for idx in 2..10_000 {
        let cand = format!("{qualified}_{idx}");
        if !taken.contains(&cand) {
            return cand;
        }
    }
    format!("{qualified}_x")
}

#[cfg(feature = "documents")]
pub(super) fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Formats `output <out_name> <- <new_src>` while preserving any existing
/// `to <device>` / `to "path"` / `to bytes "..."` / `to files "..."` clause
/// present on that output statement in `scene_text`.
#[cfg(feature = "documents")]
pub(in crate::graph_canvas) fn format_output_stmt(
    scene_text: &str,
    out_name: &str,
    new_src: &str,
) -> String {
    if let Some(to_clause) = extract_output_to_clause(scene_text, out_name) {
        format!("output {out_name} <- {new_src} {to_clause};")
    } else {
        format!("output {out_name} <- {new_src};")
    }
}

/// Lex-safe scan of top-level `output <out_name> <- ... [to ...];` statements
/// returning the preserved `to ...` tail (without trailing `;`), if present.
#[cfg(feature = "documents")]
pub(super) fn extract_output_to_clause(scene_text: &str, out_name: &str) -> Option<String> {
    let bytes = scene_text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    while i < len {
        // Skip `//` line comments.
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Skip quoted strings.
        if bytes[i] == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if bytes[i] == b'{' {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if brace_depth == 0
            && scene_text[i..].starts_with("output")
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
            && (i + 6 >= len || !is_ident_byte(bytes[i + 6]))
        {
            let mut j = i + 6;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let name_start = j;
            while j < len && is_ident_byte(bytes[j]) {
                j += 1;
            }
            if &scene_text[name_start..j] == out_name {
                // Scan to top-level `;` respecting strings and comments.
                let stmt_start = j;
                let mut k = j;
                let mut semi = None;
                while k < len {
                    if k + 1 < len && bytes[k] == b'/' && bytes[k + 1] == b'/' {
                        while k < len && bytes[k] != b'\n' {
                            k += 1;
                        }
                        continue;
                    }
                    if bytes[k] == b'"' {
                        k += 1;
                        while k < len {
                            if bytes[k] == b'\\' && k + 1 < len {
                                k += 2;
                            } else if bytes[k] == b'"' {
                                k += 1;
                                break;
                            } else {
                                k += 1;
                            }
                        }
                        continue;
                    }
                    if bytes[k] == b';' {
                        semi = Some(k);
                        break;
                    }
                    k += 1;
                }
                let stmt_end = semi?;
                let inner = &scene_text[stmt_start..stmt_end];
                let inner_bytes = inner.as_bytes();
                let mut m = 0usize;
                let mut after_arrow = None;
                while m + 1 < inner_bytes.len() {
                    if inner_bytes[m] == b'/' && inner_bytes[m + 1] == b'/' {
                        while m < inner_bytes.len() && inner_bytes[m] != b'\n' {
                            m += 1;
                        }
                        continue;
                    }
                    if inner_bytes[m] == b'"' {
                        m += 1;
                        while m < inner_bytes.len() {
                            if inner_bytes[m] == b'\\' && m + 1 < inner_bytes.len() {
                                m += 2;
                            } else if inner_bytes[m] == b'"' {
                                m += 1;
                                break;
                            } else {
                                m += 1;
                            }
                        }
                        continue;
                    }
                    if inner_bytes[m] == b'<' && inner_bytes[m + 1] == b'-' {
                        after_arrow = Some(m + 2);
                        break;
                    }
                    m += 1;
                }
                let mut p = after_arrow?;
                while p < inner_bytes.len() {
                    if p + 1 < inner_bytes.len()
                        && inner_bytes[p] == b'/'
                        && inner_bytes[p + 1] == b'/'
                    {
                        while p < inner_bytes.len() && inner_bytes[p] != b'\n' {
                            p += 1;
                        }
                        continue;
                    }
                    if inner_bytes[p] == b'"' {
                        p += 1;
                        while p < inner_bytes.len() {
                            if inner_bytes[p] == b'\\' && p + 1 < inner_bytes.len() {
                                p += 2;
                            } else if inner_bytes[p] == b'"' {
                                p += 1;
                                break;
                            } else {
                                p += 1;
                            }
                        }
                        continue;
                    }
                    if inner[p..].starts_with("to")
                        && (p == 0 || !is_ident_byte(inner_bytes[p - 1]))
                        && (p + 2 < inner_bytes.len() && inner_bytes[p + 2].is_ascii_whitespace())
                    {
                        let tail = inner[p..].trim();
                        if !tail.is_empty() {
                            return Some(tail.to_owned());
                        }
                    }
                    p += 1;
                }
                return None;
            }
        }
        i += 1;
    }
    None
}

#[cfg(feature = "documents")]
pub(super) enum NodeDeclSource {
    InlineKernelBlock(String),
    StandardMembers(Vec<String>),
}

/// Lex-safe inspection of a top-level `node <node_id>: ... { ... }` declaration,
/// distinguishing inline `kernel { ... }` blocks from regular Kernel nodes and
/// extracting non-input members safely past `//` comments, `"..."` strings, and
/// nested `{ ... }` blocks.
#[cfg(feature = "documents")]
pub(super) fn inspect_node_decl_source(
    scene_text: &str,
    node_id: &str,
    inputs: &BTreeMap<String, Binding>,
) -> Option<NodeDeclSource> {
    let bytes = scene_text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    while i < len {
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if bytes[i] == b'{' {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if brace_depth == 0
            && scene_text[i..].starts_with("node")
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
            && (i + 4 >= len || !is_ident_byte(bytes[i + 4]))
        {
            let mut j = i + 4;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let name_start = j;
            while j < len && is_ident_byte(bytes[j]) {
                j += 1;
            }
            if &scene_text[name_start..j] == node_id {
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j >= len || bytes[j] != b':' {
                    i += 1;
                    continue;
                }
                let after_colon = j + 1;
                // Find the opening `{` of this node block outside strings/comments.
                let mut k = after_colon;
                let mut open_brace = None;
                while k < len {
                    if k + 1 < len && bytes[k] == b'/' && bytes[k + 1] == b'/' {
                        while k < len && bytes[k] != b'\n' {
                            k += 1;
                        }
                        continue;
                    }
                    if bytes[k] == b'"' {
                        k += 1;
                        while k < len {
                            if bytes[k] == b'\\' && k + 1 < len {
                                k += 2;
                            } else if bytes[k] == b'"' {
                                k += 1;
                                break;
                            } else {
                                k += 1;
                            }
                        }
                        continue;
                    }
                    if bytes[k] == b'{' {
                        open_brace = Some(k);
                        break;
                    }
                    k += 1;
                }
                let open = open_brace?;
                // Match closing `}` lex-safely.
                let mut d = 0usize;
                let mut c = open;
                let mut close_brace = None;
                while c < len {
                    if c + 1 < len && bytes[c] == b'/' && bytes[c + 1] == b'/' {
                        while c < len && bytes[c] != b'\n' {
                            c += 1;
                        }
                        continue;
                    }
                    if bytes[c] == b'"' {
                        c += 1;
                        while c < len {
                            if bytes[c] == b'\\' && c + 1 < len {
                                c += 2;
                            } else if bytes[c] == b'"' {
                                c += 1;
                                break;
                            } else {
                                c += 1;
                            }
                        }
                        continue;
                    }
                    if bytes[c] == b'{' {
                        d += 1;
                    } else if bytes[c] == b'}' {
                        d = d.saturating_sub(1);
                        if d == 0 {
                            close_brace = Some(c);
                            break;
                        }
                    }
                    c += 1;
                }
                let close = close_brace?;
                let header = scene_text[after_colon..open].trim();
                let is_inline_kernel = header == "kernel"
                    || header.strip_prefix("kernel").is_some_and(|rest| {
                        rest.as_bytes()
                            .first()
                            .is_some_and(|b| b.is_ascii_whitespace())
                    });
                if is_inline_kernel {
                    return Some(NodeDeclSource::InlineKernelBlock(
                        scene_text[open..=close].to_owned(),
                    ));
                }
                let body = &scene_text[open + 1..close];
                return Some(NodeDeclSource::StandardMembers(
                    extract_non_input_members_lex_safe(body, inputs),
                ));
            }
        }
        i += 1;
    }
    None
}

/// Splits a regular node `{ ... }` body on top-level `;` outside strings, `//`
/// comments, and nested brackets, keeping non-input members (`domain`, params,
/// `async`, `awake`, etc.) verbatim.
#[cfg(feature = "documents")]
pub(super) fn extract_non_input_members_lex_safe(
    body: &str,
    inputs: &BTreeMap<String, Binding>,
) -> Vec<String> {
    let bytes = body.as_bytes();
    let len = bytes.len();
    let mut out = Vec::new();
    let mut stmt_start = 0usize;
    let mut i = 0usize;
    let mut brace = 0usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;

    while i < len {
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        match bytes[i] {
            b'{' => brace += 1,
            b'}' => brace = brace.saturating_sub(1),
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b';' if brace == 0 && paren == 0 && bracket == 0 => {
                let raw = &body[stmt_start..i];
                let cleaned = strip_leading_comments(raw);
                if !cleaned.is_empty() && !has_top_level_arrow(cleaned) {
                    let is_input_lhs = cleaned
                        .split_once('=')
                        .is_some_and(|(lhs, _)| inputs.contains_key(lhs.trim()));
                    if !is_input_lhs {
                        out.push(format!("{cleaned};"));
                    }
                }
                stmt_start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

#[cfg(feature = "documents")]
pub(super) fn strip_leading_comments(mut s: &str) -> &str {
    loop {
        s = s.trim_start();
        if s.starts_with("//") {
            match s.find('\n') {
                Some(nl) => s = &s[nl + 1..],
                None => return "",
            }
        } else {
            return s.trim();
        }
    }
}

#[cfg(feature = "documents")]
pub(super) fn has_top_level_arrow(stmt: &str) -> bool {
    let bytes = stmt.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i + 1 < len {
        if bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        match bytes[i] {
            b'{' | b'(' | b'[' => depth += 1,
            b'}' | b')' | b']' => depth = depth.saturating_sub(1),
            b'<' if depth == 0 && (bytes[i + 1] == b'-' || bytes[i + 1] == b'~') => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

/// Produces a compact human-readable Undo summary for an external or AI
/// protocol scene edit (`ai compose (+bloom, +glow)`, `file edit`, etc.).
#[cfg(feature = "documents")]
pub(super) fn summarize_external_scene_change(
    session: &Session,
    prev_rev: u64,
    before: &str,
    after: &str,
) -> String {
    let changes = if prev_rev == u64::MAX {
        Vec::new()
    } else {
        session.changes_since(prev_rev)
    };
    let actor = if changes
        .iter()
        .any(|r| matches!(r.origin, entelechy_session::Origin::Protocol(_)))
    {
        "ai compose"
    } else if changes
        .iter()
        .any(|r| matches!(r.origin, entelechy_session::Origin::Document(_)))
    {
        "file edit"
    } else {
        "scene compose"
    };
    let prev_nodes = extract_top_level_node_ids(before);
    let next_nodes = extract_top_level_node_ids(after);
    let mut delta: Vec<String> = Vec::new();
    for id in next_nodes.difference(&prev_nodes).take(3) {
        delta.push(format!("+{id}"));
    }
    for id in prev_nodes.difference(&next_nodes).take(3) {
        delta.push(format!("-{id}"));
    }
    if delta.is_empty() {
        actor.to_owned()
    } else {
        format!("{actor} ({})", delta.join(", "))
    }
}

/// Extracts top-level `node <id>:` identifiers lex-safely for concise diff summaries.
#[cfg(feature = "documents")]
pub(super) fn extract_top_level_node_ids(scene_text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let bytes = scene_text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < len {
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if bytes[i] == b'{' {
            depth += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b'}' {
            depth = depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if depth == 0
            && scene_text[i..].starts_with("node")
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
            && (i + 4 >= len || !is_ident_byte(bytes[i + 4]))
        {
            let mut j = i + 4;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let start = j;
            while j < len && is_ident_byte(bytes[j]) {
                j += 1;
            }
            if j > start {
                let name = &scene_text[start..j];
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < len && bytes[j] == b':' {
                    out.insert(name.to_owned());
                }
            }
        }
        i += 1;
    }
    out
}

#[cfg(feature = "documents")]
pub(super) fn compact_error(err: &str) -> String {
    let first = err.lines().next().unwrap_or(err).trim();
    if first.chars().count() > 88 {
        let s: String = first.chars().take(85).collect();
        format!("{s}...")
    } else {
        first.to_owned()
    }
}
