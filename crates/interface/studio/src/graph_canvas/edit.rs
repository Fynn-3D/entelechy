//! Interactive Node Graph topology editing engine for Studio (`GRAPH` tab):
//!
//! - Field type normalization, compatibility checks (`Image` <-> `Grid<Vec4>`),
//!   and semantic port socket colors.
//! - Live `.esn` wiring, rewiring, primary output routing, and auto-bypass
//!   node deletion through [`entelechy_session::Session::apply_scene_edits`].
//! - Canvas-local draft nodes for half-wired additions that auto-promote
//!   atomically once every required input port is connected.
//! - Per-scene Undo / Redo snapshot stack backed by validated scene texts.

use std::collections::BTreeMap;
#[cfg(feature = "documents")]
use std::collections::BTreeSet;

#[cfg(feature = "documents")]
use entelechy_graph::{Binding, Graph, Source};
use entelechy_session::Session;

use crate::theme::ThemePalette;

use super::{
    GraphCanvas, GraphEdgeHit, GraphLayoutMode, GraphNodeKind, PortDirection,
    point_to_segment_dist2,
};

#[cfg(feature = "documents")]
const MAX_UNDO_STEPS: usize = 64;

/// Compact specification for spawning a new node from the Node Picker / Catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeSpawnSpec {
    /// True for a preset `.esn` subgraph (`graph "..."`), false for a `.ent` Kernel.
    pub is_graph: bool,
    /// Kernel id (`image.blur@1`) or preset graph path (`pkg.entpkg/graphs/foo.esn`).
    pub id: String,
    /// Owning package short name, or `None` for local project documents.
    pub package: Option<String>,
    /// Optional `use "...";` statement required before referencing this Kernel.
    pub use_stmt: Option<String>,
    /// Leading documentation summary, if any.
    pub doc: Option<String>,
    /// Declared input ports `(name, display_type)`.
    pub inputs: Vec<(String, String)>,
    /// Canonical structural input type keys matching `inputs` by index.
    pub in_norm_tys: Vec<String>,
    /// Declared output ports `(name, display_type)`.
    pub outputs: Vec<(String, String)>,
    /// Canonical structural output type keys matching `outputs` by index.
    pub out_norm_tys: Vec<String>,
    /// Declared parameters `(name, type, default)`.
    pub params: Vec<(String, String, String)>,
    /// Optional `@domain(...)` default `.esn` domain expression.
    pub default_domain: Option<String>,
}

impl NodeSpawnSpec {
    /// Returns the structural normalized type key for input port `idx`.
    pub(super) fn in_norm_ty(&self, idx: usize) -> String {
        self.in_norm_tys
            .get(idx)
            .cloned()
            .unwrap_or_else(|| normalize_field_type(&self.inputs[idx].1))
    }

    /// Returns the structural normalized type key for output port `idx`.
    pub(super) fn out_norm_ty(&self, idx: usize) -> String {
        self.out_norm_tys
            .get(idx)
            .cloned()
            .unwrap_or_else(|| normalize_field_type(&self.outputs[idx].1))
    }
}

/// Optional wire context carried when the user drags a wire into empty space to
/// open the Node Picker and auto-connect the newly placed node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireSpawnContext {
    /// Visible node id where the wire started (`"sim"`, `"in:tex"`, `"out:result"`, or draft id).
    pub anchor_node: String,
    /// Port name on `anchor_node`.
    pub anchor_port: String,
    /// Declared Field type on `anchor_port`.
    pub anchor_ty: String,
    /// Normalized Field type for compatibility checks.
    pub anchor_norm_ty: String,
    /// Direction of `anchor_port` (`Output` means we need a compatible input on the new node).
    pub anchor_dir: PortDirection,
    /// Whether `anchor_node` is currently an uncommitted canvas draft node.
    pub anchor_is_draft: bool,
}

/// One draft input connection waiting inside an uncommitted canvas [`DraftNode`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftBinding {
    /// Producing visible node id (`"init"`, `"in:tex"`, or another draft node id).
    pub src_node: String,
    /// Producing output port name.
    pub src_port: String,
    /// `.esn` source expression (`"init.result"` or `"tex"`).
    pub src_expr: String,
    /// True when this input carries `<~` previous-frame state feedback (e.g. a draft self-loop).
    pub is_state: bool,
    /// Optional explicit `from <init_expr>` initializer captured for `<~` state feedback.
    pub init_expr: Option<String>,
}

/// An uncommitted node staged on the Studio canvas until its required input
/// ports are wired and atomically promoted into `.esn`.
#[derive(Clone, Debug)]
pub struct DraftNode {
    /// Unique `.esn` node identifier allocated when placed.
    pub id: String,
    /// True for a preset `.esn` subgraph (`graph "..."`), false for a `.ent` Kernel.
    pub is_graph: bool,
    /// Kernel id (`image.blur@1`) or preset path (`pkg.entpkg/graphs/foo.esn`).
    pub target_id: String,
    /// Optional `use "...";` statement needed in `scene.esn`.
    pub use_stmt: Option<String>,
    /// Short card subtitle.
    pub sub: String,
    /// Optional leading `///` documentation summary from Catalog/Kernel.
    pub doc: Option<String>,
    /// World-space top-left X coordinate where the user placed this draft.
    pub world_x: f32,
    /// World-space top-left Y coordinate where the user placed this draft.
    pub world_y: f32,
    /// Declared input ports `(name, display_type)`.
    pub in_ports: Vec<(String, String)>,
    /// Canonical structural input type keys matching `in_ports` by index.
    pub in_norm_tys: Vec<String>,
    /// Declared output ports `(name, display_type)`.
    pub out_ports: Vec<(String, String)>,
    /// Canonical structural output type keys matching `out_ports` by index.
    pub out_norm_tys: Vec<String>,
    /// Declared parameters `(name, type, default)`.
    pub params: Vec<(String, String, String)>,
    /// Input port bindings currently attached to this draft.
    pub bound_inputs: BTreeMap<String, DraftBinding>,
    /// Preserved non-input node members (e.g. tuned literal params like `amp = 2.84;`)
    /// carried across live-to-draft demotion and copy/paste.
    pub extra_members: Vec<String>,
    /// Downstream rewires queued to apply atomically when this draft promotes:
    /// `(dst_visible_id, dst_port_name, draft_output_port)`.
    pub deferred_outs: Vec<(String, String, String)>,
}

impl DraftNode {
    /// Returns the structural normalized type key for input port `idx`.
    pub(super) fn in_norm_ty(&self, idx: usize) -> String {
        self.in_norm_tys
            .get(idx)
            .cloned()
            .unwrap_or_else(|| normalize_field_type(&self.in_ports[idx].1))
    }

    /// Returns the structural normalized type key for output port `idx`.
    pub(super) fn out_norm_ty(&self, idx: usize) -> String {
        self.out_norm_tys
            .get(idx)
            .cloned()
            .unwrap_or_else(|| normalize_field_type(&self.out_ports[idx].1))
    }
}

/// Snapshot pair stored in the Studio graph Undo / Redo stack.
#[derive(Clone, Debug)]
pub(super) struct GraphUndoEntry {
    #[cfg(feature = "documents")]
    pub(super) before: String,
    #[cfg(feature = "documents")]
    pub(super) after: String,
    pub(super) summary: String,
}

/// Input binding entry stored in a copied node, preserving both `<-` and `<~`.
#[cfg(feature = "documents")]
#[derive(Clone, Debug)]
enum ClipboardBinding {
    Now {
        port: String,
        raw_expr: String,
        internal: Option<(String, String)>,
    },
    Previous {
        port: String,
        src_expr: String,
        src_internal: Option<(String, String)>,
        init_expr: String,
        init_internal: Option<(String, String)>,
        migration: Option<String>,
    },
}

/// One node copied into the canvas-local clipboard (`Ctrl+C` / `Ctrl+D`).
#[derive(Clone, Debug)]
pub(super) struct ClipboardNode {
    #[cfg(feature = "documents")]
    orig_id: String,
    #[cfg(feature = "documents")]
    is_draft: bool,
    #[cfg(feature = "documents")]
    is_graph: bool,
    #[cfg(feature = "documents")]
    target_id: String,
    #[cfg(feature = "documents")]
    use_stmt: Option<String>,
    #[cfg(feature = "documents")]
    sub: String,
    #[cfg(feature = "documents")]
    doc: Option<String>,
    #[cfg(feature = "documents")]
    world_x: f32,
    #[cfg(feature = "documents")]
    world_y: f32,
    #[cfg(feature = "documents")]
    in_ports: Vec<(String, String)>,
    #[cfg(feature = "documents")]
    in_norm_tys: Vec<String>,
    #[cfg(feature = "documents")]
    out_ports: Vec<(String, String)>,
    #[cfg(feature = "documents")]
    out_norm_tys: Vec<String>,
    #[cfg(feature = "documents")]
    params: Vec<(String, String, String)>,
    /// Input wiring preserved verbatim (`<-` and `<~` state feedback) with
    /// internal references recorded for clean multi-node remapping.
    #[cfg(feature = "documents")]
    inputs: Vec<ClipboardBinding>,
    /// Extra member lines preserved verbatim from `.esn` (`domain = ...;`, `gain = ...;`, etc.).
    #[cfg(feature = "documents")]
    extra_members: Vec<String>,
    /// Raw `{ ... }` body when duplicating an inline `node x: kernel { ... }` node.
    #[cfg(feature = "documents")]
    inline_kernel_block: Option<String>,
}

/// Outcome of one interactive topology edit performed on [`GraphCanvas`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphEditOutcome {
    /// Scene `.esn` was atomically validated, written, and hot-synced.
    Committed {
        /// Short human-readable summary for toast and `SESSION` timeline.
        summary: String,
        /// Optional node id to select after the edit.
        select: Option<String>,
    },
    /// Canvas-local draft state changed without mutating `.esn` yet.
    DraftUpdated {
        /// Short human-readable guidance for the user toast.
        summary: String,
        /// Optional draft node id to keep selected.
        select: Option<String>,
    },
    /// Edit was rejected cleanly without touching the live running scene.
    Rejected(String),
}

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
pub(super) fn structural_schema_key(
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
pub(super) fn structural_domain_schema_key(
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
pub(super) fn format_manifest_port_type(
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
fn base_node_ident(spec: &NodeSpawnSpec) -> String {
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
fn alloc_unique_node_id(base: &str, graph: Option<&Graph>, drafts: &[DraftNode]) -> String {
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
fn parse_use_path(use_stmt: &str) -> Option<String> {
    let trimmed = use_stmt.trim();
    let after_use = trimmed.strip_prefix("use")?.trim_start();
    let after_q = after_use.strip_prefix('"')?;
    let end = after_q.find('"')?;
    Some(after_q[..end].to_owned())
}

/// Returns `true` when `scene_text` already imports `use_path` or when the
/// Kernel is already declared inline / loaded via that exact path.
#[cfg(feature = "documents")]
fn scene_has_use(scene_text: &str, use_path: &str) -> bool {
    let needle = format!("\"{use_path}\"");
    scene_text.lines().any(|line| {
        let t = line.trim();
        t.starts_with("use ") && t.contains(&needle)
    })
}

/// Picks the most semantic self-feedback output port on a node whose
/// structural type matches `in_norm_ty` (preferring `strokes`, `state`, `next`,
/// `feedback`, `accum`, or `history`, falling back to the first compatible output).
fn pick_feedback_output_port(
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
pub(super) fn is_conventional_feedback_input(name: &str) -> bool {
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
fn find_draft_state_init(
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
fn format_draft_node_decl(draft: &DraftNode, extra_domain_window: bool) -> String {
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
fn draft_is_ready(draft: &DraftNode, all_drafts: &[DraftNode]) -> bool {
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
fn resolve_source_type(session: &Session, src: &Source) -> String {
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

pub(super) fn describe_domain_schema(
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
fn would_create_cycle(graph: &Graph, from_node: &str, to_node: &str) -> bool {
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
fn is_placed_subgraph_node(node_id: &str) -> bool {
    node_id.contains('.')
        && !node_id.starts_with("in:")
        && !node_id.starts_with("out:")
        && !node_id.starts_with("grp:")
}

impl GraphCanvas {
    /// Whether the Undo stack holds at least one graph edit.
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Whether the Redo stack holds at least one undone graph edit.
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Summary of the next Undo action, if any.
    pub fn undo_summary(&self) -> Option<&str> {
        self.undo_stack.last().map(|e| e.summary.as_str())
    }

    /// Summary of the next Redo action, if any.
    pub fn redo_summary(&self) -> Option<&str> {
        self.redo_stack.last().map(|e| e.summary.as_str())
    }

    /// Active canvas draft nodes awaiting required input wiring.
    pub fn draft_nodes(&self) -> &[DraftNode] {
        &self.draft_nodes
    }

    /// Returns a draft node by visible id, if present.
    pub fn draft_node(&self, id: &str) -> Option<&DraftNode> {
        self.draft_nodes.iter().find(|d| d.id == id)
    }

    /// Ensures the canvas is in an editable card layout (`Flow` or `Seed`),
    /// switching from celestial star views (`Nebula` / `Ring`) to `Flow`
    /// automatically when the user starts adding or wiring nodes.
    pub fn ensure_editable_card_mode(&mut self) {
        if matches!(self.mode, GraphLayoutMode::Nebula | GraphLayoutMode::Ring) {
            self.set_mode(GraphLayoutMode::Flow);
        }
    }

    #[cfg(feature = "documents")]
    fn push_undo(&mut self, before: String, after: String, summary: String) {
        if before == after {
            return;
        }
        self.undo_stack.push(GraphUndoEntry {
            before,
            after,
            summary,
        });
        if self.undo_stack.len() > MAX_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    #[cfg(feature = "documents")]
    fn record_committed_scene(&mut self, session: &Session, text: String) {
        self.last_observed_rev = session.position().0;
        let uri = session.scene_display_uri();
        let branch = session
            .multiverse_head()
            .and_then(|(b, ..)| b)
            .unwrap_or("main")
            .to_owned();
        self.last_known_scene = Some((uri, branch, text));
    }

    /// Observes `session` in O(1) steady-frame time (`session.position().0` check)
    /// and captures any external or AI Creation Protocol `compose` `.esn` edit
    /// directly into the shared Studio Undo stack so `Ctrl+Z` reverts AI edits too.
    /// Returns `true` when a new external Undo step was recorded.
    #[cfg(feature = "documents")]
    pub fn observe_scene_changes(&mut self, session: &Session) -> bool {
        let rev = session.position().0;
        let branch = session
            .multiverse_head()
            .and_then(|(b, ..)| b)
            .unwrap_or("main");
        if rev == self.last_observed_rev
            && self
                .last_known_scene
                .as_ref()
                .is_some_and(|(_, b, _)| b == branch)
        {
            return false;
        }
        let prev_rev = self.last_observed_rev;
        self.last_observed_rev = rev;
        if !session.scene_is_writable() {
            self.last_known_scene = None;
            return false;
        }
        let Ok(cur_text) = session.scene_text() else {
            return false;
        };
        let uri = session.scene_display_uri();
        let mut recorded = false;
        if let Some((prev_uri, prev_branch, prev_text)) = &self.last_known_scene
            && *prev_uri == uri
            && *prev_branch == branch
            && *prev_text != cur_text
        {
            let summary = summarize_external_scene_change(session, prev_rev, prev_text, &cur_text);
            self.push_undo(prev_text.clone(), cur_text.clone(), summary);
            recorded = true;
        }
        self.last_known_scene = Some((uri, branch.to_owned(), cur_text));
        if recorded {
            self.prune_stale_draft_refs(session);
        }
        recorded
    }

    /// Observes external/AI scene changes (no-op without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn observe_scene_changes(&mut self, _session: &Session) -> bool {
        false
    }

    #[cfg(feature = "documents")]
    fn bump_drafts(&mut self) {
        self.draft_rev = self.draft_rev.wrapping_add(1);
        self.layout_sig = 0;
        self.cached_graph = None;
        self.invalidate_caches();
    }

    /// Connects producing port `(from_node, from_port)` into consuming port
    /// `(to_node, to_port)`, handling live `.esn` rewiring, primary `output`
    /// routing, and canvas draft auto-promotion transparently.
    #[cfg(feature = "documents")]
    pub fn connect_ports(
        &mut self,
        session: &mut Session,
        from_node: &str,
        from_port: &str,
        to_node: &str,
        to_port: &str,
    ) -> GraphEditOutcome {
        if is_placed_subgraph_node(to_node) {
            return GraphEditOutcome::Rejected(format!(
                "`{to_node}` belongs to a placed subgraph; edit its subgraph `.esn`"
            ));
        }
        if to_node.starts_with("in:") {
            return GraphEditOutcome::Rejected("target has no editable input ports".to_owned());
        }
        if from_node.starts_with("out:") {
            return GraphEditOutcome::Rejected("source has no output port".to_owned());
        }

        // Validate structural Field type compatibility from cached visible port metadata.
        let src_ty = self.find_port_type(from_node, from_port, PortDirection::Output);
        let dst_ty = self.find_port_type(to_node, to_port, PortDirection::Input);
        let src_norm = self.find_port_norm_type(from_node, from_port, PortDirection::Output);
        let dst_norm = self.find_port_norm_type(to_node, to_port, PortDirection::Input);
        if let (Some(sn), Some(dn)) = (src_norm.as_deref(), dst_norm.as_deref())
            && !field_types_compatible(sn, dn)
        {
            let st = src_ty.as_deref().unwrap_or(sn);
            let dt = dst_ty.as_deref().unwrap_or(dn);
            return GraphEditOutcome::Rejected(format!(
                "type mismatch: `{from_node}.{from_port}` ({st}) cannot feed `{to_node}.{to_port}` ({dt})"
            ));
        }

        let from_is_draft = self.draft_nodes.iter().any(|d| d.id == from_node);
        let to_is_draft = self.draft_nodes.iter().any(|d| d.id == to_node);
        let src_expr = format_source_expr(from_node, from_port);

        // Case 1: Target is an uncommitted canvas draft node (including draft `<~` self-loops!).
        if to_is_draft {
            let is_self_loop = from_node == to_node;
            if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == to_node) {
                if is_self_loop {
                    let existing_init = draft.bound_inputs.get(to_port).and_then(|prev| {
                        if prev.is_state {
                            prev.init_expr.clone()
                        } else {
                            Some(prev.src_expr.clone())
                        }
                    });
                    draft.bound_inputs.insert(
                        to_port.to_owned(),
                        DraftBinding {
                            src_node: from_node.to_owned(),
                            src_port: from_port.to_owned(),
                            src_expr,
                            is_state: true,
                            init_expr: existing_init,
                        },
                    );
                } else if let Some(prev) = draft.bound_inputs.get_mut(to_port)
                    && prev.is_state
                    && prev.init_expr.is_none()
                    && !from_is_draft
                {
                    // Supplying a committed initial seed onto an already self-looped draft port!
                    prev.init_expr = Some(src_expr);
                } else {
                    draft.bound_inputs.insert(
                        to_port.to_owned(),
                        DraftBinding {
                            src_node: from_node.to_owned(),
                            src_port: from_port.to_owned(),
                            src_expr,
                            is_state: false,
                            init_expr: None,
                        },
                    );
                }
            }
            self.bump_drafts();
            if let Some(outcome) = self.try_promote_ready_drafts(session) {
                return outcome;
            }
            let remaining = self
                .draft_node(to_node)
                .map(|d| d.in_ports.len().saturating_sub(d.bound_inputs.len()))
                .unwrap_or(0);
            let msg = if is_self_loop {
                if remaining > 0 {
                    format!("looped {to_node}.{to_port} <~ · {remaining} input(s) left")
                } else {
                    format!("looped {to_node}.{to_port} <~ · wire an initial source to activate")
                }
            } else if remaining > 0 {
                format!("wired {to_node}.{to_port} · {remaining} input(s) left")
            } else {
                format!("wired {to_node}.{to_port} · waiting on upstream draft")
            };
            return GraphEditOutcome::DraftUpdated {
                summary: msg,
                select: Some(to_node.to_owned()),
            };
        }

        // Case 2: Source is a draft node feeding a committed live node or output.
        if from_is_draft {
            if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == from_node) {
                draft
                    .deferred_outs
                    .retain(|(dn, dp, _)| !(dn == to_node && dp == to_port));
                draft.deferred_outs.push((
                    to_node.to_owned(),
                    to_port.to_owned(),
                    from_port.to_owned(),
                ));
            }
            self.bump_drafts();
            if let Some(outcome) = self.try_promote_ready_drafts(session) {
                return outcome;
            }
            return GraphEditOutcome::DraftUpdated {
                summary: format!(
                    "queued {from_node}.{from_port} -> {to_node}.{to_port} (connect {from_node} inputs to commit)"
                ),
                select: Some(from_node.to_owned()),
            };
        }

        // Case 3: Live -> Live (or External -> Live / Live -> Output) atomic `.esn` edit.
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }

        // Self-loops (`paint.result -> paint.prev`) and backward graph cycles
        // (`b.out -> a.prev`) automatically upgrade an already-initialized input
        // port into Entelechy's native temporal state feedback (`<~ ... from ...;`).
        let is_feedback_loop = !to_node.starts_with("out:")
            && !to_node.starts_with("grp:")
            && !from_node.starts_with("in:")
            && !from_node.starts_with("grp:")
            && (from_node == to_node
                || session
                    .graph()
                    .is_some_and(|g| would_create_cycle(g, from_node, to_node)));

        let feedback_stmt = if is_feedback_loop {
            let existing = session
                .graph()
                .and_then(|g| g.nodes.iter().find(|n| &*n.id.0 == to_node))
                .and_then(|n| n.inputs.get(to_port));
            match existing {
                Some(Binding::Now(init)) => Some((
                    format!("{to_port} <~ {src_expr} from {init};"),
                    format!("state feedback {to_node}.{to_port} <~ {src_expr} from {init}"),
                )),
                Some(Binding::Previous {
                    initial, migration, ..
                }) => {
                    let stmt = if let Some(mig) = migration {
                        format!("{to_port} <~ {src_expr} from {initial} migrate {mig};")
                    } else {
                        format!("{to_port} <~ {src_expr} from {initial};")
                    };
                    Some((
                        stmt,
                        format!("state feedback {to_node}.{to_port} <~ {src_expr} from {initial}"),
                    ))
                }
                None => {
                    return GraphEditOutcome::Rejected(format!(
                        "connect an initial source into `{to_node}.{to_port}` first, then loop `{from_node}.{from_port}` back for `<~` state feedback"
                    ));
                }
            }
        } else {
            None
        };

        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };

        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let (edits, summary, focus_id) = if let Some(out_name) = to_node.strip_prefix("out:") {
            let edit = Edit {
                target: Target::Statement {
                    kind: StatementKind::Output,
                    name: out_name.to_owned(),
                },
                text: Some(format_output_stmt(&before, out_name, &src_expr)),
            };
            (
                vec![edit],
                format!("output {out_name} <- {src_expr}"),
                to_node.to_owned(),
            )
        } else if let Some((stmt, sum)) = feedback_stmt {
            let edit = Edit {
                target: Target::Member {
                    node: to_node.to_owned(),
                    member: to_port.to_owned(),
                },
                text: Some(stmt),
            };
            (vec![edit], sum, to_node.to_owned())
        } else {
            let esn_to = to_node.strip_prefix("grp:").unwrap_or(to_node);
            let edit = Edit {
                target: Target::Member {
                    node: esn_to.to_owned(),
                    member: to_port.to_owned(),
                },
                text: Some(format!("{to_port} <- {src_expr};")),
            };
            (
                vec![edit],
                format!("wired {esn_to}.{to_port} <- {src_expr}"),
                to_node.to_owned(),
            )
        };

        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                self.select(Some(focus_id.clone()));
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: Some(focus_id),
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Connects producing port `(from_node, from_port)` into consuming port
    /// `(to_node, to_port)` (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn connect_ports(
        &mut self,
        _session: &mut Session,
        _from_node: &str,
        _from_port: &str,
        _to_node: &str,
        _to_port: &str,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Disconnects a bound input port. Draft bindings always detach immediately;
    /// live `.esn` ports detach when optional or report a clear prompt if the
    /// Kernel requires that input.
    #[cfg(feature = "documents")]
    pub fn disconnect_input(
        &mut self,
        session: &mut Session,
        node_id: &str,
        port_name: &str,
    ) -> GraphEditOutcome {
        if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == node_id) {
            if draft.bound_inputs.remove(port_name).is_some() {
                self.bump_drafts();
                return GraphEditOutcome::DraftUpdated {
                    summary: format!("disconnected draft {node_id}.{port_name}"),
                    select: Some(node_id.to_owned()),
                };
            }
            return GraphEditOutcome::Rejected(format!("{node_id}.{port_name} is not connected"));
        }
        // Check if any draft node has a deferred output targeting `(node_id, port_name)`.
        let mut removed_deferred = false;
        for d in &mut self.draft_nodes {
            let before_len = d.deferred_outs.len();
            d.deferred_outs
                .retain(|(dn, dp, _)| !(dn == node_id && dp == port_name));
            if d.deferred_outs.len() != before_len {
                removed_deferred = true;
            }
        }
        if removed_deferred {
            self.bump_drafts();
            return GraphEditOutcome::DraftUpdated {
                summary: format!("cleared queued wire into {node_id}.{port_name}"),
                select: Some(node_id.to_owned()),
            };
        }

        if node_id.starts_with("out:") {
            return GraphEditOutcome::Rejected(
                "drag another output port onto this output to switch display".to_owned(),
            );
        }
        if is_placed_subgraph_node(node_id) {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` belongs to a placed subgraph; edit its subgraph `.esn`"
            ));
        }
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }

        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };

        // Guard against leaving a required Kernel input unbound in `.esn`, which
        // lowers syntactically but halts `evaluate()` with `MissingInput` and
        // freezes the viewport! Unused/leaf nodes demote cleanly into a DraftNode
        // (preserving tuned params & position); nodes feeding downstream stay safe.
        if let Some(graph) = session.graph().cloned()
            && let Some(node) = graph.nodes.iter().find(|n| &*n.id.0 == node_id)
            && let Some(kv) = session.runtime().kernel(&node.kernel)
            && kv.manifest().inputs.iter().any(|p| p.name == port_name)
        {
            let feeds_live = graph.outputs.iter().any(|(_, src)| {
                matches!(src, Source::Node { node: sn, .. } if &*sn.0 == node_id)
            }) || graph.nodes.iter().any(|other| {
                &*other.id.0 != node_id
                    && other.inputs.values().any(|bind| match bind {
                        Binding::Now(Source::Node { node: sn, .. }) => &*sn.0 == node_id,
                        Binding::Previous {
                            source, initial, ..
                        } => {
                            matches!(source, Source::Node { node: sn, .. } if &*sn.0 == node_id)
                                || matches!(initial, Source::Node { node: sn, .. } if &*sn.0 == node_id)
                        }
                        _ => false,
                    })
            });

            let has_state_input = node
                .inputs
                .iter()
                .any(|(p, b)| p != port_name && matches!(b, Binding::Previous { .. }));
            let decl_src = inspect_node_decl_source(&before, node_id, &node.inputs);
            let is_inline = matches!(decl_src, Some(NodeDeclSource::InlineKernelBlock(_)));

            if feeds_live || has_state_input || is_inline {
                return GraphEditOutcome::Rejected(format!(
                    "`{node_id}.{port_name}` is required by its Kernel · drag a new wire onto it to replace, or Delete `{node_id}` to bypass"
                ));
            }

            let extra_members = match decl_src {
                Some(NodeDeclSource::StandardMembers(m)) => m,
                _ => Vec::new(),
            };
            let (wx, wy) = self
                .items
                .iter()
                .find(|it| it.id == node_id)
                .map(|it| (it.x, it.y))
                .unwrap_or((self.cam_x, self.cam_y));
            let m = kv.manifest();
            let mut in_ports = Vec::with_capacity(m.inputs.len());
            let mut in_norm_tys = Vec::with_capacity(m.inputs.len());
            for (idx, p) in m.inputs.iter().enumerate() {
                let (disp, norm) = format_manifest_port_type(&kv, true, idx);
                in_ports.push((p.name.clone(), disp));
                in_norm_tys.push(norm);
            }
            let mut out_ports = Vec::with_capacity(m.outputs.len());
            let mut out_norm_tys = Vec::with_capacity(m.outputs.len());
            for (idx, p) in m.outputs.iter().enumerate() {
                let (disp, norm) = format_manifest_port_type(&kv, false, idx);
                out_ports.push((p.name.clone(), disp));
                out_norm_tys.push(norm);
            }
            let params: Vec<(String, String, String)> = m
                .params
                .iter()
                .map(|p| (p.name.clone(), p.ty.to_string(), format!("{}", p.default)))
                .collect();
            let mut bound_inputs = BTreeMap::new();
            for (p, bind) in &node.inputs {
                if p == port_name {
                    continue;
                }
                if let Binding::Now(src) = bind {
                    let (src_node, src_port) = match src {
                        Source::Node { node: sn, port: sp } => (sn.to_string(), sp.clone()),
                        Source::External(ext) => (format!("in:{ext}"), ext.clone()),
                    };
                    bound_inputs.insert(
                        p.clone(),
                        DraftBinding {
                            src_node,
                            src_port,
                            src_expr: src.to_string(),
                            is_state: false,
                            init_expr: None,
                        },
                    );
                }
            }
            let kernel_id = node.kernel.to_string();
            let draft = DraftNode {
                id: node_id.to_owned(),
                is_graph: false,
                target_id: kernel_id.clone(),
                use_stmt: None,
                sub: super::layout::short_kernel_name(&kernel_id),
                doc: super::sync::extract_kernel_doc_summary(kv.source()),
                world_x: wx,
                world_y: wy,
                in_ports,
                in_norm_tys,
                out_ports,
                out_norm_tys,
                params,
                bound_inputs,
                extra_members,
                deferred_outs: Vec::new(),
            };
            use entelechy_session::scene_edit::{Edit, StatementKind, Target};
            let edits = vec![Edit {
                target: Target::Statement {
                    kind: StatementKind::Node,
                    name: node_id.to_owned(),
                },
                text: None,
            }];
            let summary = format!("detached {node_id}.{port_name} (staged as draft)");
            return match session.apply_scene_edits(&edits) {
                Ok(after) => {
                    self.push_undo(before, after.clone(), summary.clone());
                    self.record_committed_scene(session, after);
                    self.draft_nodes.retain(|d| d.id != node_id);
                    self.draft_nodes.push(draft);
                    self.bump_drafts();
                    self.select(Some(node_id.to_owned()));
                    self.layout_sig = 0;
                    self.cached_graph = None;
                    self.invalidate_caches();
                    GraphEditOutcome::Committed {
                        summary,
                        select: Some(node_id.to_owned()),
                    }
                }
                Err(err) => GraphEditOutcome::Rejected(err),
            };
        }

        use entelechy_session::scene_edit::{Edit, Target};
        let edits = vec![Edit {
            target: Target::Member {
                node: node_id.to_owned(),
                member: port_name.to_owned(),
            },
            text: None,
        }];
        let summary = format!("disconnected {node_id}.{port_name}");
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: Some(node_id.to_owned()),
                }
            }
            Err(_) => GraphEditOutcome::Rejected(format!(
                "`{node_id}.{port_name}` is required by its Kernel · drag a new source onto it to rewire, or Delete node to bypass"
            )),
        }
    }

    /// Disconnects a bound input port (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn disconnect_input(
        &mut self,
        _session: &mut Session,
        _node_id: &str,
        _port_name: &str,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Routes `(src_node, src_port)` directly to the scene's primary output
    /// (`out:result` or the first declared scene output) — Houdini Display Flag style.
    #[cfg(feature = "documents")]
    pub fn set_as_primary_output(
        &mut self,
        session: &mut Session,
        src_node: &str,
        src_port: &str,
    ) -> GraphEditOutcome {
        let Some(out_name) = session.graph().and_then(|g| {
            g.outputs
                .iter()
                .find(|(n, _)| n == "result")
                .or_else(|| g.primary_output())
                .map(|(n, _)| n.clone())
        }) else {
            return GraphEditOutcome::Rejected("scene declares no output".to_owned());
        };
        let out_id = format!("out:{out_name}");
        self.connect_ports(session, src_node, src_port, &out_id, &out_name)
    }

    /// Routes `(src_node, src_port)` directly to the scene's primary output
    /// (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn set_as_primary_output(
        &mut self,
        _session: &mut Session,
        _src_node: &str,
        _src_port: &str,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Places a new node from [`NodeSpawnSpec`] at `world_pos`, optionally
    /// auto-wiring it to `wire_ctx`. Promotes immediately into `.esn` when all
    /// required inputs are satisfied, or stages a live [`DraftNode`] on canvas.
    #[cfg(feature = "documents")]
    pub fn add_catalog_node(
        &mut self,
        session: &mut Session,
        spec: NodeSpawnSpec,
        world_pos: (f32, f32),
        wire_ctx: Option<WireSpawnContext>,
    ) -> GraphEditOutcome {
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }
        let base = base_node_ident(&spec);
        let id = alloc_unique_node_id(&base, session.graph(), &self.draft_nodes);
        let sub = spawn_subtitle(&spec);

        let mut bound_inputs = BTreeMap::new();
        let mut deferred_outs = Vec::new();

        if let Some(ctx) = wire_ctx {
            match ctx.anchor_dir {
                PortDirection::Output => {
                    // Connect upstream output into the first structurally compatible input of the new node.
                    let chosen_in = spec
                        .inputs
                        .iter()
                        .enumerate()
                        .find(|(i, _)| {
                            field_types_compatible(&ctx.anchor_norm_ty, &spec.in_norm_ty(*i))
                        })
                        .or_else(|| spec.inputs.first().map(|p| (0, p)))
                        .map(|(_, (name, _))| name.clone());
                    if let Some(in_port) = chosen_in {
                        bound_inputs.insert(
                            in_port,
                            DraftBinding {
                                src_node: ctx.anchor_node.clone(),
                                src_port: ctx.anchor_port.clone(),
                                src_expr: format_source_expr(&ctx.anchor_node, &ctx.anchor_port),
                                is_state: false,
                                init_expr: None,
                            },
                        );
                    }
                }
                PortDirection::Input => {
                    // Connect first structurally compatible output of the new node into the waiting target input.
                    let chosen_out = spec
                        .outputs
                        .iter()
                        .enumerate()
                        .find(|(i, _)| {
                            field_types_compatible(&spec.out_norm_ty(*i), &ctx.anchor_norm_ty)
                        })
                        .or_else(|| spec.outputs.iter().enumerate().next())
                        .map(|(_, (name, _))| name.clone());
                    if let Some(out_port) = chosen_out {
                        if let Some(dst_draft) = self
                            .draft_nodes
                            .iter_mut()
                            .find(|d| d.id == ctx.anchor_node)
                        {
                            dst_draft.bound_inputs.insert(
                                ctx.anchor_port.clone(),
                                DraftBinding {
                                    src_node: id.clone(),
                                    src_port: out_port.clone(),
                                    src_expr: format!("{id}.{out_port}"),
                                    is_state: false,
                                    init_expr: None,
                                },
                            );
                        } else {
                            deferred_outs.push((ctx.anchor_node, ctx.anchor_port, out_port));
                        }
                    }
                }
            }
        }

        // Auto-pre-loop temporal feedback inputs (`prev`) on newly spawned
        // stateful Kernels (e.g. `pixel.paint@1`, `pixel.trail@1`) so users only
        // wire external inputs (`bg`, `palette`, `tools`) and immediately get
        // working `<~` persistence without an extra hidden step.
        if !spec.is_graph {
            for (in_idx, (in_name, _)) in spec.inputs.iter().enumerate() {
                if bound_inputs.contains_key(in_name) || !is_conventional_feedback_input(in_name) {
                    continue;
                }
                let in_norm = spec.in_norm_ty(in_idx);
                if let Some(out_port) =
                    pick_feedback_output_port(&spec.outputs, &spec.out_norm_tys, &in_norm)
                {
                    bound_inputs.insert(
                        in_name.clone(),
                        DraftBinding {
                            src_node: id.clone(),
                            src_port: out_port.clone(),
                            src_expr: format!("{id}.{out_port}"),
                            is_state: true,
                            init_expr: None,
                        },
                    );
                }
            }
        }

        let mut extra_members = Vec::new();
        if let Some(dom) = spec.default_domain {
            extra_members.push(format!("domain = {dom};"));
        }
        let draft = DraftNode {
            id: id.clone(),
            is_graph: spec.is_graph,
            target_id: spec.id,
            use_stmt: spec.use_stmt,
            sub,
            doc: spec.doc.as_deref().and_then(super::sync::first_doc_line),
            world_x: world_pos.0,
            world_y: world_pos.1,
            in_ports: spec.inputs,
            in_norm_tys: spec.in_norm_tys,
            out_ports: spec.outputs,
            out_norm_tys: spec.out_norm_tys,
            params: spec.params,
            bound_inputs,
            extra_members,
            deferred_outs,
        };
        self.draft_nodes.push(draft);
        self.bump_drafts();

        if let Some(outcome) = self.try_promote_ready_drafts(session) {
            return outcome;
        }

        let remaining = self
            .draft_node(&id)
            .map(|d| d.in_ports.len().saturating_sub(d.bound_inputs.len()))
            .unwrap_or(0);
        self.select(Some(id.clone()));
        GraphEditOutcome::DraftUpdated {
            summary: if remaining > 0 {
                format!("draft {id} · connect {remaining} input(s) to activate")
            } else {
                format!("draft {id} · connect upstream draft to activate")
            },
            select: Some(id),
        }
    }

    /// Places a new node from [`NodeSpawnSpec`] on the canvas
    /// (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn add_catalog_node(
        &mut self,
        _session: &mut Session,
        _spec: NodeSpawnSpec,
        _world_pos: (f32, f32),
        _wire_ctx: Option<WireSpawnContext>,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Attempts to promote any canvas draft node whose required inputs are all
    /// bound to committed sources, cascading downstream drafts in topological order.
    #[cfg(feature = "documents")]
    fn try_promote_ready_drafts(&mut self, session: &mut Session) -> Option<GraphEditOutcome> {
        let mut promoted: Vec<String> = Vec::new();
        let mut last_err: Option<String> = None;

        loop {
            let ready_idx = self
                .draft_nodes
                .iter()
                .position(|d| draft_is_ready(d, &self.draft_nodes))?;
            let draft = self.draft_nodes[ready_idx].clone();
            match self.commit_draft_node(session, &draft) {
                Ok(_) => {
                    self.draft_nodes.remove(ready_idx);
                    self.pending_drop_pos
                        .insert(draft.id.clone(), (draft.world_x, draft.world_y));
                    promoted.push(draft.id.clone());
                    self.bump_drafts();
                }
                Err(err) => {
                    last_err = Some(err);
                    break;
                }
            }
            if !self
                .draft_nodes
                .iter()
                .any(|d| draft_is_ready(d, &self.draft_nodes))
            {
                break;
            }
        }

        if let Some(last_id) = promoted.last().cloned() {
            let summary = if promoted.len() == 1 {
                format!("added node {last_id}")
            } else {
                format!(
                    "activated {} nodes ({})",
                    promoted.len(),
                    promoted.join(", ")
                )
            };
            self.select(Some(last_id.clone()));
            return Some(GraphEditOutcome::Committed {
                summary,
                select: Some(last_id),
            });
        }
        last_err.map(|e| GraphEditOutcome::DraftUpdated {
            summary: format!("draft kept: {}", compact_error(&e)),
            select: self.draft_nodes.last().map(|d| d.id.clone()),
        })
    }

    #[cfg(feature = "documents")]
    fn commit_draft_node(
        &mut self,
        session: &mut Session,
        draft: &DraftNode,
    ) -> Result<String, String> {
        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let before = session.scene_text().map_err(|e| e.to_string())?;
        let mut base_edits: Vec<Edit> = Vec::new();

        if !draft.is_graph
            && let Some(use_stmt) = &draft.use_stmt
            && let Some(use_path) = parse_use_path(use_stmt)
            && !scene_has_use(&before, &use_path)
        {
            base_edits.push(Edit {
                target: Target::Statement {
                    kind: StatementKind::Use,
                    name: use_path,
                },
                text: Some(use_stmt.clone()),
            });
        }

        let build_edits = |extra_domain_window: bool| -> Vec<Edit> {
            let mut edits = base_edits.clone();
            edits.push(Edit {
                target: Target::Statement {
                    kind: StatementKind::Node,
                    name: draft.id.clone(),
                },
                text: Some(format_draft_node_decl(draft, extra_domain_window)),
            });
            for (dst_node, dst_port, draft_out) in &draft.deferred_outs {
                let src_expr = format!("{}.{draft_out}", draft.id);
                if let Some(out_name) = dst_node.strip_prefix("out:") {
                    edits.push(Edit {
                        target: Target::Statement {
                            kind: StatementKind::Output,
                            name: out_name.to_owned(),
                        },
                        text: Some(format_output_stmt(&before, out_name, &src_expr)),
                    });
                } else if !self.draft_nodes.iter().any(|d| d.id == *dst_node) {
                    let esn_dst = dst_node.strip_prefix("grp:").unwrap_or(dst_node);
                    edits.push(Edit {
                        target: Target::Member {
                            node: esn_dst.to_owned(),
                            member: dst_port.clone(),
                        },
                        text: Some(format!("{dst_port} <- {src_expr};")),
                    });
                }
            }
            edits
        };

        let needs_domain_fallback = draft.in_ports.is_empty() && !draft.is_graph;
        let first_try = session.apply_scene_edits(&build_edits(false));
        let after = match first_try {
            Ok(text) => text,
            Err(first_err) if needs_domain_fallback => session
                .apply_scene_edits(&build_edits(true))
                .map_err(|_| first_err)?,
            Err(err) => return Err(err),
        };
        let summary = format!("added node {}", draft.id);
        self.push_undo(before, after.clone(), summary);
        self.record_committed_scene(session, after.clone());
        Ok(after)
    }

    /// Deletes a draft node or a committed top-level `.esn` node. When a
    /// committed node still feeds downstream consumers, automatically attempts
    /// a Houdini/Pixel-Composer style bypass splice before deleting it.
    #[cfg(feature = "documents")]
    pub fn delete_node(&mut self, session: &mut Session, node_id: &str) -> GraphEditOutcome {
        // 1. Draft node: remove directly from canvas without touching `.esn`.
        if let Some(pos) = self.draft_nodes.iter().position(|d| d.id == node_id) {
            self.draft_nodes.remove(pos);
            for d in &mut self.draft_nodes {
                d.bound_inputs.retain(|_, b| b.src_node != node_id);
                d.deferred_outs.retain(|(dn, _, _)| dn != node_id);
            }
            if self.selected.as_deref() == Some(node_id) {
                self.selected = None;
            }
            self.bump_drafts();
            return GraphEditOutcome::DraftUpdated {
                summary: format!("deleted draft {node_id}"),
                select: None,
            };
        }

        if node_id.starts_with("in:") {
            return GraphEditOutcome::Rejected(
                "external scene inputs cannot be deleted from canvas".to_owned(),
            );
        }
        if node_id.starts_with("out:") {
            return GraphEditOutcome::Rejected(
                "scene outputs cannot be deleted from canvas".to_owned(),
            );
        }
        if node_id.starts_with("grp:") {
            return GraphEditOutcome::Rejected(
                "double-click subgraph to expand before editing nodes".to_owned(),
            );
        }
        if is_placed_subgraph_node(node_id) {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` is inside a placed subgraph; edit its subgraph `.esn`"
            ));
        }
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }

        let Some(graph) = session.graph().cloned() else {
            return GraphEditOutcome::Rejected("no graph loaded".to_owned());
        };
        let Some(target_node) = graph.nodes.iter().find(|n| &*n.id.0 == node_id) else {
            return GraphEditOutcome::Rejected(format!("node `{node_id}` not found"));
        };

        // Gather candidate upstream bypass sources on `target_node` (direct `<-` inputs).
        let upstream_sources: Vec<(String, String)> = target_node
            .inputs
            .values()
            .filter_map(|bind| match bind {
                Binding::Now(src) => Some((src.to_string(), resolve_source_type(session, src))),
                Binding::Previous { .. } => None,
            })
            .collect();

        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let mut edits: Vec<Edit> = Vec::new();
        let mut blocked_consumers: Vec<String> = Vec::new();
        let mut bypassed = false;

        // Check downstream node inputs referencing `node_id`.
        for consumer in &graph.nodes {
            let cid = consumer.id.to_string();
            if cid == node_id {
                continue;
            }
            for (port, bind) in &consumer.inputs {
                match bind {
                    Binding::Now(Source::Node {
                        node,
                        port: src_port,
                    }) if &*node.0 == node_id => {
                        let expected_ty = resolve_source_type(
                            session,
                            &Source::Node {
                                node: node.clone(),
                                port: src_port.clone(),
                            },
                        );
                        if !is_placed_subgraph_node(&cid)
                            && let Some((bypass_expr, _)) = upstream_sources
                                .iter()
                                .find(|(_, sty)| field_types_compatible(sty, &expected_ty))
                        {
                            edits.push(Edit {
                                target: Target::Member {
                                    node: cid.clone(),
                                    member: port.clone(),
                                },
                                text: Some(format!("{port} <- {bypass_expr};")),
                            });
                            bypassed = true;
                        } else {
                            blocked_consumers.push(format!("{cid}.{port}"));
                        }
                    }
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        let hits_src =
                            matches!(source, Source::Node { node, .. } if &*node.0 == node_id);
                        let hits_init =
                            matches!(initial, Source::Node { node, .. } if &*node.0 == node_id);
                        if hits_src || hits_init {
                            blocked_consumers.push(format!("{cid}.{port} (<~)"));
                        }
                    }
                    _ => {}
                }
            }
        }

        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };

        // Check scene outputs referencing `node_id`.
        for (out_name, src) in &graph.outputs {
            if let Source::Node { node, port } = src
                && &*node.0 == node_id
            {
                let expected_ty = resolve_source_type(
                    session,
                    &Source::Node {
                        node: node.clone(),
                        port: port.clone(),
                    },
                );
                if let Some((bypass_expr, _)) = upstream_sources
                    .iter()
                    .find(|(_, sty)| field_types_compatible(sty, &expected_ty))
                {
                    edits.push(Edit {
                        target: Target::Statement {
                            kind: StatementKind::Output,
                            name: out_name.clone(),
                        },
                        text: Some(format_output_stmt(&before, out_name, bypass_expr)),
                    });
                    bypassed = true;
                } else {
                    blocked_consumers.push(format!("output {out_name}"));
                }
            }
        }

        if !blocked_consumers.is_empty() {
            return GraphEditOutcome::Rejected(format!(
                "cannot delete `{node_id}`: still feeds {}",
                blocked_consumers.join(", ")
            ));
        }

        edits.push(Edit {
            target: Target::Statement {
                kind: StatementKind::Node,
                name: node_id.to_owned(),
            },
            text: None,
        });

        let summary = if bypassed {
            format!("bypassed & deleted {node_id}")
        } else {
            format!("deleted {node_id}")
        };
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                if self.selected.as_deref() == Some(node_id) {
                    self.selected = None;
                }
                self.node_offsets.retain(|(_, id), _| id != node_id);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: None,
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Deletes a draft node or committed node (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn delete_node(&mut self, _session: &mut Session, _node_id: &str) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Undoes the most recent graph topology edit recorded by Studio
    /// (including external/AI protocol `compose` edits captured since baseline).
    #[cfg(feature = "documents")]
    pub fn undo(&mut self, session: &mut Session) -> GraphEditOutcome {
        self.observe_scene_changes(session);
        let Some(entry) = self.undo_stack.pop() else {
            return GraphEditOutcome::Rejected("nothing to undo".to_owned());
        };
        match session.apply_scene_text(&entry.before) {
            Ok(_) => {
                let msg = format!("undo: {}", entry.summary);
                let restored = entry.before.clone();
                self.redo_stack.push(entry);
                self.record_committed_scene(session, restored);
                self.prune_stale_draft_refs(session);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary: msg,
                    select: None,
                }
            }
            Err(err) => {
                self.undo_stack.push(entry);
                GraphEditOutcome::Rejected(err)
            }
        }
    }

    /// Undoes the most recent graph edit (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn undo(&mut self, _session: &mut Session) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("undo requires a document-backed build".to_owned())
    }

    /// Redoes the most recently undone graph topology edit.
    #[cfg(feature = "documents")]
    pub fn redo(&mut self, session: &mut Session) -> GraphEditOutcome {
        let Some(entry) = self.redo_stack.pop() else {
            return GraphEditOutcome::Rejected("nothing to redo".to_owned());
        };
        match session.apply_scene_text(&entry.after) {
            Ok(_) => {
                let msg = format!("redo: {}", entry.summary);
                let restored = entry.after.clone();
                self.undo_stack.push(entry);
                self.record_committed_scene(session, restored);
                self.prune_stale_draft_refs(session);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary: msg,
                    select: None,
                }
            }
            Err(err) => {
                self.redo_stack.push(entry);
                GraphEditOutcome::Rejected(err)
            }
        }
    }

    /// Drops any draft input bindings or deferred outputs whose peer node no
    /// longer exists in the live scene graph or canvas draft list (e.g. after
    /// Undo/Redo removes a node).
    #[cfg(feature = "documents")]
    fn prune_stale_draft_refs(&mut self, session: &Session) {
        if self.draft_nodes.is_empty() {
            return;
        }
        let mut live_ids: BTreeSet<String> =
            self.draft_nodes.iter().map(|d| d.id.clone()).collect();
        if let Some(g) = session.graph() {
            for ext in &g.externals {
                live_ids.insert(format!("in:{ext}"));
            }
            for n in &g.nodes {
                live_ids.insert(n.id.to_string());
            }
            for (out_name, _) in &g.outputs {
                live_ids.insert(format!("out:{out_name}"));
            }
        }
        let mut changed = false;
        for d in &mut self.draft_nodes {
            let before_in = d.bound_inputs.len();
            d.bound_inputs.retain(|_, b| live_ids.contains(&b.src_node));
            let before_out = d.deferred_outs.len();
            d.deferred_outs.retain(|(dst, _, _)| live_ids.contains(dst));
            if d.bound_inputs.len() != before_in || d.deferred_outs.len() != before_out {
                changed = true;
            }
        }
        if changed {
            self.draft_rev = self.draft_rev.wrapping_add(1);
        }
    }

    /// Writes a node-local literal parameter value directly into `node <node_id>`
    /// in `.esn` and records a single atomic Undo entry.
    #[cfg(feature = "documents")]
    pub fn set_node_literal_param(
        &mut self,
        session: &mut Session,
        node_id: &str,
        param_name: &str,
        value: entelechy_kernel::Value,
    ) -> GraphEditOutcome {
        if is_placed_subgraph_node(node_id) {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` belongs to a placed subgraph; edit its subgraph `.esn`"
            ));
        }
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }
        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };
        let lit = entelechy_session::scene_literal_text(&value);
        use entelechy_session::scene_edit::{Edit, Target};
        let edits = vec![Edit {
            target: Target::Member {
                node: node_id.to_owned(),
                member: param_name.to_owned(),
            },
            text: Some(format!("{param_name} = {lit};")),
        }];
        let summary = format!("{node_id}.{param_name} = {lit}");
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: Some(node_id.to_owned()),
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Writes a node-local literal parameter value (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn set_node_literal_param(
        &mut self,
        _session: &mut Session,
        _node_id: &str,
        _param_name: &str,
        _value: entelechy_kernel::Value,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Removes an explicit node-local parameter override from `.esn`, restoring
    /// the Kernel manifest's declared default value.
    #[cfg(feature = "documents")]
    pub fn reset_node_literal_param(
        &mut self,
        session: &mut Session,
        node_id: &str,
        param_name: &str,
    ) -> GraphEditOutcome {
        if is_placed_subgraph_node(node_id) {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` belongs to a placed subgraph; edit its subgraph `.esn`"
            ));
        }
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }
        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };

        use entelechy_session::scene_edit::{Edit, Target};
        let edits = vec![Edit {
            target: Target::Member {
                node: node_id.to_owned(),
                member: param_name.to_owned(),
            },
            text: None,
        }];
        let summary = format!("reset {node_id}.{param_name} to default");
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: Some(node_id.to_owned()),
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Removes a node-local parameter override (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn reset_node_literal_param(
        &mut self,
        _session: &mut Session,
        _node_id: &str,
        _param_name: &str,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Promotes a node-local Kernel parameter to a live top-level scene
    /// `param <name>: <ty> = <val>;` and binds `<param_name> = <name>;` on the
    /// node in one atomic `.esn` transaction (enabling zero-recompile 60 FPS scrubbing).
    #[cfg(feature = "documents")]
    pub fn promote_node_param(
        &mut self,
        session: &mut Session,
        node_id: &str,
        param_name: &str,
        ty: &str,
        value: entelechy_kernel::Value,
    ) -> GraphEditOutcome {
        if is_placed_subgraph_node(node_id) {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` belongs to a placed subgraph; edit its subgraph `.esn`"
            ));
        }
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }
        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };
        let gp_name = alloc_unique_param_name(node_id, param_name, session.graph());
        let lit = entelechy_session::scene_literal_text(&value);
        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let edits = vec![
            Edit {
                target: Target::Statement {
                    kind: StatementKind::Param,
                    name: gp_name.clone(),
                },
                text: Some(format!("param {gp_name}: {ty} = {lit};")),
            },
            Edit {
                target: Target::Member {
                    node: node_id.to_owned(),
                    member: param_name.to_owned(),
                },
                text: Some(format!("{param_name} = {gp_name};")),
            },
        ];
        let summary = format!("promoted {node_id}.{param_name} -> param {gp_name}");
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: Some(node_id.to_owned()),
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Promotes a node-local Kernel parameter to a scene param (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn promote_node_param(
        &mut self,
        _session: &mut Session,
        _node_id: &str,
        _param_name: &str,
        _ty: &str,
        _value: entelechy_kernel::Value,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Redoes the most recently undone graph edit (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn redo(&mut self, _session: &mut Session) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("redo requires a document-backed build".to_owned())
    }

    #[cfg(feature = "documents")]
    fn find_port_type(
        &self,
        node_id: &str,
        port_name: &str,
        direction: PortDirection,
    ) -> Option<String> {
        let item = self.items.iter().find(|it| it.id == node_id)?;
        let ports = match direction {
            PortDirection::Input => &item.in_ports,
            PortDirection::Output => &item.out_ports,
        };
        ports
            .iter()
            .find(|p| p.name == port_name)
            .map(|p| p.ty.clone())
    }

    #[cfg(feature = "documents")]
    fn find_port_norm_type(
        &self,
        node_id: &str,
        port_name: &str,
        direction: PortDirection,
    ) -> Option<String> {
        let item = self.items.iter().find(|it| it.id == node_id)?;
        let ports = match direction {
            PortDirection::Input => &item.in_ports,
            PortDirection::Output => &item.out_ports,
        };
        ports
            .iter()
            .find(|p| p.name == port_name)
            .map(|p| p.norm_ty.clone())
    }

    /// Suggests a `(from_out_port, to_in_port)` self-feedback loop on `node_id`
    /// when a live or draft node has a non-state input port alongside a
    /// structurally compatible output port (for 1-click context menu and `TOOL`
    /// pane self-feedback activation).
    pub fn suggest_self_loop_ports(
        &self,
        node_id: &str,
        prefer_in_port: Option<&str>,
    ) -> Option<(String, String)> {
        let item = self.items.iter().find(|it| it.id == node_id)?;
        if !matches!(item.kind, GraphNodeKind::Node | GraphNodeKind::Draft)
            || is_placed_subgraph_node_any(node_id)
        {
            return None;
        }
        let target_in = if let Some(pname) = prefer_in_port {
            item.in_ports.iter().find(|p| {
                p.name == pname && !p.is_state && (item.kind == GraphNodeKind::Draft || p.bound)
            })
        } else {
            item.in_ports.iter().find(|p| {
                !p.is_state
                    && (item.kind == GraphNodeKind::Draft || p.bound)
                    && is_conventional_feedback_input(&p.name)
            })
        }?;
        let out_pairs: Vec<(String, String)> = item
            .out_ports
            .iter()
            .map(|p| (p.name.clone(), p.ty.clone()))
            .collect();
        let out_norms: Vec<String> = item.out_ports.iter().map(|p| p.norm_ty.clone()).collect();
        let out_port = pick_feedback_output_port(&out_pairs, &out_norms, &target_in.norm_ty)?;
        Some((out_port, target_in.name.clone()))
    }

    /// Returns a primary output port name on `node_id` if one is known.
    pub fn primary_output_port(&self, node_id: &str) -> Option<String> {
        let item = self.items.iter().find(|it| it.id == node_id)?;
        if item.kind == GraphNodeKind::Output || item.kind == GraphNodeKind::Subgraph {
            return None;
        }
        item.out_ports.first().map(|p| p.name.clone())
    }

    /// Finds the nearest compatible wire under dragged node `node_id` for
    /// drop-on-wire auto-splice across all 4 layout modes (`Nebula`, `Ring`, `Flow`, `Seed`).
    pub(super) fn find_splice_candidate(&self, node_id: &str) -> Option<GraphEdgeHit> {
        let item = self.items.iter().find(|it| it.id == node_id)?;
        if !matches!(item.kind, GraphNodeKind::Node | GraphNodeKind::Draft)
            || is_placed_subgraph_node_any(node_id)
        {
            return None;
        }
        if item.in_ports.is_empty() || item.out_ports.is_empty() {
            return None;
        }
        let (_, _, vw, vh) = self.viewport;
        if vw == 0 || vh == 0 {
            return None;
        }
        let s = self.static_cache.scale.max(1) as f32;
        let eff = (self.zoom * s).max(super::MIN_EFF_SCALE);
        let cx = vw as f32 * 0.5 + (item.x + item.w * 0.5 - self.cam_x) * eff;
        let cy = vh as f32 * 0.5 + (item.y + item.h * 0.5 - self.cam_y) * eff;
        let max_r = (24.0 * s).max((item.h * eff) * 0.65);
        let max_d2 = max_r * max_r;

        let mut best: Option<(f32, &GraphEdgeHit)> = None;
        for edge in &self.static_cache.local_edge_hits {
            if edge.is_state
                || edge.is_draft
                || edge.from_node == node_id
                || edge.to_node == node_id
                || is_placed_subgraph_node_any(&edge.to_node)
                || cx < edge.aabb[0] - max_r
                || cx > edge.aabb[2] + max_r
                || cy < edge.aabb[1] - max_r
                || cy > edge.aabb[3] + max_r
            {
                continue;
            }
            let edge_norm_ty = self
                .items
                .iter()
                .find(|it| it.id == edge.from_node)
                .and_then(|it| it.out_ports.iter().find(|p| p.name == edge.from_port))
                .map(|p| p.norm_ty.as_str())
                .unwrap_or("*");
            let has_in = item
                .in_ports
                .iter()
                .any(|p| field_types_compatible(edge_norm_ty, &p.norm_ty));
            let has_out = item
                .out_ports
                .iter()
                .any(|p| field_types_compatible(&p.norm_ty, edge_norm_ty));
            if !has_in || !has_out {
                continue;
            }
            let mut min_d2 = f32::INFINITY;
            for win in edge.pts.windows(2) {
                let d2 = point_to_segment_dist2(cx, cy, win[0], win[1]);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            if min_d2 <= max_d2 && best.is_none_or(|(bd, _)| min_d2 < bd) {
                best = Some((min_d2, edge));
            }
        }
        best.map(|(_, e)| e.clone())
    }

    /// Inserts `node_id` (live or draft) directly into the middle of `edge`,
    /// rewiring `edge.from -> node_id -> edge.to` in one atomic transaction.
    #[cfg(feature = "documents")]
    pub fn splice_node_onto_edge(
        &mut self,
        session: &mut Session,
        node_id: &str,
        edge: &GraphEdgeHit,
    ) -> GraphEditOutcome {
        let Some(item) = self.items.iter().find(|it| it.id == node_id).cloned() else {
            return GraphEditOutcome::Rejected(format!("node `{node_id}` not found"));
        };
        let edge_ty = self
            .find_port_type(&edge.from_node, &edge.from_port, PortDirection::Output)
            .unwrap_or_else(|| "*".to_owned());
        let edge_norm_ty = self
            .find_port_norm_type(&edge.from_node, &edge.from_port, PortDirection::Output)
            .unwrap_or_else(|| "*".to_owned());
        let Some(in_port) = item
            .in_ports
            .iter()
            .find(|p| field_types_compatible(&edge_norm_ty, &p.norm_ty))
            .map(|p| p.name.clone())
        else {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` has no input port compatible with {edge_ty}"
            ));
        };
        let Some(out_port) = item
            .out_ports
            .iter()
            .find(|p| field_types_compatible(&p.norm_ty, &edge_norm_ty))
            .map(|p| p.name.clone())
        else {
            return GraphEditOutcome::Rejected(format!(
                "`{node_id}` has no output port compatible with {edge_ty}"
            ));
        };

        let upstream_expr = format_source_expr(&edge.from_node, &edge.from_port);

        // Draft node dropped onto a live wire: bind input + queue downstream splice + auto-promote.
        if let Some(draft) = self.draft_nodes.iter_mut().find(|d| d.id == node_id) {
            draft.bound_inputs.insert(
                in_port.clone(),
                DraftBinding {
                    src_node: edge.from_node.clone(),
                    src_port: edge.from_port.clone(),
                    src_expr: upstream_expr,
                    is_state: false,
                    init_expr: None,
                },
            );
            draft
                .deferred_outs
                .retain(|(dn, dp, _)| !(dn == &edge.to_node && dp == &edge.to_port));
            draft.deferred_outs.push((
                edge.to_node.clone(),
                edge.to_port.clone(),
                out_port.clone(),
            ));
            self.bump_drafts();
            if let Some(outcome) = self.try_promote_ready_drafts(session) {
                return outcome;
            }
            return GraphEditOutcome::DraftUpdated {
                summary: format!(
                    "queued splice {node_id} into {} -> {} (wire remaining inputs)",
                    edge.from_node, edge.to_node
                ),
                select: Some(node_id.to_owned()),
            };
        }

        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }
        if is_placed_subgraph_node(node_id) || is_placed_subgraph_node(&edge.to_node) {
            return GraphEditOutcome::Rejected(
                "cannot splice inside a placed subgraph; edit its `.esn` directly".to_owned(),
            );
        }
        if let Some(graph) = session.graph()
            && !edge.from_node.starts_with("in:")
            && !edge.from_node.starts_with("grp:")
            && !node_id.starts_with("grp:")
            && would_create_cycle(graph, &edge.from_node, node_id)
        {
            return GraphEditOutcome::Rejected(format!(
                "splicing `{node_id}` here would form a cycle"
            ));
        }

        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };
        let esn_self = node_id.strip_prefix("grp:").unwrap_or(node_id);
        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let mut edits = vec![Edit {
            target: Target::Member {
                node: esn_self.to_owned(),
                member: in_port.clone(),
            },
            text: Some(format!("{in_port} <- {upstream_expr};")),
        }];
        let node_out_expr = format!("{esn_self}.{out_port}");
        if let Some(out_name) = edge.to_node.strip_prefix("out:") {
            edits.push(Edit {
                target: Target::Statement {
                    kind: StatementKind::Output,
                    name: out_name.to_owned(),
                },
                text: Some(format_output_stmt(&before, out_name, &node_out_expr)),
            });
        } else {
            let esn_to = edge.to_node.strip_prefix("grp:").unwrap_or(&edge.to_node);
            edits.push(Edit {
                target: Target::Member {
                    node: esn_to.to_owned(),
                    member: edge.to_port.clone(),
                },
                text: Some(format!("{} <- {node_out_expr};", edge.to_port)),
            });
        }
        let summary = format!(
            "spliced {node_id} into {} -> {}",
            edge.from_node, edge.to_node
        );
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                self.select(Some(node_id.to_owned()));
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: Some(node_id.to_owned()),
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Inserts `node_id` directly into the middle of `edge`
    /// (unavailable without the `documents` feature).
    #[cfg(not(feature = "documents"))]
    pub fn splice_node_onto_edge(
        &mut self,
        _session: &mut Session,
        _node_id: &str,
        _edge: &GraphEdgeHit,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Deletes every currently selected node (`Delete` / `Backspace`):
    /// single selection uses full auto-bypass delete; multi-selection removes
    /// drafts and commits a single atomic batch delete for selected live nodes.
    #[cfg(feature = "documents")]
    pub fn delete_selected(&mut self, session: &mut Session) -> GraphEditOutcome {
        let targets: Vec<String> = if !self.selected_set.is_empty() {
            self.selected_set.iter().cloned().collect()
        } else if let Some(sel) = &self.selected {
            vec![sel.clone()]
        } else {
            return GraphEditOutcome::Rejected("no node selected".to_owned());
        };
        if targets.len() == 1 {
            return self.delete_node(session, &targets[0]);
        }

        let target_set: BTreeSet<String> = targets.iter().cloned().collect();
        let mut removed_drafts = 0usize;
        let before_drafts = self.draft_nodes.len();
        self.draft_nodes.retain(|d| !target_set.contains(&d.id));
        removed_drafts += before_drafts - self.draft_nodes.len();
        if removed_drafts > 0 {
            for d in &mut self.draft_nodes {
                d.bound_inputs
                    .retain(|_, b| !target_set.contains(&b.src_node));
                d.deferred_outs
                    .retain(|(dn, _, _)| !target_set.contains(dn));
            }
            self.bump_drafts();
        }

        let live_targets: Vec<String> = targets
            .iter()
            .filter(|id| {
                !id.starts_with("in:")
                    && !id.starts_with("out:")
                    && !id.starts_with("grp:")
                    && !is_placed_subgraph_node(id)
                    && session
                        .graph()
                        .is_some_and(|g| g.nodes.iter().any(|n| &*n.id.0 == id.as_str()))
            })
            .cloned()
            .collect();

        if live_targets.is_empty() {
            self.select(None);
            return if removed_drafts > 0 {
                GraphEditOutcome::DraftUpdated {
                    summary: format!("deleted {removed_drafts} draft node(s)"),
                    select: None,
                }
            } else {
                GraphEditOutcome::Rejected("selected items cannot be deleted".to_owned())
            };
        }

        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }

        let Some(graph) = session.graph().cloned() else {
            return GraphEditOutcome::Rejected("no graph loaded".to_owned());
        };
        let live_set: BTreeSet<&str> = live_targets.iter().map(String::as_str).collect();
        let mut blocked: Vec<String> = Vec::new();
        for consumer in &graph.nodes {
            let cid = consumer.id.to_string();
            if live_set.contains(cid.as_str()) {
                continue;
            }
            for (port, bind) in &consumer.inputs {
                let hits = match bind {
                    Binding::Now(Source::Node { node, .. }) => live_set.contains(&*node.0),
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        matches!(source, Source::Node { node, .. } if live_set.contains(&*node.0))
                            || matches!(initial, Source::Node { node, .. } if live_set.contains(&*node.0))
                    }
                    _ => false,
                };
                if hits {
                    blocked.push(format!("{cid}.{port}"));
                }
            }
        }
        for (out_name, src) in &graph.outputs {
            if let Source::Node { node, .. } = src
                && live_set.contains(&*node.0)
            {
                blocked.push(format!("output {out_name}"));
            }
        }
        if !blocked.is_empty() {
            return GraphEditOutcome::Rejected(format!(
                "cannot batch-delete: still feeds {}",
                blocked.into_iter().take(4).collect::<Vec<_>>().join(", ")
            ));
        }

        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        let edits: Vec<Edit> = live_targets
            .iter()
            .map(|id| Edit {
                target: Target::Statement {
                    kind: StatementKind::Node,
                    name: id.clone(),
                },
                text: None,
            })
            .collect();
        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };
        let total = live_targets.len() + removed_drafts;
        let summary = format!("deleted {total} node(s)");
        match session.apply_scene_edits(&edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                self.node_offsets
                    .retain(|(_, id), _| !target_set.contains(id));
                self.select(None);
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: None,
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Deletes every currently selected node (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn delete_selected(&mut self, _session: &mut Session) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("graph editing requires a document-backed build".to_owned())
    }

    /// Copies all currently selected nodes (live & draft) into the canvas clipboard.
    #[cfg(feature = "documents")]
    pub fn copy_selected(&mut self, session: &Session) -> GraphEditOutcome {
        let selected_ids: BTreeSet<String> = if !self.selected_set.is_empty() {
            self.selected_set.clone()
        } else if let Some(s) = &self.selected {
            BTreeSet::from([s.clone()])
        } else {
            BTreeSet::new()
        };
        if selected_ids.is_empty() {
            return GraphEditOutcome::Rejected("select one or more nodes to copy".to_owned());
        }

        let scene_text = session.scene_text().ok();
        let mut copied = Vec::new();
        for id in &selected_ids {
            if let Some(draft) = self.draft_nodes.iter().find(|d| &d.id == id) {
                let inputs = draft
                    .bound_inputs
                    .iter()
                    .map(|(port, bind)| {
                        let internal = selected_ids
                            .contains(&bind.src_node)
                            .then(|| (bind.src_node.clone(), bind.src_port.clone()));
                        ClipboardBinding::Now {
                            port: port.clone(),
                            raw_expr: bind.src_expr.clone(),
                            internal,
                        }
                    })
                    .collect();
                copied.push(ClipboardNode {
                    orig_id: draft.id.clone(),
                    is_draft: true,
                    is_graph: draft.is_graph,
                    target_id: draft.target_id.clone(),
                    use_stmt: draft.use_stmt.clone(),
                    sub: draft.sub.clone(),
                    doc: draft.doc.clone(),
                    world_x: draft.world_x,
                    world_y: draft.world_y,
                    in_ports: draft.in_ports.clone(),
                    in_norm_tys: draft.in_norm_tys.clone(),
                    out_ports: draft.out_ports.clone(),
                    out_norm_tys: draft.out_norm_tys.clone(),
                    params: draft.params.clone(),
                    inputs,
                    extra_members: draft.extra_members.clone(),
                    inline_kernel_block: None,
                });
                continue;
            }
            if id.starts_with("in:")
                || id.starts_with("out:")
                || id.starts_with("grp:")
                || is_placed_subgraph_node(id)
            {
                continue;
            }
            let Some(node) = session
                .graph()
                .and_then(|g| g.nodes.iter().find(|n| &*n.id.0 == id.as_str()))
            else {
                continue;
            };
            let (wx, wy) = self
                .items
                .iter()
                .find(|it| &it.id == id)
                .map(|it| (it.x, it.y))
                .unwrap_or((self.cam_x, self.cam_y));
            let internal_ref = |src: &Source| -> Option<(String, String)> {
                match src {
                    Source::Node { node: sn, port: sp } if selected_ids.contains(&*sn.0) => {
                        Some((sn.to_string(), sp.clone()))
                    }
                    _ => None,
                }
            };
            let inputs = node
                .inputs
                .iter()
                .map(|(port, bind)| match bind {
                    Binding::Now(src) => ClipboardBinding::Now {
                        port: port.clone(),
                        raw_expr: src.to_string(),
                        internal: internal_ref(src),
                    },
                    Binding::Previous {
                        source,
                        initial,
                        migration,
                    } => ClipboardBinding::Previous {
                        port: port.clone(),
                        src_expr: source.to_string(),
                        src_internal: internal_ref(source),
                        init_expr: initial.to_string(),
                        init_internal: internal_ref(initial),
                        migration: migration.as_ref().map(|k| k.to_string()),
                    },
                })
                .collect();
            let (inline_kernel_block, extra_members) = match scene_text
                .as_deref()
                .and_then(|t| inspect_node_decl_source(t, id, &node.inputs))
            {
                Some(NodeDeclSource::InlineKernelBlock(block)) => (Some(block), Vec::new()),
                Some(NodeDeclSource::StandardMembers(members)) => (None, members),
                None => (None, Vec::new()),
            };
            copied.push(ClipboardNode {
                orig_id: id.clone(),
                is_draft: false,
                is_graph: false,
                target_id: node.kernel.to_string(),
                use_stmt: None,
                sub: super::layout::short_kernel_name(&node.kernel.to_string()),
                doc: None,
                world_x: wx,
                world_y: wy,
                in_ports: Vec::new(),
                in_norm_tys: Vec::new(),
                out_ports: Vec::new(),
                out_norm_tys: Vec::new(),
                params: Vec::new(),
                inputs,
                extra_members,
                inline_kernel_block,
            });
        }

        if copied.is_empty() {
            return GraphEditOutcome::Rejected(
                "only top-level compute or draft nodes can be copied".to_owned(),
            );
        }
        let n = copied.len();
        self.node_clipboard = copied;
        GraphEditOutcome::DraftUpdated {
            summary: format!("copied {n} node(s)"),
            select: None,
        }
    }

    /// Copies selected nodes (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn copy_selected(&mut self, _session: &Session) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("copy requires a document-backed build".to_owned())
    }

    /// Pastes nodes from the canvas clipboard with unique allocated IDs,
    /// remapped internal wires, and preserved parameters/domains.
    #[cfg(feature = "documents")]
    pub fn paste_clipboard(
        &mut self,
        session: &mut Session,
        target_center: Option<(f32, f32)>,
    ) -> GraphEditOutcome {
        if self.node_clipboard.is_empty() {
            return GraphEditOutcome::Rejected("node clipboard is empty (Ctrl+C first)".to_owned());
        }
        if !session.scene_is_writable() {
            return GraphEditOutcome::Rejected(if session.capsule_trust().is_some() {
                "read-only capsule · click [fork] or run :fork to edit graph".to_owned()
            } else {
                "session has no editable scene document".to_owned()
            });
        }

        let clip = self.node_clipboard.clone();
        let mean_x = clip.iter().map(|c| c.world_x).sum::<f32>() / clip.len() as f32;
        let mean_y = clip.iter().map(|c| c.world_y).sum::<f32>() / clip.len() as f32;
        let (dx, dy) = match target_center {
            Some((tx, ty)) => (tx - mean_x, ty - mean_y),
            None => (34.0, 26.0),
        };

        // Pre-allocate unique new IDs for every copied node so internal wires remap cleanly.
        let mut id_map: BTreeMap<String, String> = BTreeMap::new();
        let mut synthetic_drafts = self.draft_nodes.clone();
        for c in &clip {
            let new_id = alloc_unique_node_id(&c.orig_id, session.graph(), &synthetic_drafts);
            synthetic_drafts.push(DraftNode {
                id: new_id.clone(),
                is_graph: c.is_graph,
                target_id: c.target_id.clone(),
                use_stmt: c.use_stmt.clone(),
                sub: c.sub.clone(),
                doc: c.doc.clone(),
                world_x: 0.0,
                world_y: 0.0,
                in_ports: Vec::new(),
                in_norm_tys: Vec::new(),
                out_ports: Vec::new(),
                out_norm_tys: Vec::new(),
                params: Vec::new(),
                bound_inputs: BTreeMap::new(),
                extra_members: Vec::new(),
                deferred_outs: Vec::new(),
            });
            id_map.insert(c.orig_id.clone(), new_id);
        }

        let mut new_drafts = Vec::new();
        let mut new_live_edits = Vec::new();
        let mut new_live_positions = Vec::new();
        let mut new_ids = Vec::new();

        use entelechy_session::scene_edit::{Edit, StatementKind, Target};
        for c in &clip {
            let new_id = id_map[&c.orig_id].clone();
            let nx = c.world_x + dx;
            let ny = c.world_y + dy;
            new_ids.push(new_id.clone());

            if c.is_draft {
                let mut bound_inputs = BTreeMap::new();
                for binding in &c.inputs {
                    if let ClipboardBinding::Now {
                        port,
                        raw_expr,
                        internal,
                    } = binding
                    {
                        let (src_node, src_port, src_expr) = match internal {
                            Some((orig_src, sp)) => {
                                let mapped = id_map
                                    .get(orig_src)
                                    .cloned()
                                    .unwrap_or_else(|| orig_src.clone());
                                (mapped.clone(), sp.clone(), format!("{mapped}.{sp}"))
                            }
                            None => {
                                if let Some((n, p)) = entelechy_graph::split_port(raw_expr) {
                                    (n.to_string(), p, raw_expr.clone())
                                } else {
                                    (format!("in:{raw_expr}"), raw_expr.clone(), raw_expr.clone())
                                }
                            }
                        };
                        bound_inputs.insert(
                            port.clone(),
                            DraftBinding {
                                src_node,
                                src_port,
                                src_expr,
                                is_state: false,
                                init_expr: None,
                            },
                        );
                    }
                }
                new_drafts.push(DraftNode {
                    id: new_id,
                    is_graph: c.is_graph,
                    target_id: c.target_id.clone(),
                    use_stmt: c.use_stmt.clone(),
                    sub: c.sub.clone(),
                    doc: c.doc.clone(),
                    world_x: nx,
                    world_y: ny,
                    in_ports: c.in_ports.clone(),
                    in_norm_tys: c.in_norm_tys.clone(),
                    out_ports: c.out_ports.clone(),
                    out_norm_tys: c.out_norm_tys.clone(),
                    params: c.params.clone(),
                    bound_inputs,
                    extra_members: c.extra_members.clone(),
                    deferred_outs: Vec::new(),
                });
            } else if let Some(block) = &c.inline_kernel_block {
                let decl = format!("node {new_id}: kernel {block}");
                new_live_edits.push(Edit {
                    target: Target::Statement {
                        kind: StatementKind::Node,
                        name: new_id.clone(),
                    },
                    text: Some(decl),
                });
                new_live_positions.push((new_id, (nx, ny)));
            } else {
                let resolve_expr =
                    |raw_expr: &str, internal: &Option<(String, String)>| -> String {
                        match internal {
                            Some((orig_src, sp)) => {
                                let mapped = id_map
                                    .get(orig_src)
                                    .cloned()
                                    .unwrap_or_else(|| orig_src.clone());
                                format!("{mapped}.{sp}")
                            }
                            None => raw_expr.to_owned(),
                        }
                    };
                let mut lines: Vec<String> = Vec::new();
                for binding in &c.inputs {
                    match binding {
                        ClipboardBinding::Now {
                            port,
                            raw_expr,
                            internal,
                        } => {
                            let expr = resolve_expr(raw_expr, internal);
                            lines.push(format!("    {port} <- {expr};"));
                        }
                        ClipboardBinding::Previous {
                            port,
                            src_expr,
                            src_internal,
                            init_expr,
                            init_internal,
                            migration,
                        } => {
                            let s_expr = resolve_expr(src_expr, src_internal);
                            let i_expr = resolve_expr(init_expr, init_internal);
                            if let Some(mig) = migration {
                                lines.push(format!(
                                    "    {port} <~ {s_expr} from {i_expr} migrate {mig};"
                                ));
                            } else {
                                lines.push(format!("    {port} <~ {s_expr} from {i_expr};"));
                            }
                        }
                    }
                }
                for m in &c.extra_members {
                    lines.push(format!("    {m}"));
                }
                let decl = if lines.is_empty() {
                    format!("node {new_id}: {} {{}}", c.target_id)
                } else {
                    format!(
                        "node {new_id}: {} {{\n{}\n}}",
                        c.target_id,
                        lines.join("\n")
                    )
                };
                new_live_edits.push(Edit {
                    target: Target::Statement {
                        kind: StatementKind::Node,
                        name: new_id.clone(),
                    },
                    text: Some(decl),
                });
                new_live_positions.push((new_id, (nx, ny)));
            }
        }

        if !new_drafts.is_empty() {
            self.draft_nodes.extend(new_drafts);
            self.bump_drafts();
        }

        if new_live_edits.is_empty() {
            self.selected_set = new_ids.iter().cloned().collect();
            self.selected = new_ids.last().cloned();
            return GraphEditOutcome::DraftUpdated {
                summary: format!("pasted {} draft node(s)", new_ids.len()),
                select: self.selected.clone(),
            };
        }

        let before = match session.scene_text() {
            Ok(t) => t,
            Err(e) => return GraphEditOutcome::Rejected(e.to_string()),
        };
        let summary = format!("duplicated {} node(s)", new_ids.len());
        match session.apply_scene_edits(&new_live_edits) {
            Ok(after) => {
                self.push_undo(before, after.clone(), summary.clone());
                self.record_committed_scene(session, after);
                for (id, pos) in new_live_positions {
                    self.pending_drop_pos.insert(id, pos);
                }
                self.selected_set = new_ids.iter().cloned().collect();
                self.selected = new_ids.last().cloned();
                self.layout_sig = 0;
                self.cached_graph = None;
                self.invalidate_caches();
                GraphEditOutcome::Committed {
                    summary,
                    select: self.selected.clone(),
                }
            }
            Err(err) => GraphEditOutcome::Rejected(err),
        }
    }

    /// Pastes nodes from the canvas clipboard (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn paste_clipboard(
        &mut self,
        _session: &mut Session,
        _target_center: Option<(f32, f32)>,
    ) -> GraphEditOutcome {
        GraphEditOutcome::Rejected("paste requires a document-backed build".to_owned())
    }

    /// Duplicates all currently selected nodes in place (`Ctrl+D`).
    pub fn duplicate_selected(&mut self, session: &mut Session) -> GraphEditOutcome {
        match self.copy_selected(session) {
            GraphEditOutcome::Rejected(err) => GraphEditOutcome::Rejected(err),
            _ => self.paste_clipboard(session, None),
        }
    }

    /// Completes an active `Ctrl+Right-Drag` knife wire-cut gesture, disconnecting
    /// every crossed wire (draft wires detach immediately; live wires detach when
    /// optional or report why a required Kernel input cannot be left unbound).
    #[cfg(feature = "documents")]
    pub fn finish_wire_cut(&mut self, session: &mut Session) -> Option<GraphEditOutcome> {
        let crossed = self.wire_cut_intersections();
        self.wire_cut = None;
        if crossed.is_empty() {
            return None;
        }
        let mut draft_cuts = 0usize;
        let mut live_cuts = Vec::new();
        let mut seen_live = BTreeSet::new();

        for edge in crossed {
            if let Some(d) = self.draft_nodes.iter_mut().find(|d| d.id == edge.to_node)
                && d.bound_inputs.remove(&edge.to_port).is_some()
            {
                draft_cuts += 1;
                continue;
            }
            let mut cleared_deferred = false;
            for d in &mut self.draft_nodes {
                let prev = d.deferred_outs.len();
                d.deferred_outs
                    .retain(|(dn, dp, _)| !(dn == &edge.to_node && dp == &edge.to_port));
                if d.deferred_outs.len() != prev {
                    cleared_deferred = true;
                }
            }
            if cleared_deferred {
                draft_cuts += 1;
                continue;
            }
            if !edge.to_node.starts_with("out:")
                && !is_placed_subgraph_node(&edge.to_node)
                && seen_live.insert((edge.to_node.clone(), edge.to_port.clone()))
            {
                live_cuts.push((edge.to_node, edge.to_port));
            }
        }

        if draft_cuts > 0 {
            self.bump_drafts();
        }
        if live_cuts.is_empty() {
            return Some(if draft_cuts > 0 {
                GraphEditOutcome::DraftUpdated {
                    summary: format!("cut {draft_cuts} draft wire(s)"),
                    select: None,
                }
            } else {
                GraphEditOutcome::Rejected(
                    "output wires stay connected · drag a new output onto `out:*` to switch"
                        .to_owned(),
                )
            });
        }

        let mut committed = 0usize;
        let mut required_blocked = 0usize;
        for (node, port) in live_cuts {
            match self.disconnect_input(session, &node, &port) {
                GraphEditOutcome::Committed { .. } => committed += 1,
                GraphEditOutcome::Rejected(_) => required_blocked += 1,
                GraphEditOutcome::DraftUpdated { .. } => draft_cuts += 1,
            }
        }
        if committed > 0 {
            Some(GraphEditOutcome::Committed {
                summary: format!("cut {} wire(s)", committed + draft_cuts),
                select: None,
            })
        } else if draft_cuts > 0 {
            Some(GraphEditOutcome::DraftUpdated {
                summary: format!("cut {draft_cuts} draft wire(s)"),
                select: None,
            })
        } else if required_blocked > 0 {
            Some(GraphEditOutcome::Rejected(format!(
                "{required_blocked} crossed wire(s) feed required Kernel inputs · rewire or Delete node to bypass"
            )))
        } else {
            None
        }
    }

    /// Completes an active knife wire-cut gesture (unavailable without `documents`).
    #[cfg(not(feature = "documents"))]
    pub fn finish_wire_cut(&mut self, _session: &mut Session) -> Option<GraphEditOutcome> {
        self.wire_cut = None;
        None
    }
}

fn is_placed_subgraph_node_any(node_id: &str) -> bool {
    node_id.contains('.')
        && !node_id.starts_with("in:")
        && !node_id.starts_with("out:")
        && !node_id.starts_with("grp:")
}

/// Allocates a unique scene-level `GraphParam` identifier for promoting
/// `node_id.param_name`.
#[cfg(feature = "documents")]
fn alloc_unique_param_name(node_id: &str, param_name: &str, graph: Option<&Graph>) -> String {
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
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Formats `output <out_name> <- <new_src>` while preserving any existing
/// `to <device>` / `to "path"` / `to bytes "..."` / `to files "..."` clause
/// present on that output statement in `scene_text`.
#[cfg(feature = "documents")]
pub(super) fn format_output_stmt(scene_text: &str, out_name: &str, new_src: &str) -> String {
    if let Some(to_clause) = extract_output_to_clause(scene_text, out_name) {
        format!("output {out_name} <- {new_src} {to_clause};")
    } else {
        format!("output {out_name} <- {new_src};")
    }
}

/// Lex-safe scan of top-level `output <out_name> <- ... [to ...];` statements
/// returning the preserved `to ...` tail (without trailing `;`), if present.
#[cfg(feature = "documents")]
fn extract_output_to_clause(scene_text: &str, out_name: &str) -> Option<String> {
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
enum NodeDeclSource {
    InlineKernelBlock(String),
    StandardMembers(Vec<String>),
}

/// Lex-safe inspection of a top-level `node <node_id>: ... { ... }` declaration,
/// distinguishing inline `kernel { ... }` blocks from regular Kernel nodes and
/// extracting non-input members safely past `//` comments, `"..."` strings, and
/// nested `{ ... }` blocks.
#[cfg(feature = "documents")]
fn inspect_node_decl_source(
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
fn extract_non_input_members_lex_safe(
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
fn strip_leading_comments(mut s: &str) -> &str {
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
fn has_top_level_arrow(stmt: &str) -> bool {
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
fn summarize_external_scene_change(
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
fn extract_top_level_node_ids(scene_text: &str) -> BTreeSet<String> {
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
fn compact_error(err: &str) -> String {
    let first = err.lines().next().unwrap_or(err).trim();
    if first.chars().count() > 88 {
        let s: String = first.chars().take(85).collect();
        format!("{s}...")
    } else {
        first.to_owned()
    }
}
