//! Canonical, policy-free virtual `__world__/*` Typed-Field reflection tables
//! for [`super::ShellBridge`].
//!
//! Every projected table is defined once in [`WorldTable`], which serves as the
//! single source of truth for file discovery, empty sentinel rows, and one-time
//! startup placeholder seeds (`Row::to_json`). All UI heuristics (slider
//! auto-ranges, kernel category fallbacks, node grouping, and type icons) live
//! inside the Shell's `.ent` Kernels rather than in Rust.

use std::collections::{HashMap, HashSet, VecDeque};

use entelechy_graph::{Binding, NodeId, ParamValue, Source};
use entelechy_kernel::Value;
use entelechy_session::{KernelUiMeta, Session};

use super::fields::Row;
use super::meta::{
    CachedGraphMeta, apply_param_ui_meta, bound_input_element_count, finalize_declared_bounds,
    node_port_counts, node_primary_out_type, node_timings_map, requirement_bounds, unpack_value,
};
use super::{ProtoLogEntry, TargetMeta};

/// Canonical virtual reflection streams exposed under `__world__/` to any
/// mounted self-hosted Shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(super) enum WorldTable {
    /// 1-row live target world telemetry and capability summary (`status.json`).
    Status = 0,
    /// Unified scene (`node = -1`, `0..param_count`) and node-local (`node >= 0`)
    /// typed parameters with strictly factual declared bounds (`params.json`).
    Params = 1,
    /// Static graph node vertices (`nodes.json`).
    Nodes = 2,
    /// Static directed graph edges (`edges.json`).
    Edges = 3,
    /// Static typed node input/output ports (`ports.json`).
    Ports = 4,
    /// Live per-node execution timings aligned 1:1 with `node_index` (`timings.json`).
    Timings = 5,
    /// Registered non-internal Kernel manifest catalog (`kernels.json`).
    Kernels = 6,
    /// Live `@palette` / `@toolbox` field slot values (`swatches.json`).
    Swatches = 7,
    /// Newest-first protocol and disk hot-reload event ring (`proto_log.json`).
    ProtoLog = 8,
    /// Optional toggleable live `Image` thumbnail atlas (`thumbs.png`).
    Thumbs = 9,
}

impl WorldTable {
    /// All structured tabular reflection streams (seeded once as JSON in `Kept`).
    pub(super) const TABLES: [Self; 9] = [
        Self::Status,
        Self::Params,
        Self::Nodes,
        Self::Edges,
        Self::Ports,
        Self::Timings,
        Self::Kernels,
        Self::Swatches,
        Self::ProtoLog,
    ];

    pub(super) const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    pub(super) const fn file_name(self) -> &'static str {
        match self {
            Self::Status => "status.json",
            Self::Params => "params.json",
            Self::Nodes => "nodes.json",
            Self::Edges => "edges.json",
            Self::Ports => "ports.json",
            Self::Timings => "timings.json",
            Self::Kernels => "kernels.json",
            Self::Swatches => "swatches.json",
            Self::ProtoLog => "proto_log.json",
            Self::Thumbs => "thumbs.png",
        }
    }

    pub(super) fn from_file_name(name: &str) -> Option<Self> {
        match name {
            "status.json" => Some(Self::Status),
            "params.json" => Some(Self::Params),
            "nodes.json" => Some(Self::Nodes),
            "edges.json" => Some(Self::Edges),
            "ports.json" => Some(Self::Ports),
            "timings.json" => Some(Self::Timings),
            "kernels.json" => Some(Self::Kernels),
            "swatches.json" => Some(Self::Swatches),
            "proto_log.json" => Some(Self::ProtoLog),
            n if n.starts_with("thumbs.") => Some(Self::Thumbs),
            _ => None,
        }
    }

    /// Canonical single-row empty sentinel for this table (also generates the
    /// startup JSON seed via [`Row::to_json`], preventing schema drift).
    pub(super) fn sentinel_row(self) -> Row {
        match self {
            Self::Status => Row::new()
                .bool("loaded", false)
                .bool("editable", false)
                .bool("paused", false)
                .bool("dirty", false)
                .bool("can_undo", false)
                .bool("can_redo", false)
                .bool("thumbs_enabled", false)
                .int("preview_node", -1)
                .int("frame", 0)
                .float("time", 0.0)
                .float("fps", 0.0)
                .float("frame_ms", 0.0)
                .float("cpu_ms", 0.0)
                .float("gpu_ms", -1.0)
                .float("wait_ms", 0.0)
                .float("present_ms", 0.0)
                .int("node_count", 0)
                .int("edge_count", 0)
                .int("param_count", 0)
                .int("port_count", 0)
                .int("kernel_count", 0)
                .int("node_param_count", 0)
                .int("swatch_count", 0)
                .int("proto_log_count", 0)
                .int("world_w", 0)
                .int("world_h", 0)
                .str("scene", "")
                .str("backend", "")
                .str("status", ""),
            Self::Params => Row::new()
                .int("index", -1)
                .bool("valid", false)
                .int("node", -1)
                .int("scene_param", -1)
                .str("name", "")
                .int("kind", 0)
                .int("widget", 0)
                .float("value", 0.0)
                .float("x", 0.0)
                .float("y", 0.0)
                .float("z", 0.0)
                .float("w", 0.0)
                .float("default_value", 0.0)
                .float("min", 0.0)
                .float("max", 0.0)
                .float("step", 0.0)
                .bool("overridden", false)
                .str("handle", "")
                .int("handle_anchor", -1),
            Self::Nodes => Row::new()
                .int("index", -1)
                .bool("valid", false)
                .str("id", "")
                .str("kernel", "")
                .int("inputs", 0)
                .int("outputs", 0)
                .int("first_port", -1)
                .int("port_span", 0)
                .str("out_type", "")
                .bool("is_stateful", false)
                .bool("is_output", false)
                .int("thumb_slot", -1),
            Self::Edges => Row::new()
                .int("index", -1)
                .bool("valid", false)
                .int("from", -1)
                .int("to", -1)
                .bool("previous", false)
                .str("from_port", "")
                .str("to_port", ""),
            Self::Ports => Row::new()
                .int("index", -1)
                .bool("valid", false)
                .int("node", -1)
                .int("slot", 0)
                .bool("is_output", false)
                .bool("previous", false)
                .int("wired_from", -1)
                .str("name", "")
                .str("type_name", ""),
            Self::Timings => Row::new()
                .int("index", -1)
                .bool("valid", false)
                .int("node_index", -1)
                .str("id", "")
                .float("ms", 0.0)
                .float("pct", 0.0)
                .bool("on_gpu", false),
            Self::Kernels => Row::new()
                .int("index", -1)
                .bool("valid", false)
                .str("id", "")
                .str("category", "")
                .str("domain_expr", "")
                .int("inputs", 0)
                .int("outputs", 0)
                .str("out_type", ""),
            Self::Swatches => Row::new()
                .int("index", -1)
                .bool("valid", false)
                .int("kind", 0)
                .int("param_index", -1)
                .int("slot", 0)
                .float("r", 0.0)
                .float("g", 0.0)
                .float("b", 0.0)
                .float("a", 1.0)
                .int("icon", 0),
            Self::ProtoLog => Row::new()
                .int("index", -1)
                .bool("valid", false)
                .int("seq", 0)
                .int("origin", 0)
                .bool("ok", true)
                .float("ms", 0.0)
                .str("op", "")
                .str("channel", "")
                .str("req", "")
                .str("rep", ""),
            Self::Thumbs => Row::new(),
        }
    }
}

/// Live status inputs bundled for [`build_status_rows`].
pub(super) struct StatusSnapshot<'a> {
    pub(super) graph_meta: &'a CachedGraphMeta,
    pub(super) meta: &'a TargetMeta,
    pub(super) preview_node: Option<&'a str>,
    pub(super) dirty: bool,
    pub(super) can_undo: bool,
    pub(super) can_redo: bool,
    pub(super) thumbs_enabled: bool,
    pub(super) swatch_count: i32,
    pub(super) proto_log_count: i32,
    pub(super) proto_error: Option<&'a str>,
}

pub(super) fn build_status_rows(target: &Session, snap: &StatusSnapshot<'_>) -> Vec<Row> {
    let graph = target.graph();
    let node_count = graph.map_or(0, |g| g.nodes.len()) as i32;
    let param_count = graph.map_or(0, |g| g.params.len()) as i32;
    let preview_idx = match (graph, snap.preview_node) {
        (Some(g), Some(name)) => g
            .nodes
            .iter()
            .position(|n| n.id.0.as_str() == name)
            .map_or(-1, |i| i as i32),
        _ => -1,
    };
    let scene_name = graph
        .map(|g| g.name.clone())
        .unwrap_or_else(|| target.scene_display_uri());
    let status_text = if let Some(err) = snap.proto_error {
        err.to_owned()
    } else if let Some(err) = target
        .failing()
        .map(str::to_owned)
        .or_else(|| target.why_no_scene())
    {
        err
    } else if snap.meta.status_line.starts_with("open failed")
        || snap.meta.status_line.starts_with("error")
        || snap.meta.status_line.starts_with("shell ")
    {
        snap.meta.status_line.clone()
    } else {
        "ok".to_owned()
    };
    let (_, frame) = target.position();
    vec![
        Row::new()
            .bool("loaded", graph.is_some())
            .bool("editable", !target.is_bundled())
            .bool("paused", snap.meta.paused)
            .bool("dirty", snap.dirty)
            .bool("can_undo", snap.can_undo)
            .bool("can_redo", snap.can_redo)
            .bool("thumbs_enabled", snap.thumbs_enabled)
            .int("preview_node", preview_idx)
            .int("frame", (frame.min(i32::MAX as u64)) as i32)
            .float("time", snap.meta.time)
            .float("fps", snap.meta.fps)
            .float("frame_ms", snap.meta.frame_ms)
            .float("cpu_ms", snap.meta.cpu_ms)
            .float("gpu_ms", snap.meta.gpu_ms.unwrap_or(-1.0))
            .float("wait_ms", snap.meta.wait_ms)
            .float("present_ms", snap.meta.present_ms)
            .int("node_count", node_count)
            .int("edge_count", snap.graph_meta.edge_count)
            .int("param_count", param_count)
            .int("port_count", snap.graph_meta.port_count)
            .int("kernel_count", snap.graph_meta.kernel_count)
            .int("node_param_count", snap.graph_meta.node_param_count)
            .int("swatch_count", snap.swatch_count)
            .int("proto_log_count", snap.proto_log_count)
            .int("world_w", snap.meta.world_size.0 as i32)
            .int("world_h", snap.meta.world_size.1 as i32)
            .str("scene", scene_name)
            .str("backend", target.runtime().backend_name())
            .str("status", status_text),
    ]
}

#[allow(clippy::too_many_arguments)]
fn pack_param_row(
    index: i32,
    node: i32,
    scene_param: i32,
    name: String,
    kind: i32,
    widget: i32,
    value: f32,
    lanes: [f32; 4],
    default_value: f32,
    bounds: (f32, f32, f32),
    overridden: bool,
    handle: String,
    handle_anchor: i32,
) -> Row {
    Row::new()
        .int("index", index)
        .bool("valid", true)
        .int("node", node)
        .int("scene_param", scene_param)
        .str("name", name)
        .int("kind", kind)
        .int("widget", widget)
        .float("value", value)
        .float("x", lanes[0])
        .float("y", lanes[1])
        .float("z", lanes[2])
        .float("w", lanes[3])
        .float("default_value", default_value)
        .float("min", bounds.0)
        .float("max", bounds.1)
        .float("step", bounds.2)
        .bool("overridden", overridden)
        .str("handle", handle)
        .int("handle_anchor", handle_anchor)
}

/// Projects all scene-level parameters (`node = -1`, rows `0..param_count`)
/// followed by all node-local parameters (`node >= 0`, rows
/// `param_count..param_count + node_param_count`) into one unified `params.json`
/// table with strictly factual declared bounds (`0/0/0` when undeclared).
pub(super) fn build_params_rows(target: &Session, graph_meta: &CachedGraphMeta) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![WorldTable::Params.sentinel_row()];
    };
    let overrides = target.params();
    let mut rows = Vec::with_capacity(graph.params.len() + graph_meta.node_param_count as usize);

    // 1. Scene-level parameters (`0..param_count`, `node = -1`).
    for (index, decl) in graph.params.iter().enumerate() {
        let overridden = overrides.contains_key(&decl.name);
        let current = overrides.get(&decl.name).unwrap_or(&decl.default);
        let (kind, value, lanes) = unpack_value(current);
        let (_, def_val, _) = unpack_value(&decl.default);
        let (mut lo, mut hi) = requirement_bounds(graph, &decl.name);
        let mut step: Option<f32> = None;
        let mut widget: i32 = 0;

        for node in &graph.nodes {
            let Some(ui) = graph_meta.ui(&node.kernel) else {
                continue;
            };
            for (kp_name, pv) in &node.params {
                if let ParamValue::Graph(gname) = pv
                    && gname == &decl.name
                {
                    if let Some(pm) = ui.params.get(kp_name) {
                        apply_param_ui_meta(pm, &mut lo, &mut hi, &mut step, &mut widget);
                    }
                    if let Some((in_port, p_name)) = &ui.palette_input
                        && p_name == kp_name
                    {
                        widget = 1;
                        lo = Some(0.0);
                        step = Some(1.0);
                        hi = Some(
                            bound_input_element_count(target, node, in_port)
                                .map_or(1.0, |c| c.saturating_sub(1).max(1) as f32),
                        );
                    }
                    if let Some((in_port, p_name)) = &ui.toolbox_input
                        && p_name == kp_name
                    {
                        widget = 2;
                        lo = Some(0.0);
                        step = Some(1.0);
                        hi = Some(
                            bound_input_element_count(target, node, in_port)
                                .map_or(1.0, |c| c.saturating_sub(1).max(1) as f32),
                        );
                    }
                }
            }
        }

        let bounds = finalize_declared_bounds(kind, lo, hi, step);
        rows.push(pack_param_row(
            index as i32,
            -1,
            index as i32,
            decl.name.clone(),
            kind,
            widget,
            value,
            lanes,
            def_val,
            bounds,
            overridden,
            String::new(),
            -1,
        ));
    }

    // 2. Node-local parameters (`param_count..param_count + node_param_count`, `node >= 0`).
    let empty_ui = KernelUiMeta::default();
    let scene_param_idx: HashMap<&str, (i32, &Value)> = graph
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.as_str(), (i as i32, &p.default)))
        .collect();
    for (node_idx, node) in graph.nodes.iter().enumerate() {
        let Some(kv) = target.runtime().kernel(&node.kernel) else {
            continue;
        };
        let ui = graph_meta.ui(&node.kernel).unwrap_or(&empty_ui);
        let node_start_row = rows.len();
        let mut node_param_indices: HashMap<&str, i32> = HashMap::new();
        let mut pending_anchors: Vec<(usize, String)> = Vec::new();
        for decl in &kv.manifest().params {
            let (current, sp_idx) = match node.params.get(&decl.name) {
                Some(ParamValue::Literal(v)) => (v.clone(), -1),
                Some(ParamValue::Graph(gname)) => {
                    let (idx, def) = scene_param_idx
                        .get(gname.as_str())
                        .copied()
                        .unwrap_or((-1, &decl.default));
                    let cur = overrides.get(gname).unwrap_or(def).clone();
                    (cur, idx)
                }
                None => (decl.default.clone(), -1),
            };
            let (kind, value, lanes) = unpack_value(&current);
            if kind > 5 {
                continue;
            }
            let (_, def_val, _) = unpack_value(&decl.default);
            let mut lo: Option<f32> = None;
            let mut hi: Option<f32> = None;
            let mut step: Option<f32> = None;
            let mut widget: i32 = 0;
            let mut handle = String::new();
            if let Some(pm) = ui.params.get(&decl.name) {
                apply_param_ui_meta(pm, &mut lo, &mut hi, &mut step, &mut widget);
                if let Some(h) = &pm.handle {
                    handle = h.clone();
                }
                if let Some(anchor) = &pm.handle_anchor {
                    pending_anchors.push((rows.len(), anchor.clone()));
                }
            }
            let bounds = finalize_declared_bounds(kind, lo, hi, step);
            let idx = rows.len() as i32;
            node_param_indices.insert(decl.name.as_str(), idx);
            rows.push(pack_param_row(
                idx,
                node_idx as i32,
                sp_idx,
                decl.name.clone(),
                kind,
                widget,
                value,
                lanes,
                def_val,
                bounds,
                false,
                handle,
                -1,
            ));
        }
        // Resolve `@handle(..., at = "<sibling_param>")` to exact `params` row index on this node.
        for (row_pos, anchor_name) in pending_anchors {
            if row_pos >= node_start_row
                && let Some(&anchor_idx) = node_param_indices.get(anchor_name.as_str())
            {
                rows[row_pos].set_int("handle_anchor", anchor_idx);
            }
        }
    }

    if rows.is_empty() {
        return vec![WorldTable::Params.sentinel_row()];
    }
    rows
}

pub(super) fn build_nodes_rows(target: &Session, thumb_slots: &HashMap<usize, i32>) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![WorldTable::Nodes.sentinel_row()];
    };
    if graph.nodes.is_empty() {
        return vec![WorldTable::Nodes.sentinel_row()];
    }
    let output_nodes: HashSet<&str> = graph
        .outputs
        .iter()
        .filter_map(|(_, src)| match src {
            Source::Node { node, .. } => Some(node.0.as_str()),
            Source::External(_) => None,
        })
        .collect();
    let mut port_cursor: i32 = 0;
    graph
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| {
            let id = node.id.to_string();
            let kernel = if graph.adjoint(&node.id).is_some() {
                "grad".to_owned()
            } else {
                node.kernel.to_string()
            };
            let (inputs, outputs) = node_port_counts(target, node);
            let port_span = (inputs + outputs) as i32;
            let first_port = if port_span > 0 { port_cursor } else { -1 };
            port_cursor += port_span;
            let is_stateful = node
                .inputs
                .values()
                .any(|binding| matches!(binding, Binding::Previous { .. }));
            let out_type = node_primary_out_type(target, node);
            let thumb_slot = thumb_slots.get(&index).copied().unwrap_or(-1);
            Row::new()
                .int("index", index as i32)
                .bool("valid", true)
                .str("id", id)
                .str("kernel", kernel)
                .int("inputs", inputs as i32)
                .int("outputs", outputs as i32)
                .int("first_port", first_port)
                .int("port_span", port_span)
                .str("out_type", out_type)
                .bool("is_stateful", is_stateful)
                .bool("is_output", output_nodes.contains(node.id.0.as_str()))
                .int("thumb_slot", thumb_slot)
        })
        .collect()
}

pub(super) fn build_edges_rows(target: &Session) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![WorldTable::Edges.sentinel_row()];
    };
    let index_of: HashMap<&str, i32> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.0.as_str(), i as i32))
        .collect();
    let mut rows = Vec::new();
    for (to_idx, node) in graph.nodes.iter().enumerate() {
        for (to_port, binding) in &node.inputs {
            let (source, previous) = match binding {
                Binding::Now(src) => (src, false),
                Binding::Previous { source, .. } => (source, true),
            };
            if let Source::Node {
                node: from_node,
                port: from_port,
            } = source
                && let Some(&from_idx) = index_of.get(from_node.0.as_str())
            {
                let edge_index = rows.len() as i32;
                rows.push(
                    Row::new()
                        .int("index", edge_index)
                        .bool("valid", true)
                        .int("from", from_idx)
                        .int("to", to_idx as i32)
                        .bool("previous", previous)
                        .str("from_port", from_port.clone())
                        .str("to_port", to_port.clone()),
                );
            }
        }
    }
    if rows.is_empty() {
        return vec![WorldTable::Edges.sentinel_row()];
    }
    rows
}

pub(super) fn build_timings_rows(target: &Session) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![WorldTable::Timings.sentinel_row()];
    };
    if graph.nodes.is_empty() {
        return vec![WorldTable::Timings.sentinel_row()];
    }
    let timings = node_timings_map(target);
    let total: f32 = graph
        .nodes
        .iter()
        .map(|n| timings.get(n.id.0.as_str()).map_or(0.0, |(ms, _)| *ms))
        .sum();
    // Canonical `node_index` order (`0..nodes.len()`) so Shells read live
    // per-node `ms` in O(1) (`at(timings, node_idx).ms`) without invalidating
    // static topology (`nodes.json`) on every 250ms telemetry tick.
    graph
        .nodes
        .iter()
        .enumerate()
        .map(|(node_index, n)| {
            let id = n.id.to_string();
            let (ms, on_gpu) = timings.get(id.as_str()).copied().unwrap_or((0.0, false));
            let pct = if total > 1e-6 {
                (ms / total) * 100.0
            } else {
                0.0
            };
            Row::new()
                .int("index", node_index as i32)
                .bool("valid", true)
                .int("node_index", node_index as i32)
                .str("id", id)
                .float("ms", ms)
                .float("pct", pct)
                .bool("on_gpu", on_gpu)
        })
        .collect()
}

pub(super) fn build_ports_rows(target: &Session) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![WorldTable::Ports.sentinel_row()];
    };
    let index_of: HashMap<&str, i32> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.0.as_str(), i as i32))
        .collect();
    let mut rows = Vec::new();
    for (node_idx, node) in graph.nodes.iter().enumerate() {
        if let Some(kv) = target.runtime().kernel(&node.kernel) {
            let structs = kv.module().map(|m| m.structs.as_slice()).unwrap_or(&[]);
            for (slot, port) in kv.manifest().inputs.iter().enumerate() {
                let (wired_from, previous) = match node.inputs.get(&port.name) {
                    Some(Binding::Now(Source::Node { node: src, .. })) => {
                        (index_of.get(src.0.as_str()).copied().unwrap_or(-1), false)
                    }
                    Some(Binding::Previous {
                        source: Source::Node { node: src, .. },
                        ..
                    }) => (index_of.get(src.0.as_str()).copied().unwrap_or(-1), true),
                    Some(Binding::Previous { .. }) => (-1, true),
                    _ => (-1, false),
                };
                let idx = rows.len() as i32;
                rows.push(
                    Row::new()
                        .int("index", idx)
                        .bool("valid", true)
                        .int("node", node_idx as i32)
                        .int("slot", slot as i32)
                        .bool("is_output", false)
                        .bool("previous", previous)
                        .int("wired_from", wired_from)
                        .str("name", port.name.clone())
                        .str("type_name", entelechy_ir::port_type_name(&port.ty, structs)),
                );
            }
            for (slot, port) in kv.manifest().outputs.iter().enumerate() {
                let idx = rows.len() as i32;
                rows.push(
                    Row::new()
                        .int("index", idx)
                        .bool("valid", true)
                        .int("node", node_idx as i32)
                        .int("slot", slot as i32)
                        .bool("is_output", true)
                        .bool("previous", false)
                        .int("wired_from", -1)
                        .str("name", port.name.clone())
                        .str("type_name", entelechy_ir::port_type_name(&port.ty, structs)),
                );
            }
        } else {
            for (slot, (name, binding)) in node.inputs.iter().enumerate() {
                let (wired_from, previous) = match binding {
                    Binding::Now(Source::Node { node: src, .. }) => {
                        (index_of.get(src.0.as_str()).copied().unwrap_or(-1), false)
                    }
                    Binding::Previous {
                        source: Source::Node { node: src, .. },
                        ..
                    } => (index_of.get(src.0.as_str()).copied().unwrap_or(-1), true),
                    Binding::Previous { .. } => (-1, true),
                    _ => (-1, false),
                };
                let idx = rows.len() as i32;
                rows.push(
                    Row::new()
                        .int("index", idx)
                        .bool("valid", true)
                        .int("node", node_idx as i32)
                        .int("slot", slot as i32)
                        .bool("is_output", false)
                        .bool("previous", previous)
                        .int("wired_from", wired_from)
                        .str("name", name.clone())
                        .str("type_name", "Field"),
                );
            }
            let idx = rows.len() as i32;
            rows.push(
                Row::new()
                    .int("index", idx)
                    .bool("valid", true)
                    .int("node", node_idx as i32)
                    .int("slot", 0)
                    .bool("is_output", true)
                    .bool("previous", false)
                    .int("wired_from", -1)
                    .str("name", "result")
                    .str("type_name", "Field"),
            );
        }
    }
    if rows.is_empty() {
        return vec![WorldTable::Ports.sentinel_row()];
    }
    rows
}

/// Projects registered non-internal Kernels as minimal policy-free manifest
/// facts (`category` carries only an explicit `@tool(category=...)` annotation,
/// or `""` when unannotated; `out_type` carries the raw IR primary output type).
pub(super) fn build_kernels_rows(target: &Session, graph_meta: &CachedGraphMeta) -> Vec<Row> {
    let empty_ui = KernelUiMeta::default();
    let mut entries: Vec<_> = target
        .runtime()
        .kernels()
        .filter(|v| {
            v.native().is_none()
                && !graph_meta
                    .ui(&v.manifest().id)
                    .is_some_and(|u| u.is_internal)
        })
        .collect();
    entries.sort_by(|a, b| {
        a.manifest()
            .id
            .to_string()
            .cmp(&b.manifest().id.to_string())
    });
    entries.dedup_by(|a, b| a.manifest().id == b.manifest().id);
    if entries.is_empty() {
        return vec![WorldTable::Kernels.sentinel_row()];
    }
    entries
        .into_iter()
        .enumerate()
        .map(|(index, kv)| {
            let m = kv.manifest();
            let ui = graph_meta.ui(&m.id).unwrap_or(&empty_ui);
            let id_str = m.id.to_string();
            let category = ui.tool_category.clone().unwrap_or_default();
            let domain_expr = ui.default_domain.clone().unwrap_or_default();
            let structs = kv.module().map(|md| md.structs.as_slice()).unwrap_or(&[]);
            let out_type = m
                .outputs
                .first()
                .map(|p| entelechy_ir::port_type_name(&p.ty, structs))
                .unwrap_or_default();
            Row::new()
                .int("index", index as i32)
                .bool("valid", true)
                .str("id", id_str)
                .str("category", category)
                .str("domain_expr", domain_expr)
                .int("inputs", m.inputs.len() as i32)
                .int("outputs", m.outputs.len() as i32)
                .str("out_type", out_type)
        })
        .collect()
}

pub(super) fn compact_wire_snippet(text: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(text.len().min(max_chars));
    let mut prev_ws = false;
    for ch in text.trim().chars() {
        let mapped = if ch.is_control() { ' ' } else { ch };
        if mapped == ' ' {
            if prev_ws {
                continue;
            }
            prev_ws = true;
        } else {
            prev_ws = false;
        }
        if out.chars().count() >= max_chars {
            break;
        }
        out.push(mapped);
    }
    out
}

/// Projects recent protocol & disk hot-reload events newest-first (`index = 0` is latest).
pub(super) fn build_proto_log_rows(entries: &VecDeque<ProtoLogEntry>) -> Vec<Row> {
    if entries.is_empty() {
        return vec![WorldTable::ProtoLog.sentinel_row()];
    }
    entries
        .iter()
        .rev()
        .enumerate()
        .map(|(idx, e)| {
            Row::new()
                .int("index", idx as i32)
                .bool("valid", true)
                .int("seq", (e.seq.min(i32::MAX as u64)) as i32)
                .int("origin", e.origin)
                .bool("ok", e.ok)
                .float("ms", e.ms)
                .str("op", e.op.clone())
                .str("channel", e.channel.clone())
                .str("req", e.req.clone())
                .str("rep", e.rep.clone())
        })
        .collect()
}

pub(super) fn build_swatches_rows(
    target: &mut Session,
    specs: &[(i32, i32, NodeId, String)],
) -> (Vec<Row>, i32) {
    if specs.is_empty() {
        return (vec![WorldTable::Swatches.sentinel_row()], 0);
    }

    let mut rows = Vec::new();
    for (kind, param_index, src_node, src_port) in specs {
        let kind = *kind;
        let param_index = *param_index;
        let Some(handle) = target.cached(src_node, src_port) else {
            continue;
        };
        let Ok(data) = target.field(handle) else {
            continue;
        };
        let limit = if kind == 0 { 32u32 } else { 16u32 };
        let count = data.count().min(limit);
        for slot in 0..count {
            let Ok(words) = data.element(slot) else {
                continue;
            };
            let idx = rows.len() as i32;
            if kind == 0 {
                let r = words.first().copied().map(f32::from_bits).unwrap_or(0.0);
                let g = words.get(1).copied().map(f32::from_bits).unwrap_or(0.0);
                let b = words.get(2).copied().map(f32::from_bits).unwrap_or(0.0);
                let a = words.get(3).copied().map(f32::from_bits).unwrap_or(1.0);
                rows.push(
                    Row::new()
                        .int("index", idx)
                        .bool("valid", true)
                        .int("kind", 0)
                        .int("param_index", param_index)
                        .int("slot", slot as i32)
                        .float("r", r.clamp(0.0, 1.0))
                        .float("g", g.clamp(0.0, 1.0))
                        .float("b", b.clamp(0.0, 1.0))
                        .float("a", a.clamp(0.0, 1.0))
                        .int("icon", 0),
                );
            } else {
                let tool_kind = words.first().copied().unwrap_or(0) as i32;
                let tool_icon = words.get(1).copied().unwrap_or(tool_kind as u32) as i32;
                rows.push(
                    Row::new()
                        .int("index", idx)
                        .bool("valid", true)
                        .int("kind", 1)
                        .int("param_index", param_index)
                        .int("slot", slot as i32)
                        .float("a", 1.0)
                        .int("icon", if tool_icon > 0 { tool_icon } else { tool_kind }),
                );
            }
        }
    }
    let valid_count = rows.len() as i32;
    if rows.is_empty() {
        return (vec![WorldTable::Swatches.sentinel_row()], 0);
    }
    (rows, valid_count)
}
