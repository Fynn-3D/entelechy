//! Virtual `__world__/*.json` Typed-Field row builders and startup seeds for
//! [`super::ShellBridge`].

use std::collections::{HashMap, HashSet, VecDeque};

use entelechy_graph::{Binding, NodeId, ParamValue, Source};
use entelechy_kernel::Value;
use entelechy_session::{KernelUiMeta, Session};
use serde_json::{Value as Json, json};

use super::fields::Row;
use super::meta::{
    CachedGraphMeta, apply_param_ui_meta, bound_input_element_count, infer_range, kernel_category,
    node_port_counts, node_primary_out_type, node_timings_map, requirement_bounds, unpack_value,
};
use super::{ProtoLogEntry, TargetMeta};

pub(super) fn empty_status_seed() -> Json {
    json!({
        "loaded": false,
        "editable": false,
        "paused": false,
        "dirty": false,
        "can_undo": false,
        "can_redo": false,
        "thumbs_enabled": false,
        "preview_node": -1,
        "frame": 0,
        "fps": 0.0,
        "frame_ms": 0.0,
        "node_count": 0,
        "edge_count": 0,
        "param_count": 0,
        "port_count": 0,
        "kernel_count": 0,
        "node_param_count": 0,
        "swatch_count": 0,
        "proto_log_count": 0,
        "world_w": 0,
        "world_h": 0,
        "scene": "",
        "backend": "",
        "status": "",
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_status_rows(
    target: &Session,
    graph_meta: &CachedGraphMeta,
    meta: &TargetMeta,
    preview_node: Option<&str>,
    dirty: bool,
    can_undo: bool,
    can_redo: bool,
    thumbs_enabled: bool,
    swatch_count: i32,
    proto_log_count: i32,
    proto_error: Option<&str>,
) -> Vec<Row> {
    let graph = target.graph();
    let node_count = graph.map_or(0, |g| g.nodes.len()) as i32;
    let param_count = graph.map_or(0, |g| g.params.len()) as i32;
    let edge_count = graph_meta.edge_count;
    let port_count = graph_meta.port_count;
    let kernel_count = graph_meta.kernel_count;
    let node_param_count = graph_meta.node_param_count;
    let preview_idx = match (graph, preview_node) {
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
    let status_text = if let Some(err) = proto_error {
        err.to_owned()
    } else if let Some(err) = target
        .failing()
        .map(str::to_owned)
        .or_else(|| target.why_no_scene())
    {
        err
    } else if meta.status_line.starts_with("open failed")
        || meta.status_line.starts_with("error")
        || meta.status_line.starts_with("shell ")
    {
        meta.status_line.clone()
    } else {
        "ok".to_owned()
    };
    let (_, frame) = target.position();
    vec![
        Row::new()
            .bool("loaded", graph.is_some())
            .bool("editable", !target.is_bundled())
            .bool("paused", meta.paused)
            .bool("dirty", dirty)
            .bool("can_undo", can_undo)
            .bool("can_redo", can_redo)
            .bool("thumbs_enabled", thumbs_enabled)
            .int("preview_node", preview_idx)
            .int("frame", (frame.min(i32::MAX as u64)) as i32)
            .float("fps", meta.fps)
            .float("frame_ms", meta.frame_ms)
            .int("node_count", node_count)
            .int("edge_count", edge_count)
            .int("param_count", param_count)
            .int("port_count", port_count)
            .int("kernel_count", kernel_count)
            .int("node_param_count", node_param_count)
            .int("swatch_count", swatch_count)
            .int("proto_log_count", proto_log_count)
            .int("world_w", meta.world_size.0 as i32)
            .int("world_h", meta.world_size.1 as i32)
            .str("scene", scene_name)
            .str("backend", target.runtime().backend_name())
            .str("status", status_text),
    ]
}

pub(super) fn sentinel_param_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "name": "",
        "kind": 0,
        "widget": 0,
        "value": 0.0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "w": 0.0,
        "min": 0.0,
        "max": 1.0,
        "step": 0.01,
        "overridden": false,
    })
}

pub(super) fn sentinel_param_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .float("max", 1.0)
        .float("step", 0.01)
}

pub(super) fn build_params_rows(target: &Session, graph_meta: &CachedGraphMeta) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_param_row()];
    };
    if graph.params.is_empty() {
        return vec![sentinel_param_row()];
    }
    let overrides = target.params();
    graph
        .params
        .iter()
        .enumerate()
        .map(|(index, decl)| {
            let overridden = overrides.contains_key(&decl.name);
            let current = overrides.get(&decl.name).unwrap_or(&decl.default);
            let (kind, value, lanes) = unpack_value(current);
            let (_, def_val, def_lanes) = unpack_value(&decl.default);
            let (mut min, mut max, mut step) = infer_range(kind, def_val, value, lanes, def_lanes);
            let mut widget: i32 = 0;

            let (req_lo, req_hi) = requirement_bounds(graph, &decl.name);
            if let Some(lo) = req_lo {
                min = lo;
            }
            if let Some(hi) = req_hi {
                max = hi;
            }

            // Pull declarative `@param(...)`, `@palette`, `@toolbox`, and `enum` metadata
            // from the cached per-graph UI metadata map (O(1), zero `.ent` re-parsing!).
            for node in &graph.nodes {
                let Some(ui) = graph_meta.ui(&node.kernel) else {
                    continue;
                };
                for (kp_name, pv) in &node.params {
                    if let ParamValue::Graph(gname) = pv
                        && gname == &decl.name
                    {
                        if let Some(pm) = ui.params.get(kp_name) {
                            apply_param_ui_meta(pm, &mut min, &mut max, &mut step, &mut widget);
                        }
                        if let Some((in_port, p_name)) = &ui.palette_input
                            && p_name == kp_name
                        {
                            widget = 1;
                            min = 0.0;
                            step = 1.0;
                            if let Some(cnt) = bound_input_element_count(target, node, in_port) {
                                max = cnt.saturating_sub(1).max(1) as f32;
                            }
                        }
                        if let Some((in_port, p_name)) = &ui.toolbox_input
                            && p_name == kp_name
                        {
                            widget = 2;
                            min = 0.0;
                            step = 1.0;
                            if let Some(cnt) = bound_input_element_count(target, node, in_port) {
                                max = cnt.saturating_sub(1).max(1) as f32;
                            }
                        }
                    }
                }
            }
            if max <= min {
                max = min + 1.0;
            }

            Row::new()
                .int("index", index as i32)
                .bool("valid", true)
                .str("name", decl.name.clone())
                .int("kind", kind)
                .int("widget", widget)
                .float("value", value)
                .float("x", lanes[0])
                .float("y", lanes[1])
                .float("z", lanes[2])
                .float("w", lanes[3])
                .float("min", min)
                .float("max", max)
                .float("step", step)
                .bool("overridden", overridden)
        })
        .collect()
}

pub(super) fn sentinel_node_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "id": "",
        "kernel": "",
        "inputs": 0,
        "outputs": 0,
        "first_port": -1,
        "port_span": 0,
        "out_type": "",
        "is_stateful": false,
        "is_output": false,
        "thumb_slot": -1,
        "ms": 0.0,
    })
}

pub(super) fn sentinel_node_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("first_port", -1)
        .int("port_span", 0)
        .int("thumb_slot", -1)
}

pub(super) fn build_nodes_rows(target: &Session, thumb_slots: &HashMap<usize, i32>) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_node_row()];
    };
    if graph.nodes.is_empty() {
        return vec![sentinel_node_row()];
    }
    let timings = node_timings_map(target);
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
            let ms = timings.get(&id).copied().unwrap_or(0.0);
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
                .float("ms", ms)
        })
        .collect()
}

pub(super) fn sentinel_edge_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "from": -1,
        "to": -1,
        "previous": false,
        "from_port": "",
        "to_port": "",
    })
}

pub(super) fn sentinel_edge_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("from", -1)
        .int("to", -1)
}

pub(super) fn build_edges_rows(target: &Session) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_edge_row()];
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
        return vec![sentinel_edge_row()];
    }
    rows
}

pub(super) fn sentinel_timing_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "node_index": -1,
        "id": "",
        "ms": 0.0,
        "pct": 0.0,
    })
}

pub(super) fn sentinel_timing_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("node_index", -1)
}

pub(super) fn build_timings_rows(target: &Session) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_timing_row()];
    };
    if graph.nodes.is_empty() {
        return vec![sentinel_timing_row()];
    }
    let timings = node_timings_map(target);
    let total: f32 = graph
        .nodes
        .iter()
        .map(|n| timings.get(n.id.0.as_str()).copied().unwrap_or(0.0))
        .sum();
    // Canonical `node_index` order (`0..nodes.len()`) so Shells read live
    // per-node `ms` in O(1) (`at(timings, node_idx).ms`) without repacking
    // static topology (`nodes.json`) on every 250ms telemetry tick!
    graph
        .nodes
        .iter()
        .enumerate()
        .map(|(node_index, n)| {
            let id = n.id.to_string();
            let ms = timings.get(id.as_str()).copied().unwrap_or(0.0);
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
        })
        .collect()
}

pub(super) fn sentinel_port_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "node": -1,
        "slot": 0,
        "is_output": false,
        "previous": false,
        "wired_from": -1,
        "name": "",
        "type_name": "",
    })
}

pub(super) fn sentinel_port_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("node", -1)
        .int("wired_from", -1)
}

pub(super) fn build_ports_rows(target: &Session) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_port_row()];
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
        return vec![sentinel_port_row()];
    }
    rows
}

pub(super) fn sentinel_kernel_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "id": "",
        "category": "",
        "domain_expr": "",
        "inputs": 0,
        "outputs": 0,
        "out_is_image": false,
        "in0": "",
        "in0_type": "",
        "in1": "",
        "in1_type": "",
        "in2": "",
        "in2_type": "",
        "in3": "",
        "in3_type": "",
        "in4": "",
        "in4_type": "",
        "in5": "",
        "in5_type": "",
        "out0": "",
        "out0_type": "",
    })
}

pub(super) fn sentinel_kernel_row() -> Row {
    Row::new().int("index", -1).bool("valid", false)
}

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
        return vec![sentinel_kernel_row()];
    }
    entries
        .into_iter()
        .enumerate()
        .map(|(index, kv)| {
            let m = kv.manifest();
            let ui = graph_meta.ui(&m.id).unwrap_or(&empty_ui);
            let id_str = m.id.to_string();
            let category = kernel_category(&id_str, ui);
            let domain_expr = ui.default_domain.clone().unwrap_or_default();
            let structs = kv.module().map(|md| md.structs.as_slice()).unwrap_or(&[]);
            let in_spec = |i: usize| -> (String, String) {
                m.inputs.get(i).map_or_else(
                    || (String::new(), String::new()),
                    |p| (p.name.clone(), entelechy_ir::port_type_name(&p.ty, structs)),
                )
            };
            let (in0, in0_type) = in_spec(0);
            let (in1, in1_type) = in_spec(1);
            let (in2, in2_type) = in_spec(2);
            let (in3, in3_type) = in_spec(3);
            let (in4, in4_type) = in_spec(4);
            let (in5, in5_type) = in_spec(5);
            let (out0, out0_type) = match m.outputs.as_slice() {
                [p, ..] => (p.name.clone(), entelechy_ir::port_type_name(&p.ty, structs)),
                [] => (String::new(), String::new()),
            };
            let out_is_image = out0_type == "Image";
            Row::new()
                .int("index", index as i32)
                .bool("valid", true)
                .str("id", id_str)
                .str("category", category)
                .str("domain_expr", domain_expr)
                .int("inputs", m.inputs.len() as i32)
                .int("outputs", m.outputs.len() as i32)
                .bool("out_is_image", out_is_image)
                .str("in0", in0)
                .str("in0_type", in0_type)
                .str("in1", in1)
                .str("in1_type", in1_type)
                .str("in2", in2)
                .str("in2_type", in2_type)
                .str("in3", in3)
                .str("in3_type", in3_type)
                .str("in4", in4)
                .str("in4_type", in4_type)
                .str("in5", in5)
                .str("in5_type", in5_type)
                .str("out0", out0)
                .str("out0_type", out0_type)
        })
        .collect()
}

pub(super) fn sentinel_node_param_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "node": -1,
        "scene_param": -1,
        "name": "",
        "kind": 0,
        "widget": 0,
        "value": 0.0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "w": 0.0,
        "min": 0.0,
        "max": 1.0,
        "step": 0.01,
    })
}

pub(super) fn sentinel_node_param_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("node", -1)
        .int("scene_param", -1)
        .float("max", 1.0)
        .float("step", 0.01)
}

pub(super) fn build_node_params_rows(target: &Session, graph_meta: &CachedGraphMeta) -> Vec<Row> {
    let Some(graph) = target.graph() else {
        return vec![sentinel_node_param_row()];
    };
    let empty_ui = KernelUiMeta::default();
    let scene_param_idx: HashMap<&str, (i32, &Value)> = graph
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| (p.name.as_str(), (i as i32, &p.default)))
        .collect();
    let overrides = target.params();
    let mut rows = Vec::new();
    for (node_idx, node) in graph.nodes.iter().enumerate() {
        let Some(kv) = target.runtime().kernel(&node.kernel) else {
            continue;
        };
        let ui = graph_meta.ui(&node.kernel).unwrap_or(&empty_ui);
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
            let (_, def_val, def_lanes) = unpack_value(&decl.default);
            let (mut min, mut max, mut step) = infer_range(kind, def_val, value, lanes, def_lanes);
            let mut widget: i32 = 0;
            if let Some(pm) = ui.params.get(&decl.name) {
                apply_param_ui_meta(pm, &mut min, &mut max, &mut step, &mut widget);
            }
            let idx = rows.len() as i32;
            rows.push(
                Row::new()
                    .int("index", idx)
                    .bool("valid", true)
                    .int("node", node_idx as i32)
                    .int("scene_param", sp_idx)
                    .str("name", decl.name.clone())
                    .int("kind", kind)
                    .int("widget", widget)
                    .float("value", value)
                    .float("x", lanes[0])
                    .float("y", lanes[1])
                    .float("z", lanes[2])
                    .float("w", lanes[3])
                    .float("min", min)
                    .float("max", max)
                    .float("step", step),
            );
        }
    }
    if rows.is_empty() {
        return vec![sentinel_node_param_row()];
    }
    rows
}

pub(super) fn sentinel_swatch_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "kind": 0,
        "param_index": -1,
        "slot": 0,
        "r": 0.0,
        "g": 0.0,
        "b": 0.0,
        "a": 1.0,
        "icon": 0,
    })
}

pub(super) fn sentinel_swatch_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("param_index", -1)
        .float("a", 1.0)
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

pub(super) fn sentinel_proto_log_seed() -> Json {
    json!({
        "index": -1,
        "valid": false,
        "seq": 0,
        "origin": 0,
        "ok": true,
        "ms": 0.0,
        "op": "",
        "channel": "",
        "req": "",
        "rep": "",
    })
}

pub(super) fn sentinel_proto_log_row() -> Row {
    Row::new()
        .int("index", -1)
        .bool("valid", false)
        .int("seq", 0)
        .int("origin", 0)
        .bool("ok", true)
        .float("ms", 0.0)
        .str("op", "")
        .str("channel", "")
        .str("req", "")
        .str("rep", "")
}

/// Projects recent protocol & disk hot-reload events newest-first (`index = 0` is latest).
pub(super) fn build_proto_log_rows(entries: &VecDeque<ProtoLogEntry>) -> Vec<Row> {
    if entries.is_empty() {
        return vec![sentinel_proto_log_row()];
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
        return (vec![sentinel_swatch_row()], 0);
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
        return (vec![sentinel_swatch_row()], 0);
    }
    (rows, valid_count)
}
