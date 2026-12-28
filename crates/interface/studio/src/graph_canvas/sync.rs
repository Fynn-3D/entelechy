//! Graph topology synchronization (`sync_layout`), port socket metadata
//! extraction, draft-node merging, subgraph auto-folding, and Houdini-style
//! node-to-parameter queries (`inspect_node`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Weak};

use entelechy_graph::{Binding, ParamValue, Source};
use entelechy_session::Session;
use entelechy_stage::PreviewKind;

use super::edit::{
    describe_domain_schema, format_manifest_port_type, normalize_field_type,
    structural_domain_schema_key,
};
use super::layout::{
    collect_node_graph_params, compute_positions, edge_phase, fnv1a_step, short_kernel_name,
    str_phase, subgraph_prefix,
};
use super::{
    CARD_H, GraphCanvas, GraphEdge, GraphItem, GraphLayoutMode, GraphNodeDetail, GraphNodeKind,
    GraphPort, NodeParamEntry, PortDirection,
};

impl GraphCanvas {
    /// Synchronizes graph topology & layout cache with `session`.
    pub fn sync_layout(&mut self, session: &Session) {
        self.observe_scene_changes(session);
        let Some(shared_graph) = session.shared_graph() else {
            self.items.clear();
            self.edges.clear();
            self.foldable_groups.clear();
            self.selected = None;
            self.layout_sig = 0;
            self.cached_graph = None;
            self.invalidate_caches();
            return;
        };

        // O(1) pointer fast-path when graph Arc, layout mode, collapsed set, and drafts are unchanged.
        if self.cached_mode == self.mode
            && self.cached_collapsed_rev == self.collapsed_rev
            && !self.items.is_empty()
            && self
                .cached_graph
                .as_ref()
                .and_then(Weak::upgrade)
                .is_some_and(|prev| Arc::ptr_eq(&prev, &shared_graph))
        {
            return;
        }

        let graph = shared_graph.as_ref();

        // Detect foldable dotted-prefix subgraphs (>=3 nodes sharing a prefix).
        let mut prefix_counts: BTreeMap<String, usize> = BTreeMap::new();
        for n in &graph.nodes {
            let id = n.id.to_string();
            if let Some(pfx) = subgraph_prefix(&id) {
                *prefix_counts.entry(pfx.to_owned()).or_insert(0) += 1;
            }
        }
        let foldable: Vec<String> = prefix_counts
            .iter()
            .filter(|(_, cnt)| **cnt >= 3)
            .map(|(pfx, _)| pfx.clone())
            .collect();
        self.foldable_groups = foldable;

        // Compute topology signature so we only re-run the force solver when structure changes.
        let mut base_sig = 0xcbf2_9ce4_8422_2325u64;
        for b in graph.name.bytes() {
            base_sig = fnv1a_step(base_sig, b);
        }
        base_sig = fnv1a_step(base_sig, graph.nodes.len() as u8);
        for n in &graph.nodes {
            for b in n.id.0.as_bytes() {
                base_sig = fnv1a_step(base_sig, *b);
            }
            for b in n.kernel.to_string().bytes() {
                base_sig = fnv1a_step(base_sig, b);
            }
            for (port, bind) in &n.inputs {
                for b in port.bytes() {
                    base_sig = fnv1a_step(base_sig, b);
                }
                match bind {
                    Binding::Now(src) => {
                        base_sig = fnv1a_step(base_sig, 1);
                        for b in src.to_string().bytes() {
                            base_sig = fnv1a_step(base_sig, b);
                        }
                    }
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        base_sig = fnv1a_step(base_sig, 2);
                        for b in source.to_string().bytes() {
                            base_sig = fnv1a_step(base_sig, b);
                        }
                        for b in initial.to_string().bytes() {
                            base_sig = fnv1a_step(base_sig, b);
                        }
                    }
                }
            }
        }
        for (out_name, src) in &graph.outputs {
            for b in out_name.bytes() {
                base_sig = fnv1a_step(base_sig, b);
            }
            for b in src.to_string().bytes() {
                base_sig = fnv1a_step(base_sig, b);
            }
        }

        // Auto-fold explicit dotted-prefix subgraphs (>=3 nodes sharing a prefix)
        // once per scene so encapsulated helper modules stay sleek by default.
        if self.auto_folded_sig != Some(base_sig) {
            self.auto_folded_sig = Some(base_sig);
            self.collapsed_groups.clear();
            for g in &self.foldable_groups {
                self.collapsed_groups.insert(g.clone());
            }
            self.needs_fit = true;
        }

        let mut full_sig = fnv1a_step(base_sig, self.mode as u8);
        for g in &self.collapsed_groups {
            for b in g.bytes() {
                full_sig = fnv1a_step(full_sig, b);
            }
        }
        for b in self.draft_rev.to_le_bytes() {
            full_sig = fnv1a_step(full_sig, b);
        }
        if full_sig == self.layout_sig && !self.items.is_empty() {
            for it in &mut self.items {
                if it.kind == GraphNodeKind::Draft {
                    if let Some(d) = self.draft_nodes.iter().find(|d| d.id == it.id) {
                        it.base_x = d.world_x;
                        it.base_y = d.world_y;
                        it.x = d.world_x;
                        it.y = d.world_y;
                    }
                } else if let Some(&(ox, oy)) = self.node_offsets.get(&(self.mode, it.id.clone())) {
                    it.x = it.base_x + ox;
                    it.y = it.base_y + oy;
                }
            }
            self.cached_graph = Some(Arc::downgrade(&shared_graph));
            self.cached_mode = self.mode;
            self.cached_collapsed_rev = self.collapsed_rev;
            return;
        }
        self.layout_sig = full_sig;
        self.invalidate_caches();

        let map_vis = |raw: &str, collapsed: &BTreeSet<String>| -> String {
            if raw.starts_with("in:") || raw.starts_with("out:") {
                return raw.to_owned();
            }
            if let Some(pfx) = subgraph_prefix(raw)
                && collapsed.contains(pfx)
            {
                return format!("grp:{pfx}");
            }
            raw.to_owned()
        };

        // Pre-index live node output `(display_ty, structural_norm_ty)` so `out:*`
        // and external inputs inherit exact structural compatibility keys.
        let mut node_out_types: HashMap<(String, String), (String, String)> = HashMap::new();
        let mut ext_inferred_types: HashMap<String, (String, String)> = HashMap::new();
        for n in &graph.nodes {
            let nid = n.id.to_string();
            if let Some(kv) = session.runtime().kernel(&n.kernel) {
                let m = kv.manifest();
                for (o_idx, out) in m.outputs.iter().enumerate() {
                    let pair = format_manifest_port_type(&kv, false, o_idx);
                    node_out_types.insert((nid.clone(), out.name.clone()), pair);
                }
                for (i_idx, inp) in m.inputs.iter().enumerate() {
                    if let Some(bind) = n.inputs.get(&inp.name) {
                        let src = match bind {
                            Binding::Now(s) => s,
                            Binding::Previous { initial, .. } => initial,
                        };
                        if let Source::External(ext) = src {
                            ext_inferred_types
                                .entry(ext.clone())
                                .or_insert_with(|| format_manifest_port_type(&kv, true, i_idx));
                        }
                    }
                }
            }
        }

        let mut items_map: BTreeMap<String, GraphItem> = BTreeMap::new();
        for ext in &graph.externals {
            let id = format!("in:{ext}");
            let phase = str_phase(&id);
            let (ext_ty, norm_ty) = session
                .external(ext)
                .and_then(|h| {
                    let host = session.runtime().host();
                    let dom = host.domain(h).ok()?;
                    let schema = host.schema(h).ok()?;
                    Some((
                        describe_domain_schema(dom, schema),
                        structural_domain_schema_key(dom, schema),
                    ))
                })
                .or_else(|| ext_inferred_types.get(ext).cloned())
                .unwrap_or_else(|| ("*".to_owned(), "*".to_owned()));
            items_map.insert(
                id.clone(),
                GraphItem {
                    id,
                    label: ext.clone(),
                    sub: "input".to_owned(),
                    kind: GraphNodeKind::Input,
                    kernel: String::new(),
                    group_prefix: None,
                    rank: 0,
                    has_memory: false,
                    is_image: norm_ty == "grid<vec4>",
                    is_grad: false,
                    has_stop_grad: false,
                    w: 112.0,
                    h: CARD_H,
                    base_x: 0.0,
                    base_y: 0.0,
                    x: 0.0,
                    y: 0.0,
                    in_ports: Vec::new(),
                    out_ports: vec![GraphPort {
                        name: ext.clone(),
                        ty: ext_ty,
                        norm_ty,
                        direction: PortDirection::Output,
                        bound: true,
                        is_state: false,
                        source_label: None,
                    }],
                    phase,
                },
            );
        }

        // Extract declared wire input ports for placed subgraphs from `.esn` source
        // so folded subgraph cards expose their exact external interface sockets.
        #[cfg(feature = "documents")]
        let scene_text_opt = session.scene_text().ok();
        #[cfg(not(feature = "documents"))]
        let scene_text_opt: Option<String> = None;

        // Pre-index folded subgraph input member names (`grp:<pfx>` -> [(port, src_expr)]).
        let mut subgraph_in_decls: HashMap<String, Vec<(String, String)>> = HashMap::new();
        for pfx in &self.collapsed_groups {
            if let Some(ref txt) = scene_text_opt {
                let members = extract_subgraph_wire_inputs(txt, pfx);
                if !members.is_empty() {
                    subgraph_in_decls.insert(pfx.clone(), members);
                }
            }
        }

        for pfx in &self.collapsed_groups {
            if let Some(&cnt) = prefix_counts.get(pfx) {
                let id = format!("grp:{pfx}");
                let phase = str_phase(&id);
                let dot_pfx = format!("{pfx}.");

                // Inspect child nodes to surface `@tool` identity and clean boundary ports.
                let mut tool_cat: Option<String> = None;
                let mut is_tool_grp = false;
                let mut tool_outputs: Vec<(String, String, String)> = Vec::new();
                for n in &graph.nodes {
                    let nid = n.id.to_string();
                    if !nid.starts_with(&dot_pfx) {
                        continue;
                    }
                    let uim = session.kernel_ui_meta(&n.kernel);
                    if uim.is_tool {
                        is_tool_grp = true;
                        if tool_cat.is_none() {
                            tool_cat = uim.tool_category;
                        }
                        if let Some(kv) = session.runtime().kernel(&n.kernel) {
                            for (o_idx, o) in kv.manifest().outputs.iter().enumerate() {
                                let (disp, norm) = format_manifest_port_type(&kv, false, o_idx);
                                if !tool_outputs.iter().any(|(n, _, _)| n == &o.name) {
                                    tool_outputs.push((o.name.clone(), disp, norm));
                                }
                            }
                        }
                    }
                }

                // Boundary input sockets (from declared subgraph wires or incoming edges).
                let mut in_ports: Vec<GraphPort> = Vec::new();
                if let Some(decls) = subgraph_in_decls.get(pfx) {
                    for (pname, src_expr) in decls {
                        let (ty, norm_ty) =
                            infer_expr_type(src_expr, &node_out_types, &ext_inferred_types)
                                .unwrap_or_else(|| ("Image".to_owned(), "grid<vec4>".to_owned()));
                        in_ports.push(GraphPort {
                            name: pname.clone(),
                            ty,
                            norm_ty,
                            direction: PortDirection::Input,
                            bound: true,
                            is_state: false,
                            source_label: Some(src_expr.clone()),
                        });
                    }
                } else {
                    let mut seen_in = HashSet::new();
                    for n in &graph.nodes {
                        if !n.id.to_string().starts_with(&dot_pfx) {
                            continue;
                        }
                        let kv = session.runtime().kernel(&n.kernel);
                        for (port, bind) in &n.inputs {
                            let src = match bind {
                                Binding::Now(s) => s,
                                Binding::Previous { initial, .. } => initial,
                            };
                            let raw_from = match src {
                                Source::External(e) => format!("in:{e}"),
                                Source::Node { node, .. } => node.to_string(),
                            };
                            if map_vis(&raw_from, &self.collapsed_groups) == id {
                                continue;
                            }
                            if seen_in.insert(port.clone()) {
                                let (ty, norm_ty) = kv
                                    .as_ref()
                                    .and_then(|v| {
                                        v.manifest()
                                            .inputs
                                            .iter()
                                            .enumerate()
                                            .find(|(_, i)| i.name == *port)
                                            .map(|(ii, _)| format_manifest_port_type(v, true, ii))
                                    })
                                    .unwrap_or_else(|| ("*".to_owned(), "*".to_owned()));
                                in_ports.push(GraphPort {
                                    name: port.clone(),
                                    ty,
                                    norm_ty,
                                    direction: PortDirection::Input,
                                    bound: true,
                                    is_state: false,
                                    source_label: Some(src.to_string()),
                                });
                            }
                        }
                    }
                }

                // Boundary output sockets (outgoing external wires + primary `@tool` outputs).
                let mut out_ports: Vec<GraphPort> = Vec::new();
                let mut seen_out = HashSet::new();
                let mut add_out = |name: String, ty: String, norm_ty: String| {
                    if seen_out.insert(name.clone()) {
                        out_ports.push(GraphPort {
                            name,
                            ty,
                            norm_ty,
                            direction: PortDirection::Output,
                            bound: true,
                            is_state: false,
                            source_label: None,
                        });
                    }
                };
                for consumer in &graph.nodes {
                    if consumer.id.to_string().starts_with(&dot_pfx) {
                        continue;
                    }
                    for bind in consumer.inputs.values() {
                        let srcs: [&Source; 2] = match bind {
                            Binding::Now(s) => [s, s],
                            Binding::Previous {
                                source, initial, ..
                            } => [source, initial],
                        };
                        for src in srcs {
                            if let Source::Node { node, port } = src
                                && node.to_string().starts_with(&dot_pfx)
                            {
                                let (ty, norm_ty) = node_out_types
                                    .get(&(node.to_string(), port.clone()))
                                    .cloned()
                                    .unwrap_or_else(|| ("*".to_owned(), "*".to_owned()));
                                add_out(port.clone(), ty, norm_ty);
                            }
                        }
                    }
                }
                for (_, src) in &graph.outputs {
                    if let Source::Node { node, port } = src
                        && node.to_string().starts_with(&dot_pfx)
                    {
                        let (ty, norm_ty) = node_out_types
                            .get(&(node.to_string(), port.clone()))
                            .cloned()
                            .unwrap_or_else(|| ("*".to_owned(), "*".to_owned()));
                        add_out(port.clone(), ty, norm_ty);
                    }
                }
                for (name, ty, norm_ty) in tool_outputs {
                    add_out(name, ty, norm_ty);
                }

                let is_image = out_ports.iter().any(|p| p.norm_ty == "grid<vec4>");
                let sub = if is_tool_grp {
                    match tool_cat.as_deref() {
                        Some(cat) if !cat.is_empty() => format!("@tool · {cat}"),
                        _ => "@tool".to_owned(),
                    }
                } else {
                    format!("{cnt} nodes")
                };

                items_map.insert(
                    id.clone(),
                    GraphItem {
                        id,
                        label: pfx.clone(),
                        sub,
                        kind: GraphNodeKind::Subgraph,
                        kernel: String::new(),
                        group_prefix: Some(pfx.clone()),
                        rank: 1,
                        has_memory: false,
                        is_image,
                        is_grad: false,
                        has_stop_grad: false,
                        w: 120.0,
                        h: CARD_H,
                        base_x: 0.0,
                        base_y: 0.0,
                        x: 0.0,
                        y: 0.0,
                        in_ports,
                        out_ports,
                        phase,
                    },
                );
            }
        }

        for n in &graph.nodes {
            let raw_id = n.id.to_string();
            let vis = map_vis(&raw_id, &self.collapsed_groups);
            if vis.starts_with("grp:") {
                continue;
            }
            let (_, pkind) = entelechy_stage::preview_port_and_kind(session, &n.id);
            let kernel_str = n.kernel.to_string();
            let is_grad =
                graph.adjoint(&n.id).is_some() || kernel_str == entelechy_graph::GRAD_KERNEL;
            let has_stop_grad = session
                .runtime()
                .kernel(&n.kernel)
                .is_some_and(|kv| kv.source().contains("stop_grad("));
            let k_short = if is_grad {
                "grad · d/dx".to_owned()
            } else {
                short_kernel_name(&kernel_str)
            };
            let phase = str_phase(&raw_id);

            let mut in_ports = Vec::new();
            let mut out_ports = Vec::new();
            let mut seen_in = HashSet::new();

            if let Some(kv) = session.runtime().kernel(&n.kernel) {
                let m = kv.manifest();
                for (i_idx, inp) in m.inputs.iter().enumerate() {
                    seen_in.insert(inp.name.clone());
                    let bind = n.inputs.get(&inp.name);
                    let (bound, is_state, source_label) = match bind {
                        Some(Binding::Now(src)) => (true, false, Some(src.to_string())),
                        Some(Binding::Previous { source, .. }) => {
                            (true, true, Some(source.to_string()))
                        }
                        None => (false, false, None),
                    };
                    let (ty, norm_ty) = format_manifest_port_type(&kv, true, i_idx);
                    in_ports.push(GraphPort {
                        name: inp.name.clone(),
                        ty,
                        norm_ty,
                        direction: PortDirection::Input,
                        bound,
                        is_state,
                        source_label,
                    });
                }
                for (o_idx, out) in m.outputs.iter().enumerate() {
                    let (ty, norm_ty) = format_manifest_port_type(&kv, false, o_idx);
                    out_ports.push(GraphPort {
                        name: out.name.clone(),
                        ty,
                        norm_ty,
                        direction: PortDirection::Output,
                        bound: true,
                        is_state: false,
                        source_label: None,
                    });
                }
            }
            for (port, bind) in &n.inputs {
                if seen_in.contains(port) {
                    continue;
                }
                let (is_state, source_label) = match bind {
                    Binding::Now(src) => (false, Some(src.to_string())),
                    Binding::Previous { source, .. } => (true, Some(source.to_string())),
                };
                in_ports.push(GraphPort {
                    name: port.clone(),
                    ty: "*".to_owned(),
                    norm_ty: "*".to_owned(),
                    direction: PortDirection::Input,
                    bound: true,
                    is_state,
                    source_label,
                });
            }

            items_map.insert(
                raw_id.clone(),
                GraphItem {
                    id: raw_id.clone(),
                    label: raw_id,
                    sub: k_short,
                    kind: GraphNodeKind::Node,
                    kernel: kernel_str,
                    group_prefix: None,
                    rank: 1,
                    has_memory: false,
                    is_image: pkind == PreviewKind::Image,
                    is_grad,
                    has_stop_grad,
                    w: 120.0,
                    h: CARD_H,
                    base_x: 0.0,
                    base_y: 0.0,
                    x: 0.0,
                    y: 0.0,
                    in_ports,
                    out_ports,
                    phase,
                },
            );
        }

        for (out_name, src) in &graph.outputs {
            let id = format!("out:{out_name}");
            let phase = str_phase(&id);
            let (out_ty, norm_ty) = match src {
                Source::Node { node, port } => node_out_types
                    .get(&(node.to_string(), port.clone()))
                    .cloned()
                    .unwrap_or_else(|| ("*".to_owned(), "*".to_owned())),
                Source::External(ext) => items_map
                    .get(&format!("in:{ext}"))
                    .and_then(|it| it.out_ports.first())
                    .map(|p| (p.ty.clone(), p.norm_ty.clone()))
                    .unwrap_or_else(|| ("*".to_owned(), "*".to_owned())),
            };
            items_map.insert(
                id.clone(),
                GraphItem {
                    id,
                    label: out_name.clone(),
                    sub: "output".to_owned(),
                    kind: GraphNodeKind::Output,
                    kernel: String::new(),
                    group_prefix: None,
                    rank: 2,
                    has_memory: false,
                    is_image: true,
                    is_grad: false,
                    has_stop_grad: false,
                    w: 108.0,
                    h: CARD_H,
                    base_x: 0.0,
                    base_y: 0.0,
                    x: 0.0,
                    y: 0.0,
                    in_ports: vec![GraphPort {
                        name: out_name.clone(),
                        ty: out_ty,
                        norm_ty,
                        direction: PortDirection::Input,
                        bound: true,
                        is_state: false,
                        source_label: Some(src.to_string()),
                    }],
                    out_ports: Vec::new(),
                    phase,
                },
            );
        }

        // Merge uncommitted canvas draft nodes into visible items.
        for draft in &self.draft_nodes {
            if items_map.contains_key(&draft.id) {
                continue;
            }
            let phase = str_phase(&draft.id);
            let in_ports = draft
                .in_ports
                .iter()
                .enumerate()
                .map(|(idx, (name, ty))| {
                    let b = draft.bound_inputs.get(name);
                    GraphPort {
                        name: name.clone(),
                        ty: ty.clone(),
                        norm_ty: draft.in_norm_ty(idx),
                        direction: PortDirection::Input,
                        bound: b.is_some(),
                        is_state: b.is_some_and(|x| x.is_state),
                        source_label: b.map(|x| x.src_expr.clone()),
                    }
                })
                .collect();
            let out_ports = draft
                .out_ports
                .iter()
                .enumerate()
                .map(|(idx, (name, ty))| GraphPort {
                    name: name.clone(),
                    ty: ty.clone(),
                    norm_ty: draft.out_norm_ty(idx),
                    direction: PortDirection::Output,
                    bound: true,
                    is_state: false,
                    source_label: None,
                })
                .collect();
            items_map.insert(
                draft.id.clone(),
                GraphItem {
                    id: draft.id.clone(),
                    label: draft.id.clone(),
                    sub: format!("draft · {}", draft.sub),
                    kind: GraphNodeKind::Draft,
                    kernel: draft.target_id.clone(),
                    group_prefix: None,
                    rank: 1,
                    has_memory: false,
                    is_image: draft
                        .out_ports
                        .iter()
                        .any(|(_, t)| normalize_field_type(t) == "grid<vec4>"),
                    is_grad: false,
                    has_stop_grad: false,
                    w: 128.0,
                    h: CARD_H,
                    base_x: draft.world_x,
                    base_y: draft.world_y,
                    x: draft.world_x,
                    y: draft.world_y,
                    in_ports,
                    out_ports,
                    phase,
                },
            );
        }

        let per_port_edges = matches!(self.mode, GraphLayoutMode::Flow | GraphLayoutMode::Seed);
        let mut edge_map: BTreeMap<(String, String, String, String, bool), GraphEdge> =
            BTreeMap::new();
        let mut state_nodes: HashSet<String> = HashSet::new();
        let mut push_edge = |raw_from: String,
                             from_port: String,
                             raw_to: String,
                             to_port: String,
                             is_state: bool,
                             is_draft: bool| {
            let from = map_vis(&raw_from, &self.collapsed_groups);
            let to = map_vis(&raw_to, &self.collapsed_groups);
            if is_state {
                state_nodes.insert(from.clone());
                state_nodes.insert(to.clone());
            }
            if (from == to && (from.starts_with("grp:") || !is_state))
                || !items_map.contains_key(&from)
                || !items_map.contains_key(&to)
            {
                return;
            }
            // Remap incoming edge port names on folded subgraphs to their declared
            // `.esn` boundary port so multiple internal consumers share one clean wire.
            let mapped_to_port = if let Some(pfx) = to.strip_prefix("grp:")
                && let Some(decls) = subgraph_in_decls.get(pfx)
            {
                let src_dot = if let Some(ext) = from.strip_prefix("in:") {
                    ext.to_owned()
                } else if let Some(fpfx) = from.strip_prefix("grp:") {
                    format!("{fpfx}.{from_port}")
                } else {
                    format!("{from}.{from_port}")
                };
                decls
                    .iter()
                    .find(|(_, expr)| expr == &src_dot)
                    .or_else(|| decls.first())
                    .map(|(pname, _)| pname.clone())
                    .unwrap_or(to_port)
            } else {
                to_port
            };
            let to_port = mapped_to_port;
            let (k_fp, k_tp, k_st) = if per_port_edges {
                (from_port.clone(), to_port.clone(), is_state)
            } else {
                (String::new(), String::new(), false)
            };
            let key = (from.clone(), k_fp.clone(), to.clone(), k_tp.clone(), k_st);
            if let Some(prev) = edge_map.get_mut(&key) {
                prev.count += 1;
                if !is_state {
                    prev.state = false;
                }
            } else {
                let phase = edge_phase(&from, &to);
                edge_map.insert(
                    key,
                    GraphEdge {
                        from,
                        from_port,
                        to,
                        to_port,
                        state: is_state,
                        is_draft,
                        count: 1,
                        from_idx: 0,
                        to_idx: 0,
                        phase,
                    },
                );
            }
        };

        let source_raw = |src: &Source| -> (String, String) {
            match src {
                Source::External(name) => (format!("in:{name}"), name.clone()),
                Source::Node { node, port } => (node.to_string(), port.clone()),
            }
        };

        for n in &graph.nodes {
            let dst = n.id.to_string();
            for (to_port, bind) in &n.inputs {
                match bind {
                    Binding::Now(src) => {
                        let (from, fp) = source_raw(src);
                        push_edge(from, fp, dst.clone(), to_port.clone(), false, false);
                    }
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        let (from_s, fp_s) = source_raw(source);
                        push_edge(from_s, fp_s, dst.clone(), to_port.clone(), true, false);
                        let (from_i, fp_i) = source_raw(initial);
                        push_edge(from_i, fp_i, dst.clone(), to_port.clone(), false, false);
                    }
                }
            }
        }
        for (out_name, src) in &graph.outputs {
            let (from, fp) = source_raw(src);
            push_edge(
                from,
                fp,
                format!("out:{out_name}"),
                out_name.clone(),
                false,
                false,
            );
        }

        // Draft input wires and queued downstream wires.
        for draft in &self.draft_nodes {
            for (to_port, bind) in &draft.bound_inputs {
                push_edge(
                    bind.src_node.clone(),
                    bind.src_port.clone(),
                    draft.id.clone(),
                    to_port.clone(),
                    bind.is_state,
                    true,
                );
            }
            for (dst_node, dst_port, draft_out) in &draft.deferred_outs {
                push_edge(
                    draft.id.clone(),
                    draft_out.clone(),
                    dst_node.clone(),
                    dst_port.clone(),
                    false,
                    true,
                );
            }
        }

        let mut edges: Vec<GraphEdge> = edge_map.into_values().collect();

        // Topological rank relaxation (24 passes) on non-state, non-draft edges.
        for _ in 0..24 {
            let mut changed = false;
            for e in &edges {
                if e.state || e.is_draft {
                    continue;
                }
                let ra = items_map.get(&e.from).map(|i| i.rank).unwrap_or(0);
                if let Some(b) = items_map.get_mut(&e.to)
                    && b.rank <= ra
                {
                    b.rank = (ra + 1).min(24);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Pull un-fed initializers right before their first consumer.
        let fed: HashSet<&str> = edges
            .iter()
            .filter(|e| !e.state && !e.is_draft)
            .map(|e| e.to.as_str())
            .collect();
        let all_ids: Vec<String> = items_map.keys().cloned().collect();
        for _ in 0..3 {
            for id in &all_ids {
                let kind = items_map[id].kind;
                if matches!(kind, GraphNodeKind::Input | GraphNodeKind::Draft)
                    || fed.contains(id.as_str())
                {
                    continue;
                }
                let min_reader = edges
                    .iter()
                    .filter(|e| !e.state && !e.is_draft && e.from == *id)
                    .filter_map(|e| items_map.get(&e.to).map(|i| i.rank))
                    .min();
                if let Some(r) = min_reader
                    && let Some(it) = items_map.get_mut(id)
                {
                    it.rank = r.saturating_sub(1);
                }
            }
        }

        let max_node_rank = items_map
            .values()
            .filter(|i| matches!(i.kind, GraphNodeKind::Node | GraphNodeKind::Subgraph))
            .map(|i| i.rank)
            .max()
            .unwrap_or(1);

        let mut items: Vec<GraphItem> = items_map.into_values().collect();
        for it in &mut items {
            if it.kind == GraphNodeKind::Output {
                it.rank = max_node_rank + 1;
            }
            it.has_memory = state_nodes.contains(&it.id);
            let lbl_chars = it.label.chars().count().min(18) as f32;
            let sub_chars = it.sub.chars().count().min(20) as f32;
            let base_w = (lbl_chars * 6.5 + 22.0).max(sub_chars * 6.0 + 18.0);
            match self.mode {
                GraphLayoutMode::Flow => {
                    let max_in_c = it
                        .in_ports
                        .iter()
                        .map(|p| p.name.chars().count().min(10))
                        .max()
                        .unwrap_or(0) as f32;
                    let max_out_c = it
                        .out_ports
                        .iter()
                        .map(|p| p.name.chars().count().min(10))
                        .max()
                        .unwrap_or(0) as f32;
                    let port_w = if max_in_c > 0.0 || max_out_c > 0.0 {
                        (max_in_c + max_out_c) * 5.8 + 26.0
                    } else {
                        0.0
                    };
                    it.w = base_w.max(port_w).clamp(104.0, 188.0);
                    let rows = it.in_ports.len().max(it.out_ports.len());
                    it.h = match rows {
                        0 => CARD_H,
                        1 => 40.0,
                        n => 26.0 + n as f32 * 13.0 + 4.0,
                    };
                }
                GraphLayoutMode::Seed => {
                    let sockets = it.in_ports.len().max(it.out_ports.len()) as f32;
                    let socket_w = if sockets > 1.0 {
                        sockets * 22.0 + 20.0
                    } else {
                        0.0
                    };
                    it.w = base_w.max(socket_w).clamp(96.0, 184.0);
                    it.h = CARD_H;
                }
                GraphLayoutMode::Nebula | GraphLayoutMode::Ring => {
                    it.w = base_w.clamp(92.0, 168.0);
                    it.h = CARD_H;
                }
            }
        }

        // Pre-resolve integer item indices on every edge for O(1) rendering lookups.
        let idx_map: HashMap<&str, usize> = items
            .iter()
            .enumerate()
            .map(|(i, it)| (it.id.as_str(), i))
            .collect();
        edges.retain_mut(|e| {
            let (Some(&fi), Some(&ti)) = (idx_map.get(e.from.as_str()), idx_map.get(e.to.as_str()))
            else {
                return false;
            };
            e.from_idx = fi;
            e.to_idx = ti;
            true
        });

        // Compute automatic layout for committed items while keeping drafts pinned where placed.
        let draft_positions: HashMap<String, (f32, f32)> = self
            .draft_nodes
            .iter()
            .map(|d| (d.id.clone(), (d.world_x, d.world_y)))
            .collect();
        compute_positions(&mut items, &edges, self.mode);
        for it in &mut items {
            if let Some(&(wx, wy)) = draft_positions.get(&it.id) {
                it.base_x = wx;
                it.base_y = wy;
                it.x = wx;
                it.y = wy;
                continue;
            }
            if let Some((wx, wy)) = self.pending_drop_pos.remove(&it.id) {
                let off = (wx - it.base_x, wy - it.base_y);
                self.node_offsets.insert((self.mode, it.id.clone()), off);
                it.x = wx;
                it.y = wy;
                continue;
            }
            let (ox, oy) = self
                .node_offsets
                .get(&(self.mode, it.id.clone()))
                .copied()
                .unwrap_or((0.0, 0.0));
            it.x = it.base_x + ox;
            it.y = it.base_y + oy;
        }

        // Drop stale selection entries if nodes disappeared after compose.
        self.selected_set
            .retain(|id| items.iter().any(|i| i.id == *id));
        if let Some(sel) = &self.selected
            && !items.iter().any(|i| i.id == *sel)
        {
            self.selected = self.selected_set.iter().next().cloned();
        }

        self.items = items;
        self.edges = edges;
        self.cached_graph = Some(Arc::downgrade(&shared_graph));
        self.cached_mode = self.mode;
        self.cached_collapsed_rev = self.collapsed_rev;
    }

    /// Queries Houdini-style node details (bound editable `GraphParam`s, kernel
    /// manifest params, ports, generation, GPU ms) for `visible_id`.
    pub fn inspect_node(
        &self,
        session: &Session,
        visible_id: &str,
        gpu_timings: &[(String, f64)],
    ) -> Option<GraphNodeDetail> {
        let item = self.items.iter().find(|i| i.id == visible_id)?;
        if item.kind == GraphNodeKind::Draft {
            let draft = self.draft_nodes.iter().find(|d| d.id == visible_id)?;
            let inputs = draft
                .in_ports
                .iter()
                .map(|(p, ty)| {
                    let label = draft
                        .bound_inputs
                        .get(p)
                        .map(|b| b.src_expr.clone())
                        .unwrap_or_else(|| format!("<unconnected: {ty}>"));
                    (p.clone(), label, false)
                })
                .collect();
            let outputs = draft
                .out_ports
                .iter()
                .map(|(p, ty)| format!("{p}: {ty}"))
                .collect();
            let literal_params = draft
                .params
                .iter()
                .map(|(n, _, def)| (n.clone(), def.clone()))
                .collect();
            return Some(GraphNodeDetail {
                id: item.id.clone(),
                kind: GraphNodeKind::Draft,
                kernel: Some(draft.target_id.clone()),
                doc: draft.doc.as_deref().and_then(first_doc_line),
                generation: None,
                gpu_ms: None,
                preview_kind: PreviewKind::Other,
                graph_params: Vec::new(),
                literal_params,
                node_params: Vec::new(),
                inputs,
                outputs,
                child_nodes: Vec::new(),
                is_state_holder: false,
                reads_input: false,
                tool_annotated: false,
                tool_category: None,
                param_ui_meta: BTreeMap::new(),
                state_ports: Vec::new(),
                suggested_state_loop: None,
                live_palette: None,
                live_toolbox: None,
            });
        }

        let graph = session.graph()?;
        let declared_param_order: Vec<&str> =
            graph.params.iter().map(|p| p.name.as_str()).collect();
        let declared_set: HashSet<&str> = declared_param_order.iter().copied().collect();

        match item.kind {
            GraphNodeKind::Node => {
                let node = graph.nodes.iter().find(|n| &*n.id.0 == visible_id)?;
                let mut bound_set: HashSet<String> = HashSet::new();
                collect_node_graph_params(node, &declared_set, &mut bound_set);
                let graph_params: Vec<String> = declared_param_order
                    .iter()
                    .filter(|p| bound_set.contains(**p))
                    .map(|p| (*p).to_owned())
                    .collect();

                let mut literal_params: Vec<(String, String)> = Vec::new();
                let mut node_params: Vec<NodeParamEntry> = Vec::new();
                let mut seen_kparams: HashSet<String> = HashSet::new();
                for (k, v) in &node.params {
                    seen_kparams.insert(k.clone());
                    if let ParamValue::Literal(val) = v {
                        literal_params.push((k.clone(), format!("{val}")));
                    }
                }
                let kv = session.runtime().kernel(&node.kernel);
                let mut ui_meta = session.kernel_ui_meta(&node.kernel);
                let doc = kv
                    .as_ref()
                    .and_then(|v| extract_kernel_doc_summary(v.source()));
                let generation = kv.as_ref().map(|v| v.generation().0);
                let reads_input = kv.as_ref().is_some_and(|v| {
                    v.manifest()
                        .requires
                        .iter()
                        .any(|c| c.name() == "input.read")
                });
                let mut outputs = Vec::new();
                if let Some(kv) = &kv {
                    let manifest = kv.manifest();
                    for p in &manifest.params {
                        let p_meta = ui_meta.params.get(&p.name).cloned().unwrap_or_default();
                        match node.params.get(&p.name) {
                            Some(ParamValue::Graph(gname)) => {
                                // Already surfaced as an editable scene `GraphParam` above;
                                // alias UI metadata under the scene param name too.
                                if gname != &p.name {
                                    ui_meta
                                        .params
                                        .entry(gname.clone())
                                        .or_insert_with(|| p_meta.clone());
                                }
                            }
                            Some(ParamValue::Literal(val)) => {
                                let typed =
                                    val.shaped_like(&p.default).unwrap_or_else(|| val.clone());
                                node_params.push(NodeParamEntry {
                                    name: p.name.clone(),
                                    ty: format!("{}", p.ty),
                                    value: typed,
                                    default: p.default.clone(),
                                    is_overridden: true,
                                    ui_meta: p_meta,
                                });
                            }
                            None => {
                                literal_params.push((p.name.clone(), format!("{}", p.default)));
                                node_params.push(NodeParamEntry {
                                    name: p.name.clone(),
                                    ty: format!("{}", p.ty),
                                    value: p.default.clone(),
                                    default: p.default.clone(),
                                    is_overridden: false,
                                    ui_meta: p_meta,
                                });
                            }
                        }
                    }
                    for (o_idx, o) in manifest.outputs.iter().enumerate() {
                        let (disp, _) = format_manifest_port_type(kv, false, o_idx);
                        outputs.push(format!("{}: {disp}", o.name));
                    }
                }
                // Preserve any literal override whose parameter wasn't listed in manifest.
                for (k, v) in &node.params {
                    if let ParamValue::Literal(val) = v
                        && !node_params.iter().any(|np| np.name == *k)
                    {
                        node_params.push(NodeParamEntry {
                            name: k.clone(),
                            ty: val
                                .ty()
                                .map(|t| t.to_string())
                                .unwrap_or_else(|| "Value".to_owned()),
                            value: val.clone(),
                            default: val.clone(),
                            is_overridden: true,
                            ui_meta: ui_meta.params.get(k).cloned().unwrap_or_default(),
                        });
                    }
                }
                let _ = seen_kparams;

                let mut state_ports: Vec<(String, String)> = Vec::new();
                let inputs: Vec<(String, String, bool)> = node
                    .inputs
                    .iter()
                    .map(|(port, bind)| match bind {
                        Binding::Now(src) => (port.clone(), src.to_string(), false),
                        Binding::Previous { source, .. } => {
                            if let Source::Node { node: sn, port: sp } = source {
                                let pair = (sn.to_string(), sp.clone());
                                if !state_ports.contains(&pair) {
                                    state_ports.push(pair);
                                }
                            }
                            (port.clone(), source.to_string(), true)
                        }
                    })
                    .collect();
                let gpu_ms = gpu_timings
                    .iter()
                    .find(|(n, _)| n == visible_id)
                    .map(|(_, ms)| *ms);
                let (_, preview_kind) = entelechy_stage::preview_port_and_kind(session, &node.id);

                let live_palette = ui_meta
                    .palette_input
                    .as_ref()
                    .and_then(|(in_port, kparam)| {
                        let target_param = match node.params.get(kparam) {
                            Some(ParamValue::Graph(gname)) => gname.clone(),
                            _ => kparam.clone(),
                        };
                        let bind = node.inputs.get(in_port)?;
                        let src = match bind {
                            Binding::Now(s) => s,
                            Binding::Previous { source, .. } => source,
                        };
                        let Source::Node { node: sn, port: sp } = src else {
                            return None;
                        };
                        let colors = session.read_palette_rows(sn, sp);
                        (!colors.is_empty()).then_some((target_param, colors))
                    });
                let live_toolbox = ui_meta
                    .toolbox_input
                    .as_ref()
                    .and_then(|(in_port, kparam)| {
                        let target_param = match node.params.get(kparam) {
                            Some(ParamValue::Graph(gname)) => gname.clone(),
                            _ => kparam.clone(),
                        };
                        let bind = node.inputs.get(in_port)?;
                        let src = match bind {
                            Binding::Now(s) => s,
                            Binding::Previous { source, .. } => source,
                        };
                        let Source::Node { node: sn, port: sp } = src else {
                            return None;
                        };
                        let slots = session.read_toolbox_rows(sn, sp);
                        (!slots.is_empty()).then_some((target_param, slots))
                    });

                let suggested_state_loop = if state_ports.is_empty() {
                    self.suggest_self_loop_ports(visible_id, None)
                } else {
                    None
                };

                Some(GraphNodeDetail {
                    id: item.id.clone(),
                    kind: GraphNodeKind::Node,
                    kernel: Some(node.kernel.to_string()),
                    doc,
                    generation,
                    gpu_ms,
                    preview_kind,
                    graph_params,
                    literal_params,
                    node_params,
                    inputs,
                    outputs,
                    child_nodes: Vec::new(),
                    is_state_holder: item.has_memory,
                    reads_input,
                    tool_annotated: ui_meta.is_tool,
                    tool_category: ui_meta.tool_category,
                    param_ui_meta: ui_meta.params,
                    state_ports,
                    suggested_state_loop,
                    live_palette,
                    live_toolbox,
                })
            }
            GraphNodeKind::Subgraph => {
                let pfx = item.group_prefix.as_deref()?;
                let dot_pfx = format!("{pfx}.");
                let mut bound_set: HashSet<String> = HashSet::new();
                let mut children = Vec::new();
                let mut sum_ms = 0.0;
                let mut any_ms = false;
                let mut reads_input = false;
                let mut tool_annotated = false;
                let mut tool_category: Option<String> = None;
                let mut primary_kernel: Option<String> = None;
                let mut primary_doc: Option<String> = None;
                let mut primary_gen: Option<u64> = None;
                let mut param_ui_meta: BTreeMap<String, entelechy_session::ParamUiMeta> =
                    BTreeMap::new();
                let mut state_ports: Vec<(String, String)> = Vec::new();
                let mut live_palette: Option<(String, Vec<[u8; 3]>)> = None;
                let mut live_toolbox: Option<(String, Vec<[i32; 4]>)> = None;

                for node in &graph.nodes {
                    let nid = node.id.to_string();
                    if !nid.starts_with(&dot_pfx) {
                        continue;
                    }
                    collect_node_graph_params(node, &declared_set, &mut bound_set);
                    if let Some((_, ms)) = gpu_timings.iter().find(|(n, _)| n == &nid) {
                        sum_ms += *ms;
                        any_ms = true;
                    }
                    let kv = session.runtime().kernel(&node.kernel);
                    let child_ui = session.kernel_ui_meta(&node.kernel);
                    if kv.as_ref().is_some_and(|v| {
                        v.manifest()
                            .requires
                            .iter()
                            .any(|c| c.name() == "input.read")
                    }) {
                        reads_input = true;
                    }
                    // Merge parameter UI metadata (explicit `@tool` child takes precedence).
                    for (kname, pmeta) in &child_ui.params {
                        let target_name = match node.params.get(kname) {
                            Some(ParamValue::Graph(gname)) => gname.clone(),
                            _ => kname.clone(),
                        };
                        if child_ui.is_tool {
                            param_ui_meta.insert(target_name, pmeta.clone());
                        } else {
                            param_ui_meta
                                .entry(target_name)
                                .or_insert_with(|| pmeta.clone());
                        }
                    }
                    if child_ui.is_tool {
                        tool_annotated = true;
                        if tool_category.is_none() {
                            tool_category = child_ui.tool_category;
                        }
                        if primary_kernel.is_none() {
                            primary_kernel = Some(node.kernel.to_string());
                            primary_doc = kv
                                .as_ref()
                                .and_then(|v| extract_kernel_doc_summary(v.source()));
                            primary_gen = kv.as_ref().map(|v| v.generation().0);
                        }
                    }
                    if live_palette.is_none()
                        && let Some((in_port, kparam)) = &child_ui.palette_input
                        && let Some(bind) = node.inputs.get(in_port)
                    {
                        let target_param = match node.params.get(kparam) {
                            Some(ParamValue::Graph(gname)) => gname.clone(),
                            _ => kparam.clone(),
                        };
                        let src = match bind {
                            Binding::Now(s) => s,
                            Binding::Previous { source, .. } => source,
                        };
                        if let Source::Node { node: sn, port: sp } = src {
                            let colors = session.read_palette_rows(sn, sp);
                            if !colors.is_empty() {
                                live_palette = Some((target_param, colors));
                            }
                        }
                    }
                    if live_toolbox.is_none()
                        && let Some((in_port, kparam)) = &child_ui.toolbox_input
                        && let Some(bind) = node.inputs.get(in_port)
                    {
                        let target_param = match node.params.get(kparam) {
                            Some(ParamValue::Graph(gname)) => gname.clone(),
                            _ => kparam.clone(),
                        };
                        let src = match bind {
                            Binding::Now(s) => s,
                            Binding::Previous { source, .. } => source,
                        };
                        if let Source::Node { node: sn, port: sp } = src {
                            let slots = session.read_toolbox_rows(sn, sp);
                            if !slots.is_empty() {
                                live_toolbox = Some((target_param, slots));
                            }
                        }
                    }
                    for bind in node.inputs.values() {
                        if let Binding::Previous {
                            source: Source::Node { node: sn, port: sp },
                            ..
                        } = bind
                        {
                            let pair = (sn.to_string(), sp.clone());
                            if !state_ports.contains(&pair) {
                                state_ports.push(pair);
                            }
                        }
                    }
                    children.push(nid);
                }
                let graph_params: Vec<String> = declared_param_order
                    .iter()
                    .filter(|p| bound_set.contains(**p))
                    .map(|p| (*p).to_owned())
                    .collect();
                let inputs = item
                    .in_ports
                    .iter()
                    .map(|p| {
                        (
                            p.name.clone(),
                            p.source_label.clone().unwrap_or_else(|| p.ty.clone()),
                            p.is_state,
                        )
                    })
                    .collect();
                let outputs = item
                    .out_ports
                    .iter()
                    .map(|p| format!("{}: {}", p.name, p.ty))
                    .collect();
                Some(GraphNodeDetail {
                    id: item.id.clone(),
                    kind: GraphNodeKind::Subgraph,
                    kernel: primary_kernel,
                    doc: primary_doc,
                    generation: primary_gen,
                    gpu_ms: any_ms.then_some(sum_ms),
                    preview_kind: if item.is_image {
                        PreviewKind::Image
                    } else {
                        PreviewKind::Other
                    },
                    graph_params,
                    literal_params: Vec::new(),
                    node_params: Vec::new(),
                    inputs,
                    outputs,
                    child_nodes: children,
                    is_state_holder: item.has_memory,
                    reads_input,
                    tool_annotated,
                    tool_category,
                    param_ui_meta,
                    state_ports,
                    suggested_state_loop: None,
                    live_palette,
                    live_toolbox,
                })
            }
            GraphNodeKind::Input | GraphNodeKind::Output => {
                let mut inputs = Vec::new();
                if item.kind == GraphNodeKind::Output
                    && let Some((_, src)) = graph
                        .outputs
                        .iter()
                        .find(|(name, _)| format!("out:{name}") == visible_id)
                {
                    inputs.push(("result".to_owned(), src.to_string(), false));
                }
                Some(GraphNodeDetail {
                    id: item.id.clone(),
                    kind: item.kind,
                    kernel: None,
                    doc: None,
                    generation: None,
                    gpu_ms: None,
                    preview_kind: if item.kind == GraphNodeKind::Output {
                        PreviewKind::Image
                    } else {
                        PreviewKind::Other
                    },
                    graph_params: Vec::new(),
                    literal_params: Vec::new(),
                    node_params: Vec::new(),
                    inputs,
                    outputs: Vec::new(),
                    child_nodes: Vec::new(),
                    is_state_holder: false,
                    reads_input: false,
                    tool_annotated: false,
                    tool_category: None,
                    param_ui_meta: BTreeMap::new(),
                    state_ports: Vec::new(),
                    suggested_state_loop: None,
                    live_palette: None,
                    live_toolbox: None,
                })
            }
            GraphNodeKind::Draft => unreachable!("handled above"),
        }
    }
}

/// Extracts the first non-empty trimmed line of a doc string for 1-line UI slots.
pub(super) fn first_doc_line(doc: &str) -> Option<String> {
    doc.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(str::to_owned)
}

/// Extracts a concise single-line summary from leading `///` doc comments
/// directly above a `kernel ...` declaration in `.ent` source text.
pub(super) fn extract_kernel_doc_summary(source: &str) -> Option<String> {
    let mut doc_lines: Vec<&str> = Vec::new();
    let mut found_kernel = false;
    for line in source.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("///") {
            doc_lines.push(rest.trim());
        } else if trimmed.starts_with('@') {
            // Declarative annotations (`@tool`, `@param(...)`) sit between
            // leading `///` docs and the `kernel` declaration.
        } else if let Some(after) = trimmed.strip_prefix("kernel")
            && (after.is_empty()
                || after.starts_with(' ')
                || after.starts_with('\t')
                || after.starts_with('{'))
        {
            found_kernel = true;
            break;
        } else {
            doc_lines.clear();
        }
    }
    if !found_kernel {
        return None;
    }
    let joined: String = doc_lines
        .into_iter()
        .take_while(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let clean = joined.trim();
    if clean.is_empty() {
        None
    } else {
        Some(clean.to_owned())
    }
}

/// Extracts `(port_name, src_expr)` wire bindings from a top-level
/// `node <name>: graph "..." { ... }` block in `.esn` source text.
fn extract_subgraph_wire_inputs(scene_text: &str, node_name: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let header_pat = format!("node {node_name}:");
    let Some(start) = scene_text.find(&header_pat) else {
        return out;
    };
    let rest = &scene_text[start..];
    let Some(open) = rest.find('{') else {
        return out;
    };
    let body = &rest[open + 1..];
    let mut depth = 1usize;
    let mut end_idx = body.len();
    for (i, ch) in body.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end_idx = i;
                    break;
                }
            }
            _ => {}
        }
    }
    for stmt in body[..end_idx].split(';') {
        let s = stmt.trim();
        let (lhs, rhs) = if let Some((l, r)) = s.split_once("<-") {
            (l.trim(), r.trim())
        } else if let Some((l, r)) = s.split_once("<~") {
            let src = r.split("from").next().unwrap_or(r).trim();
            (l.trim(), src)
        } else {
            continue;
        };
        if !lhs.is_empty()
            && !rhs.is_empty()
            && lhs.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            out.push((lhs.to_owned(), rhs.to_owned()));
        }
    }
    out
}

/// Infers a Field `(display_type, structural_norm_key)` for an `.esn` source
/// expression (`node.port` or `ext`).
fn infer_expr_type(
    src_expr: &str,
    node_out_types: &HashMap<(String, String), (String, String)>,
    ext_inferred_types: &HashMap<String, (String, String)>,
) -> Option<(String, String)> {
    if let Some((n, p)) = entelechy_graph::split_port(src_expr) {
        let node_name = n.to_string();
        if let Some(ty) = node_out_types.get(&(node_name.clone(), p.clone())) {
            return Some(ty.clone());
        }
        let dot_pfx = format!("{node_name}.");
        for ((nid, pname), ty) in node_out_types {
            if nid.starts_with(&dot_pfx) && pname == &p {
                return Some(ty.clone());
            }
        }
        None
    } else {
        ext_inferred_types.get(src_expr).cloned()
    }
}
