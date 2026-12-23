//! Graph topology synchronization (`sync_layout`), subgraph auto-folding, and
//! Houdini-style node-to-parameter queries (`inspect_node`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Weak};

use entelechy_graph::{Binding, ParamValue, Source};
use entelechy_session::Session;
use entelechy_session::play::PreviewKind;

use super::layout::{
    collect_node_graph_params, compute_positions, edge_phase, fnv1a_step, short_kernel_name,
    str_phase, subgraph_prefix,
};
use super::{CARD_H, GraphCanvas, GraphEdge, GraphItem, GraphNodeDetail, GraphNodeKind};

impl GraphCanvas {
    /// Synchronizes graph topology & layout cache with `session`.
    pub fn sync_layout(&mut self, session: &Session) {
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

        // O(1) pointer fast-path when graph Arc, layout mode, and collapsed set are unchanged.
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
                base_sig = fnv1a_step(
                    base_sig,
                    match bind {
                        Binding::Now(_) => 1,
                        Binding::Previous { .. } => 2,
                    },
                );
            }
        }
        for (out_name, _) in &graph.outputs {
            for b in out_name.bytes() {
                base_sig = fnv1a_step(base_sig, b);
            }
        }

        // Auto-fold large scenes (>20 nodes) once per scene so the initial constellation stays clean.
        if self.auto_folded_sig != Some(base_sig) {
            self.auto_folded_sig = Some(base_sig);
            self.collapsed_groups.clear();
            if graph.nodes.len() > 20 {
                for g in &self.foldable_groups {
                    self.collapsed_groups.insert(g.clone());
                }
            }
            self.needs_fit = true;
        }

        let mut full_sig = fnv1a_step(base_sig, self.mode as u8);
        for g in &self.collapsed_groups {
            for b in g.bytes() {
                full_sig = fnv1a_step(full_sig, b);
            }
        }
        if full_sig == self.layout_sig && !self.items.is_empty() {
            for it in &mut self.items {
                if let Some(&(ox, oy)) = self.node_offsets.get(&(self.mode, it.id.clone())) {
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

        let mut items_map: BTreeMap<String, GraphItem> = BTreeMap::new();
        for ext in &graph.externals {
            let id = format!("in:{ext}");
            let phase = str_phase(&id);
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
                    is_image: false,
                    w: 112.0,
                    h: CARD_H,
                    base_x: 0.0,
                    base_y: 0.0,
                    x: 0.0,
                    y: 0.0,
                    phase,
                },
            );
        }

        for pfx in &self.collapsed_groups {
            if let Some(&cnt) = prefix_counts.get(pfx) {
                let id = format!("grp:{pfx}");
                let phase = str_phase(&id);
                items_map.insert(
                    id.clone(),
                    GraphItem {
                        id,
                        label: format!("[+] {pfx}"),
                        sub: format!("{cnt} nodes"),
                        kind: GraphNodeKind::Subgraph,
                        kernel: String::new(),
                        group_prefix: Some(pfx.clone()),
                        rank: 1,
                        has_memory: false,
                        is_image: false,
                        w: 120.0,
                        h: CARD_H,
                        base_x: 0.0,
                        base_y: 0.0,
                        x: 0.0,
                        y: 0.0,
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
            let (_, pkind) = entelechy_session::play::preview_port_and_kind(session, &n.id);
            let kernel_str = n.kernel.to_string();
            let k_short = short_kernel_name(&kernel_str);
            let phase = str_phase(&raw_id);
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
                    w: 120.0,
                    h: CARD_H,
                    base_x: 0.0,
                    base_y: 0.0,
                    x: 0.0,
                    y: 0.0,
                    phase,
                },
            );
        }

        for (out_name, _) in &graph.outputs {
            let id = format!("out:{out_name}");
            let phase = str_phase(&id);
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
                    w: 108.0,
                    h: CARD_H,
                    base_x: 0.0,
                    base_y: 0.0,
                    x: 0.0,
                    y: 0.0,
                    phase,
                },
            );
        }

        let mut edge_map: BTreeMap<(String, String), GraphEdge> = BTreeMap::new();
        let mut state_nodes: HashSet<String> = HashSet::new();
        let mut push_edge = |raw_from: String, raw_to: String, is_state: bool| {
            let from = map_vis(&raw_from, &self.collapsed_groups);
            let to = map_vis(&raw_to, &self.collapsed_groups);
            if is_state {
                state_nodes.insert(from.clone());
                state_nodes.insert(to.clone());
            }
            if (from == to && !is_state)
                || !items_map.contains_key(&from)
                || !items_map.contains_key(&to)
            {
                return;
            }
            let key = (from.clone(), to.clone());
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
                        to,
                        state: is_state,
                        count: 1,
                        from_idx: 0,
                        to_idx: 0,
                        phase,
                    },
                );
            }
        };

        let source_raw = |src: &Source| -> String {
            match src {
                Source::External(name) => format!("in:{name}"),
                Source::Node { node, .. } => node.to_string(),
            }
        };

        for n in &graph.nodes {
            let dst = n.id.to_string();
            for bind in n.inputs.values() {
                match bind {
                    Binding::Now(src) => push_edge(source_raw(src), dst.clone(), false),
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        push_edge(source_raw(source), dst.clone(), true);
                        push_edge(source_raw(initial), dst.clone(), false);
                    }
                }
            }
        }
        for (out_name, src) in &graph.outputs {
            push_edge(source_raw(src), format!("out:{out_name}"), false);
        }

        let mut edges: Vec<GraphEdge> = edge_map.into_values().collect();

        // Topological rank relaxation (24 passes) on non-state edges.
        for _ in 0..24 {
            let mut changed = false;
            for e in &edges {
                if e.state {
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
            .filter(|e| !e.state)
            .map(|e| e.to.as_str())
            .collect();
        let all_ids: Vec<String> = items_map.keys().cloned().collect();
        for _ in 0..3 {
            for id in &all_ids {
                let kind = items_map[id].kind;
                if kind == GraphNodeKind::Input || fed.contains(id.as_str()) {
                    continue;
                }
                let min_reader = edges
                    .iter()
                    .filter(|e| !e.state && e.from == *id)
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
            it.w = (lbl_chars * 6.5 + 22.0)
                .max(sub_chars * 6.0 + 18.0)
                .clamp(92.0, 168.0);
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

        compute_positions(&mut items, &edges, self.mode);
        for it in &mut items {
            let (ox, oy) = self
                .node_offsets
                .get(&(self.mode, it.id.clone()))
                .copied()
                .unwrap_or((0.0, 0.0));
            it.x = it.base_x + ox;
            it.y = it.base_y + oy;
        }

        // Drop stale selection if node disappeared after compose.
        if let Some(sel) = &self.selected
            && !items.iter().any(|i| i.id == *sel)
        {
            self.selected = None;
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
        let graph = session.graph()?;
        let item = self.items.iter().find(|i| i.id == visible_id)?;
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
                let mut seen_kparams: HashSet<String> = HashSet::new();
                for (k, v) in &node.params {
                    seen_kparams.insert(k.clone());
                    if let ParamValue::Literal(val) = v {
                        literal_params.push((k.clone(), format!("{val}")));
                    }
                }
                let kv = session.runtime().kernel(&node.kernel);
                let generation = kv.as_ref().map(|v| v.generation().0);
                let mut outputs = Vec::new();
                if let Some(kv) = &kv {
                    let manifest = kv.manifest();
                    for p in &manifest.params {
                        if !seen_kparams.contains(&p.name) {
                            literal_params.push((p.name.clone(), format!("{}", p.default)));
                        }
                    }
                    for o in &manifest.outputs {
                        outputs.push(format!("{}: {}", o.name, o.ty));
                    }
                }

                let inputs: Vec<(String, String, bool)> = node
                    .inputs
                    .iter()
                    .map(|(port, bind)| match bind {
                        Binding::Now(src) => (port.clone(), src.to_string(), false),
                        Binding::Previous { source, .. } => {
                            (port.clone(), source.to_string(), true)
                        }
                    })
                    .collect();
                let gpu_ms = gpu_timings
                    .iter()
                    .find(|(n, _)| n == visible_id)
                    .map(|(_, ms)| *ms);
                let (_, preview_kind) =
                    entelechy_session::play::preview_port_and_kind(session, &node.id);

                Some(GraphNodeDetail {
                    id: item.id.clone(),
                    kind: GraphNodeKind::Node,
                    kernel: Some(node.kernel.to_string()),
                    generation,
                    gpu_ms,
                    preview_kind,
                    graph_params,
                    literal_params,
                    inputs,
                    outputs,
                    child_nodes: Vec::new(),
                    is_state_holder: item.has_memory,
                })
            }
            GraphNodeKind::Subgraph => {
                let pfx = item.group_prefix.as_deref()?;
                let dot_pfx = format!("{pfx}.");
                let mut bound_set: HashSet<String> = HashSet::new();
                let mut children = Vec::new();
                let mut sum_ms = 0.0;
                let mut any_ms = false;
                for node in &graph.nodes {
                    let nid = node.id.to_string();
                    if nid.starts_with(&dot_pfx) {
                        collect_node_graph_params(node, &declared_set, &mut bound_set);
                        if let Some((_, ms)) = gpu_timings.iter().find(|(n, _)| n == &nid) {
                            sum_ms += *ms;
                            any_ms = true;
                        }
                        children.push(nid);
                    }
                }
                let graph_params: Vec<String> = declared_param_order
                    .iter()
                    .filter(|p| bound_set.contains(**p))
                    .map(|p| (*p).to_owned())
                    .collect();
                Some(GraphNodeDetail {
                    id: item.id.clone(),
                    kind: GraphNodeKind::Subgraph,
                    kernel: None,
                    generation: None,
                    gpu_ms: any_ms.then_some(sum_ms),
                    preview_kind: PreviewKind::Other,
                    graph_params,
                    literal_params: Vec::new(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    child_nodes: children,
                    is_state_holder: item.has_memory,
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
                    generation: None,
                    gpu_ms: None,
                    preview_kind: if item.kind == GraphNodeKind::Output {
                        PreviewKind::Image
                    } else {
                        PreviewKind::Other
                    },
                    graph_params: Vec::new(),
                    literal_params: Vec::new(),
                    inputs,
                    outputs: Vec::new(),
                    child_nodes: Vec::new(),
                    is_state_holder: false,
                })
            }
        }
    }
}
