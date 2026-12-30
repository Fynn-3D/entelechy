//! Graph-identity stamping and cached per-graph structural / UI metadata for
//! [`super::ShellBridge`].
//!
//! [`GraphStamp`] tracks both `Weak<Graph>` identity and `runtime.revision()`
//! so metadata invalidation is immune to allocator pointer ABA while also
//! catching pure `.ent` Kernel hot-reloads that keep the same `Arc<Graph>`.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Weak};

use entelechy_graph::{Binding, Compare, DomainExpr, Graph, Node, NodeId, ParamValue, Source};
use entelechy_kernel::{Handle, KernelId, Value};
use entelechy_session::{KernelUiMeta, ParamUiMeta, Session};

/// Allocator-ABA-immune identity of a loaded scene graph and its Kernel
/// runtime revision.
///
/// Holding a [`Weak<Graph>`] keeps the `ArcInner` control block allocated until
/// this stamp is replaced, so a newly allocated [`Arc<Graph>`] cannot reuse
/// the dropped predecessor's pointer address. Pairing that with
/// `runtime.revision()` also invalidates caches when a Kernel is republished
/// or retired without replacing the scene's `Arc<Graph>`.
#[derive(Clone, Default)]
pub(super) struct GraphStamp {
    initialized: bool,
    graph: Option<Weak<Graph>>,
    revision: u64,
}

impl GraphStamp {
    pub(super) fn capture(session: &Session) -> Self {
        Self {
            initialized: true,
            graph: session.shared_graph().map(|g| Arc::downgrade(&g)),
            revision: session.runtime().revision(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.initialized = false;
        self.graph = None;
        self.revision = 0;
    }

    /// True only when `session` still holds the exact same live `Arc<Graph>`
    /// instance and Kernel runtime revision captured by this stamp.
    pub(super) fn matches(&self, session: &Session) -> bool {
        if !self.initialized || self.revision != session.runtime().revision() {
            return false;
        }
        match (&self.graph, session.shared_graph()) {
            (None, None) => true,
            (Some(prev), Some(cur)) => prev
                .upgrade()
                .is_some_and(|alive| Arc::ptr_eq(&alive, &cur)),
            _ => false,
        }
    }
}

/// Cached per-graph structural metadata & parsed [`KernelUiMeta`] map.
///
/// Rebuilt strictly once per [`GraphStamp`] change (scene open, `compose`
/// edit, or `.ent` Kernel hot-reload) so live frames and 250ms telemetry ticks
/// never re-parse `.ent` source files.
#[derive(Default)]
pub(super) struct CachedGraphMeta {
    stamp: GraphStamp,
    ui_meta: HashMap<KernelId, KernelUiMeta>,
    pub(super) edge_count: i32,
    pub(super) port_count: i32,
    pub(super) kernel_count: i32,
    pub(super) node_param_count: i32,
    pub(super) has_graph_bound_node_params: bool,
    pub(super) swatch_specs: Vec<(i32, i32, NodeId, String)>,
    pub(super) last_swatch_handles: Vec<Option<Handle>>,
    pub(super) last_swatch_count: i32,
}

impl CachedGraphMeta {
    pub(super) fn clear(&mut self) {
        self.stamp.clear();
        self.ui_meta.clear();
        self.edge_count = 0;
        self.port_count = 0;
        self.kernel_count = 0;
        self.node_param_count = 0;
        self.has_graph_bound_node_params = false;
        self.swatch_specs.clear();
        self.last_swatch_handles.clear();
        self.last_swatch_count = 0;
    }

    pub(super) fn matches(&self, target: &Session) -> bool {
        self.stamp.matches(target)
    }

    pub(super) fn rebuild(&mut self, target: &Session) {
        self.clear();
        self.stamp = GraphStamp::capture(target);

        // Parse each distinct registered Kernel's UI annotations AT MOST ONCE!
        let mut kernel_count = 0i32;
        for kv in target.runtime().kernels() {
            if kv.native().is_some() {
                continue;
            }
            let id = kv.manifest().id.clone();
            let meta = self
                .ui_meta
                .entry(id.clone())
                .or_insert_with(|| target.kernel_ui_meta(&id));
            if !meta.is_internal {
                kernel_count += 1;
            }
        }
        self.kernel_count = kernel_count;

        let Some(graph) = target.graph() else {
            return;
        };
        for node in &graph.nodes {
            if !self.ui_meta.contains_key(&node.kernel) {
                self.ui_meta
                    .insert(node.kernel.clone(), target.kernel_ui_meta(&node.kernel));
            }
        }
        self.edge_count = count_edges(graph) as i32;
        self.port_count = count_ports(target) as i32;
        self.node_param_count = count_node_params(target) as i32;
        self.has_graph_bound_node_params = graph.nodes.iter().any(|n| {
            n.params
                .values()
                .any(|pv| matches!(pv, ParamValue::Graph(_)))
        });

        // Pre-resolve any `@palette` / `@toolbox` live swatch bindings once per graph.
        let scene_param_idx: HashMap<&str, i32> = graph
            .params
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.as_str(), i as i32))
            .collect();
        for node in &graph.nodes {
            let Some(ui) = self.ui_meta.get(&node.kernel) else {
                continue;
            };
            let resolve = |in_port: &str, kp_name: &str| -> Option<(i32, NodeId, String)> {
                let sp_idx = match node.params.get(kp_name) {
                    Some(ParamValue::Graph(gname)) => *scene_param_idx.get(gname.as_str())?,
                    _ => -1,
                };
                let binding = node.inputs.get(in_port)?;
                let (src_node, src_port) = match binding {
                    Binding::Now(Source::Node { node, port })
                    | Binding::Previous {
                        source: Source::Node { node, port },
                        ..
                    } => (node.clone(), port.clone()),
                    _ => return None,
                };
                Some((sp_idx, src_node, src_port))
            };
            if let Some((in_port, kp_name)) = &ui.palette_input
                && let Some((sp_idx, sn, sp)) = resolve(in_port, kp_name)
            {
                self.swatch_specs.push((0, sp_idx, sn, sp));
            }
            if let Some((in_port, kp_name)) = &ui.toolbox_input
                && let Some((sp_idx, sn, sp)) = resolve(in_port, kp_name)
            {
                self.swatch_specs.push((1, sp_idx, sn, sp));
            }
        }
    }

    pub(super) fn ui(&self, id: &KernelId) -> Option<&KernelUiMeta> {
        self.ui_meta.get(id)
    }
}

fn hash_value(val: &Value, h: &mut impl Hasher) {
    match val {
        Value::Bool(b) => {
            0u8.hash(h);
            b.hash(h);
        }
        Value::Int(i) => {
            1u8.hash(h);
            i.hash(h);
        }
        Value::Long(l) => {
            2u8.hash(h);
            l.hash(h);
        }
        Value::Float(f) => {
            3u8.hash(h);
            f.to_bits().hash(h);
        }
        Value::Double(d) => {
            4u8.hash(h);
            d.to_bits().hash(h);
        }
        Value::Vec2(v) => {
            5u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        Value::Vec3(v) => {
            6u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        Value::Vec4(v) => {
            7u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        Value::IVec2(v) => {
            8u8.hash(h);
            v.hash(h);
        }
        Value::IVec3(v) => {
            9u8.hash(h);
            v.hash(h);
        }
        Value::IVec4(v) => {
            10u8.hash(h);
            v.hash(h);
        }
        Value::DVec2(v) => {
            11u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        Value::DVec3(v) => {
            12u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        Value::DVec4(v) => {
            13u8.hash(h);
            for x in v {
                x.to_bits().hash(h);
            }
        }
        other => {
            14u8.hash(h);
            other.to_string().hash(h);
        }
    }
}

pub(super) fn params_signature(target: &Session) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let overrides = target.params();
    overrides.len().hash(&mut h);
    for (name, val) in overrides {
        name.hash(&mut h);
        hash_value(val, &mut h);
    }
    if let Some(graph) = target.graph() {
        graph.params.len().hash(&mut h);
        for p in &graph.params {
            p.name.hash(&mut h);
            hash_value(&p.default, &mut h);
        }
    }
    h.finish()
}

fn domain_expr_number(expr: &DomainExpr) -> Option<f32> {
    match expr {
        DomainExpr::Int(v) => Some(*v as f32),
        DomainExpr::Float(v) => Some(*v as f32),
        DomainExpr::Neg(inner) => domain_expr_number(inner).map(|v| -v),
        _ => None,
    }
}

/// Extracts explicit numeric `(min, max)` bounds declared via `require` clauses for `param_name`.
pub(super) fn requirement_bounds(graph: &Graph, param_name: &str) -> (Option<f32>, Option<f32>) {
    let mut lo: Option<f32> = None;
    let mut hi: Option<f32> = None;
    for req in &graph.requirements {
        if let (DomainExpr::Name(n), Some(v)) = (&req.left, domain_expr_number(&req.right))
            && n == param_name
        {
            match req.compare {
                Compare::AtLeast => lo = Some(lo.map_or(v, |c| c.max(v))),
                Compare::Greater => lo = Some(lo.map_or(v + 1.0, |c| c.max(v + 1.0))),
                Compare::AtMost => hi = Some(hi.map_or(v, |c| c.min(v))),
                Compare::Less => hi = Some(hi.map_or(v - 1.0, |c| c.min(v - 1.0))),
                _ => {}
            }
        } else if let (Some(v), DomainExpr::Name(n)) = (domain_expr_number(&req.left), &req.right)
            && n == param_name
        {
            match req.compare {
                Compare::AtMost => lo = Some(lo.map_or(v, |c| c.max(v))),
                Compare::Less => lo = Some(lo.map_or(v + 1.0, |c| c.max(v + 1.0))),
                Compare::AtLeast => hi = Some(hi.map_or(v, |c| c.min(v))),
                Compare::Greater => hi = Some(hi.map_or(v - 1.0, |c| c.min(v - 1.0))),
                _ => {}
            }
        }
    }
    (lo, hi)
}

pub(super) fn bound_input_element_count(
    target: &Session,
    node: &Node,
    port_name: &str,
) -> Option<usize> {
    let binding = node.inputs.get(port_name)?;
    let (src_node, src_port) = match binding {
        Binding::Now(Source::Node { node, port })
        | Binding::Previous {
            source: Source::Node { node, port },
            ..
        } => (node, port.as_str()),
        _ => return None,
    };
    let handle = target.cached(src_node, src_port)?;
    let domain = target.runtime().host().domain(handle).ok()?;
    Some(domain.count())
}

pub(super) fn apply_param_ui_meta(
    meta: &ParamUiMeta,
    min: &mut f32,
    max: &mut f32,
    step: &mut f32,
    widget: &mut i32,
) {
    if let Some(lo) = meta.min {
        *min = lo as f32;
    }
    if let Some(hi) = meta.max {
        *max = hi as f32;
    }
    if let Some(st) = meta.step
        && st > 0.0
    {
        *step = st as f32;
    }
    if meta.widget.as_deref() == Some("color") {
        *widget = 3;
        *min = 0.0;
        *max = 1.0;
        *step = 0.01;
    } else if !meta.enum_variants.is_empty() {
        *widget = 4;
        *min = 0.0;
        *max = (meta.enum_variants.len().saturating_sub(1)) as f32;
        *step = 1.0;
    }
    if *max <= *min {
        *max = *min + 1.0;
    }
}

pub(super) fn unpack_value(val: &Value) -> (i32, f32, [f32; 4]) {
    match val {
        Value::Float(v) => (0, *v, [*v, 0.0, 0.0, 0.0]),
        Value::Double(v) => (0, *v as f32, [*v as f32, 0.0, 0.0, 0.0]),
        Value::Int(v) => (1, *v as f32, [*v as f32, 0.0, 0.0, 0.0]),
        Value::Long(v) => (1, *v as f32, [*v as f32, 0.0, 0.0, 0.0]),
        Value::Bool(v) => {
            let f = if *v { 1.0 } else { 0.0 };
            (2, f, [f, 0.0, 0.0, 0.0])
        }
        Value::Vec2(v) => (3, v[0], [v[0], v[1], 0.0, 0.0]),
        Value::DVec2(v) => (3, v[0] as f32, [v[0] as f32, v[1] as f32, 0.0, 0.0]),
        Value::IVec2(v) => (3, v[0] as f32, [v[0] as f32, v[1] as f32, 0.0, 0.0]),
        Value::Vec3(v) => (4, v[0], [v[0], v[1], v[2], 0.0]),
        Value::DVec3(v) => (4, v[0] as f32, [v[0] as f32, v[1] as f32, v[2] as f32, 0.0]),
        Value::IVec3(v) => (4, v[0] as f32, [v[0] as f32, v[1] as f32, v[2] as f32, 0.0]),
        Value::Vec4(v) => (5, v[0], *v),
        Value::DVec4(v) => (
            5,
            v[0] as f32,
            [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32],
        ),
        Value::IVec4(v) => (
            5,
            v[0] as f32,
            [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32],
        ),
        _ => (6, 0.0, [0.0; 4]),
    }
}

pub(super) fn infer_range(
    kind: i32,
    def_val: f32,
    cur_val: f32,
    cur_lanes: [f32; 4],
    def_lanes: [f32; 4],
) -> (f32, f32, f32) {
    match kind {
        2 => (0.0, 1.0, 1.0),
        1 => {
            let (mut lo, mut hi) = if def_val < 0.0 {
                let m = def_val.abs().max(10.0) * 2.0;
                (-m, m)
            } else {
                (0.0, (def_val * 2.0).max(10.0))
            };
            lo = lo.min(cur_val.floor());
            hi = hi.max(cur_val.ceil());
            if (hi - lo) < 1.0 {
                hi = lo + 1.0;
            }
            (lo, hi, 1.0)
        }
        3..=5 => {
            let n = (kind - 1) as usize;
            let mut max_abs = 1.0f32;
            let mut has_neg = false;
            for i in 0..n {
                max_abs = max_abs.max(def_lanes[i].abs()).max(cur_lanes[i].abs());
                if def_lanes[i] < 0.0 || cur_lanes[i] < 0.0 {
                    has_neg = true;
                }
            }
            let hi = if max_abs <= 1.0 { 1.0 } else { max_abs * 2.0 };
            let lo = if has_neg { -hi } else { 0.0 };
            (lo, hi, ((hi - lo) / 100.0).max(0.001))
        }
        _ => {
            let (mut lo, mut hi) = if (0.0..=1.0).contains(&def_val) {
                (0.0, 1.0)
            } else if def_val < 0.0 {
                let m = def_val.abs().max(1.0) * 2.0;
                (-m, m)
            } else {
                (0.0, (def_val * 2.0).max(1.0))
            };
            if cur_val.is_finite() {
                lo = lo.min(cur_val);
                hi = hi.max(cur_val);
            }
            if (hi - lo) < 1e-4 {
                hi = lo + 1.0;
            }
            (lo, hi, ((hi - lo) / 100.0).max(0.001))
        }
    }
}

/// Raw Entelechy IR type name of a node's primary output port (e.g. `"Image"`,
/// `"Rows<Vec4>"`, `"Grid<Float>"`, `"Float"`). Policy-free reflection fact;
/// Shells classify or style output kinds entirely in `.ent`.
pub(super) fn node_primary_out_type(target: &Session, node: &Node) -> String {
    target
        .runtime()
        .kernel(&node.kernel)
        .and_then(|kv| {
            let structs = kv.module().map(|m| m.structs.as_slice()).unwrap_or(&[]);
            kv.manifest()
                .outputs
                .first()
                .map(|p| entelechy_ir::port_type_name(&p.ty, structs))
        })
        .unwrap_or_default()
}

/// Exact declared `(inputs, outputs)` port counts emitted by `build_ports_rows`.
/// Using manifest counts guarantees unwired / disconnected input sockets stay
/// visible and positioned accurately on the node card instead of disappearing.
pub(super) fn node_port_counts(target: &Session, node: &Node) -> (usize, usize) {
    if let Some(kv) = target.runtime().kernel(&node.kernel) {
        (kv.manifest().inputs.len(), kv.manifest().outputs.len())
    } else {
        (node.inputs.len(), 1)
    }
}

pub(super) fn node_timings_map(target: &Session) -> HashMap<String, f32> {
    let mut map = HashMap::new();
    if let Some(device) = target.device_times() {
        for (node, dur) in &device.nodes {
            map.insert(node.to_string(), (dur.as_secs_f64() * 1000.0) as f32);
        }
    }
    if let Some(rep) = target.last_report() {
        for (node, dur) in &rep.timings {
            map.entry(node.to_string())
                .or_insert_with(|| (dur.as_secs_f64() * 1000.0) as f32);
        }
    }
    map
}

pub(super) fn count_edges(graph: &Graph) -> usize {
    graph
        .nodes
        .iter()
        .flat_map(|n| n.inputs.values())
        .filter(|b| {
            matches!(
                b,
                Binding::Now(Source::Node { .. })
                    | Binding::Previous {
                        source: Source::Node { .. },
                        ..
                    }
            )
        })
        .count()
}

pub(super) fn count_ports(target: &Session) -> usize {
    let Some(graph) = target.graph() else {
        return 0;
    };
    graph
        .nodes
        .iter()
        .map(|node| {
            let (ins, outs) = node_port_counts(target, node);
            ins + outs
        })
        .sum()
}

pub(super) fn count_node_params(target: &Session) -> usize {
    let Some(graph) = target.graph() else {
        return 0;
    };
    graph
        .nodes
        .iter()
        .map(|node| {
            target
                .runtime()
                .kernel(&node.kernel)
                .map_or(0, |kv| kv.manifest().params.len())
        })
        .sum()
}

pub(super) fn kernel_category(id_str: &str, ui: &KernelUiMeta) -> String {
    if let Some(cat) = &ui.tool_category
        && !cat.is_empty()
    {
        return cat.clone();
    }
    id_str
        .find('.')
        .map_or("core", |pos| &id_str[..pos])
        .to_owned()
}
