//! What executes: every node as its own group, producers fused into
//! their sole consumers that read them pointwise or at an offset of their
//! element, readers that only count a fused producer given its extent, a
//! node placed many times run as one, and each group's domain.

use super::*;

/// The most nodes one fused group holds.
pub(super) const MAX_FUSED: usize = 64;
/// The most IR instructions a fused group may hold before further fusion
/// leaves the remaining producer separate, keeping device shader compilation
/// (including browser WebGPU Dawn/DXC) fast and parallel.
const MAX_FUSED_INSTRUCTIONS: usize = 5_000;
/// The most struct words carried across branches a fused group may grow past,
/// matching the compiler's large-shader comfort bound (`5_000`).
const MAX_FUSED_CARRIED: u64 = 5_000;
/// Maximum workgroup shared memory (`14 KiB`, safely below WebGPU's 16 KiB
/// core baseline) allowed for tiled stencil fusion.
const MAX_STENCIL_TILE_BYTES: u64 = 14 * 1024;

/// Minimum flattened call-tree instructions before specializing a Kernel on
/// literal `Int`/`Bool` selector parameters, keeping small shaders shared.
#[cfg(feature = "specialize")]
const SPEC_MIN_FLATTENED: u64 = 1_000;
/// Minimum flattened instruction reduction required to keep a specialized
/// Kernel version.
#[cfg(feature = "specialize")]
const SPEC_MIN_SAVED: u64 = 400;

/// Fixed `Int` or `Bool` literal selector parameter value used as a cache key
/// for literal-parameter Kernel specialization.
#[cfg(feature = "specialize")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum SpecConst {
    Int(i32),
    Bool(bool),
}

#[cfg(feature = "specialize")]
impl SpecConst {
    fn from_value(value: &Value) -> Option<Self> {
        match *value {
            Value::Int(n) => Some(Self::Int(n)),
            Value::Bool(b) => Some(Self::Bool(b)),
            _ => None,
        }
    }

    fn to_value(self) -> Value {
        match self {
            Self::Int(n) => Value::Int(n),
            Self::Bool(b) => Value::Bool(b),
        }
    }
}

/// Cache key identifying a Kernel specialized on a sorted set of fixed
/// literal/default selector parameter values at a specific generation.
#[cfg(feature = "specialize")]
pub(super) type SpecKey = (KernelId, Generation, Vec<(u32, SpecConst)>);

/// Collects fixed literal or default `Int`/`Bool` selector parameters on `node`
/// that drive control-flow branches inside `module`, when `module` is heavy
/// enough to benefit from specialization.
#[cfg(feature = "specialize")]
fn fixed_selector_consts(
    node: &Node,
    module: &entelechy_ir::Module,
) -> Option<(u64, Vec<(u32, SpecConst)>)> {
    let before_flat = entelechy_ir::flattened_instructions(module);
    if before_flat < SPEC_MIN_FLATTENED {
        return None;
    }
    let mask = entelechy_ir::selector_param_mask(module);
    if mask == 0 {
        return None;
    }
    let mut fixed = Vec::new();
    for (k, param) in module.manifest.params.iter().enumerate() {
        if k >= 64 || (mask & (1u64 << k)) == 0 {
            continue;
        }
        let literal = match node.params.get(&param.name) {
            Some(ParamValue::Literal(val)) => {
                entelechy_ir::value_as(val, param.ty, &module.structs)
                    .and_then(|v| SpecConst::from_value(&v))
            }
            None => SpecConst::from_value(&param.default),
            Some(ParamValue::Graph(_)) => None,
        };
        if let Some(c) = literal {
            fixed.push((k as u32, c));
        }
    }
    (!fixed.is_empty()).then_some((before_flat, fixed))
}

/// Specializes `module` on `fixed` selector parameters and validates the result
/// when it shrinks flattened instruction count past the specialization bar.
#[cfg(feature = "specialize")]
fn try_specialize_module(
    kernel: &KernelId,
    module: &entelechy_ir::Module,
    before_flat: u64,
    fixed: &[(u32, SpecConst)],
) -> Option<(KernelId, entelechy_ir::Validated)> {
    let fixed_values: Vec<(u32, Value)> =
        fixed.iter().map(|&(idx, c)| (idx, c.to_value())).collect();
    let mut specialized = entelechy_ir::specialize_params(module, &fixed_values)?;
    let after_flat = entelechy_ir::flattened_instructions(&specialized);
    if after_flat.saturating_mul(3) > before_flat.saturating_mul(2)
        || after_flat.saturating_add(SPEC_MIN_SAVED) > before_flat
    {
        return None;
    }
    let id = specialized_id(kernel, fixed);
    specialized.manifest.id = id.clone();
    let validated = entelechy_ir::validate(specialized).ok()?;
    Some((id, validated))
}

/// Pre-specializes heavy literal-selector Kernel nodes in `graph` ahead of
/// static bundling, rewriting each qualifying node's `kernel` id to its shared
/// specialized id and returning the validated specialized modules.
///
/// Exported Bundles then carry pruned specialized Kernels directly so slim
/// playback runtimes (such as single-file HTML pages) need neither the IR
/// optimizer nor startup specialization passes.
#[cfg(feature = "specialize")]
pub fn specialize_graph_for_bundle<'a>(
    graph: &mut Graph,
    resolve: impl Fn(&KernelId) -> Option<&'a entelechy_ir::Validated>,
) -> BTreeMap<KernelId, entelechy_ir::Module> {
    type BundleSpecKey = (KernelId, Vec<(u32, SpecConst)>);
    let mut cache: BTreeMap<BundleSpecKey, Option<KernelId>> = BTreeMap::new();
    let mut modules: BTreeMap<KernelId, entelechy_ir::Module> = BTreeMap::new();
    for node in &mut graph.nodes {
        let Some(module) = resolve(&node.kernel) else {
            continue;
        };
        let Some((before_flat, fixed)) = fixed_selector_consts(node, module) else {
            continue;
        };
        let key: BundleSpecKey = (node.kernel.clone(), fixed.clone());
        let specialized = cache.entry(key).or_insert_with(|| {
            let (id, validated) = try_specialize_module(&node.kernel, module, before_flat, &fixed)?;
            modules.insert(id.clone(), validated.into_module());
            Some(id)
        });
        if let Some(id) = specialized {
            node.kernel = id.clone();
        }
    }
    modules
}

/// One executing unit predicted ahead of a graph's first evaluation
/// ([`Evaluator::plan_ahead`]): its representative node, that node's raw
/// Kernel id, the executing [`KernelVersion`] (fused when fusion applies), and
/// any producer nodes absorbed into it.
pub struct AheadGroup {
    /// Representative node whose outputs this group produces.
    pub node: NodeId,
    /// Raw Kernel id declared on `node` before fusion.
    pub kernel: KernelId,
    /// Executing Kernel version (fused or raw), lazily prepared.
    pub version: Arc<KernelVersion>,
    /// Upstream producer nodes absorbed into this group.
    pub absorbed: Vec<NodeId>,
}

/// Naturally aligned `(size, align)` of an IR type under standard GPU/shared
/// tile memory layout rules, used to estimate workgroup shared memory of tiled
/// stencil fusion candidates without naming any specific shader language.
fn shared_tile_type_layout(structs: &[entelechy_ir::StructDef], ty: Type) -> (u64, u64) {
    let scalar = |kind: entelechy_ir::Scalar| -> u64 {
        if matches!(
            kind,
            entelechy_ir::Scalar::Long | entelechy_ir::Scalar::Double
        ) {
            8
        } else {
            4
        }
    };
    let vector = |kind, n: u8| {
        let c = scalar(kind);
        match n {
            2 => (2 * c, 2 * c),
            3 => (3 * c, 4 * c),
            _ => (4 * c, 4 * c),
        }
    };
    match ty {
        Type::Scalar(kind) => (scalar(kind), scalar(kind)),
        Type::Vector(kind, n) => vector(kind, n),
        Type::Matrix(kind, n) => {
            let (col, align) = vector(kind, n);
            (u64::from(n) * col.next_multiple_of(align), align)
        }
        Type::Struct(index) => {
            let mut offset = 0u64;
            let mut widest = 1u64;
            for field in &structs[index as usize].fields {
                let (bytes, align) = shared_tile_type_layout(structs, field.ty);
                offset = offset.next_multiple_of(align) + bytes;
                widest = widest.max(align);
            }
            (offset.next_multiple_of(widest), widest)
        }
    }
}

/// Whether `module` contains any `Op::Loop` or `Op::Each` in its entry or
/// helper functions. Looped producers (such as multi-tap iterative filters or
/// raymarchers) multiply loop work across the `(WG + 2R)^2` halo border and
/// increase register pressure when fused into a stencil consumer, so the
/// planner keeps them materialized while tiling loop-free producers.
fn module_has_loop(module: &entelechy_ir::Module) -> bool {
    fn walk(body: &[entelechy_ir::Instruction]) -> bool {
        body.iter().any(|instr| {
            matches!(
                instr.op,
                entelechy_ir::Op::Loop { .. } | entelechy_ir::Op::Each { .. }
            ) || instr.op.any_block(|b| walk(&b.body))
        })
    }
    walk(&module.entry.body) || module.functions.iter().any(|f| walk(&f.body))
}

/// Estimates total workgroup shared memory bytes at workgroup edge `wg` (`8` or
/// `16`) if `producer_module`'s `unique_outputs` are tiled with halo `radius`
/// inside `consumer_module`.
fn stencil_tile_bytes(
    consumer_module: &entelechy_ir::Module,
    producer_module: &entelechy_ir::Module,
    unique_outputs: &[u32],
    radius: u32,
    wg: u32,
) -> u64 {
    let mut total = 0u64;
    for func in &consumer_module.functions {
        if let Some(r) = entelechy_ir::tile_fn_radius(&func.name) {
            let (bytes, align) =
                shared_tile_type_layout(&consumer_module.structs, func.result_type());
            let side = u64::from(wg + 2 * r);
            total = total.saturating_add(bytes.next_multiple_of(align).saturating_mul(side * side));
        }
    }
    let (new_bytes, new_align) = if unique_outputs.len() == 1 {
        let ty = producer_module.manifest.outputs[unique_outputs[0] as usize].element();
        shared_tile_type_layout(&producer_module.structs, ty)
    } else {
        let mut offset = 0u64;
        let mut widest = 1u64;
        for &out_idx in unique_outputs {
            let ty = producer_module.manifest.outputs[out_idx as usize].element();
            let (bytes, align) = shared_tile_type_layout(&producer_module.structs, ty);
            offset = offset.next_multiple_of(align) + bytes;
            widest = widest.max(align);
        }
        (offset.next_multiple_of(widest), widest)
    };
    let side = u64::from(wg + 2 * radius);
    total.saturating_add(
        new_bytes
            .next_multiple_of(new_align)
            .saturating_mul(side * side),
    )
}

/// Compact, allocation-free fingerprint of which native operations have
/// backend-declared Host-read input slots (`Backend::native_host_inputs`).
fn native_host_mask(runtime: &Runtime) -> u64 {
    let mut mask = 0u64;
    for (bit, &op) in entelechy_kernel::NativeOp::ALL.iter().enumerate() {
        if !runtime.native_host_inputs(op).is_empty() {
            mask |= 1u64 << bit;
        }
    }
    mask
}

impl Evaluator {
    /// The order `graph` runs in, kept while the graph is the one before.
    /// A changed graph forgets the plan made for the one before, so a plan
    /// is reused only for the graph it was made from.
    pub(super) fn order_of(
        &mut self,
        graph: &Graph,
        shared: Option<&Arc<Graph>>,
    ) -> Result<Arc<Vec<usize>>, GraphError> {
        if let Some((known, order)) = &self.shape {
            // Held, it is the one before; else it is compared whole, and
            // the same graph shared is held from here on.
            if shared.is_some_and(|shared| Arc::ptr_eq(shared, known)) {
                return Ok(Arc::clone(order));
            }
            if **known == *graph {
                let order = Arc::clone(order);
                if let Some(shared) = shared {
                    self.shape = Some((Arc::clone(shared), Arc::clone(&order)));
                }
                return Ok(order);
            }
        }
        self.shape = None;
        self.last_plan = None;
        self.planned_from = None;
        self.state_ports = None;
        self.state_keys = None;
        self.awake_nodes = None;
        self.frame_needed = None;
        self.state_needed = None;
        self.pruned = false;
        let order = Arc::new(graph.order()?);
        let held = shared.map_or_else(|| Arc::new(graph.clone()), Arc::clone);
        self.shape = Some((held, Arc::clone(&order)));
        Ok(order)
    }

    /// Plans the graph ahead of its first evaluation, lazily preparing any
    /// fused groups inline (without compiling device pipelines) so a session
    /// can warm only the executing Kernels instead of producers that fusion
    /// will absorb.
    ///
    /// Returns `None` if the graph cannot be planned yet (e.g., an unpublished
    /// Kernel or invalid binding), allowing callers to fall back to raw nodes.
    pub fn plan_ahead(
        &mut self,
        graph: &impl AsGraph,
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        overrides: &BTreeMap<String, Value>,
        context: &Context,
    ) -> Option<Vec<AheadGroup>> {
        let substituted = self.with_fallbacks(graph, externals);
        let shared = match &substituted {
            Some(substituted) => Some(substituted),
            None => graph.shared(),
        };
        let graph = substituted.as_deref().unwrap_or(graph.graph());
        let order = self.order_of(graph, shared).ok()?;
        let (groups, _) = self
            .plan_with(
                graph, &order, runtime, externals, overrides, context, None, true,
            )
            .ok()?;
        Some(
            groups
                .iter()
                .map(|group| AheadGroup {
                    node: group.node.id.clone(),
                    kernel: group.node.kernel.clone(),
                    version: Arc::clone(&group.version),
                    absorbed: group.absorbed.clone(),
                })
                .collect(),
        )
    }

    /// Decides what executes: every node as its own group, then producers
    /// folded into their sole pointwise consumers when fusion is on.
    /// `order` is [`Evaluator::order_of`] this graph.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan(
        &mut self,
        graph: &Graph,
        order: &[usize],
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        overrides: &BTreeMap<String, Value>,
        context: &Context,
        needed: Option<&BTreeSet<NodeId>>,
    ) -> Result<Arc<Vec<Group>>, EvaluateError> {
        self.plan_with(
            graph, order, runtime, externals, overrides, context, needed, false,
        )
        .map(|(groups, _)| groups)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_with(
        &mut self,
        graph: &Graph,
        order: &[usize],
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        overrides: &BTreeMap<String, Value>,
        context: &Context,
        needed: Option<&BTreeSet<NodeId>>,
        inline_lazy: bool,
    ) -> Result<(Arc<Vec<Group>>, BTreeSet<NodeId>), EvaluateError> {
        // What a plan is made from besides the graph, each small: the last
        // plan stands while all of it is the same, checked in place before
        // anything is copied.
        self.ensure_state_ports(graph);
        let has_device = runtime.has_device();
        let host_native_mask = native_host_mask(runtime);
        let rev = runtime.revision();
        if let Some((last, executing)) = &mut self.planned_from
            && last.window == context.window
            && last.scale == context.scale
            && last.fusion == self.fusion
            && last.has_device == has_device
            && last.host_native_mask == host_native_mask
            && last.pinned == self.pinned
            && (last.dormant.is_empty()
                || needed.is_some_and(|set| last.dormant.iter().all(|id| !set.contains(id))))
            && last.overrides == *overrides
            && last.externals == *externals
            && (last.kernels == rev
                || last.node_generations.iter().all(|(id, generation)| {
                    runtime
                        .kernel(id)
                        .is_some_and(|version| version.generation() == *generation)
                }))
            && state_extents_match(
                self.state_ports.as_deref(),
                &self.ledger,
                &last.states,
                runtime,
            )
        {
            last.kernels = rev;
            return Ok((Arc::clone(executing), last.dormant.clone()));
        }
        let states = self.state_extents(graph, runtime);
        let (made, dormant) = self.plan_anew(
            graph,
            order,
            runtime,
            externals,
            overrides,
            context,
            needed,
            inline_lazy,
        )?;
        // A fused version still preparing joins a later plan: until none
        // is, each frame plans again.
        self.planned_from = self.pending.is_empty().then(|| {
            let mut seen = BTreeSet::new();
            let mut node_generations = Vec::new();
            for node in &graph.nodes {
                if seen.insert(node.kernel.clone())
                    && let Some(version) = runtime.kernel(&node.kernel)
                {
                    node_generations.push((node.kernel.clone(), version.generation()));
                }
            }
            (
                PlanInputs {
                    kernels: runtime.revision(),
                    node_generations,
                    externals: externals.clone(),
                    overrides: overrides.clone(),
                    window: context.window,
                    scale: context.scale,
                    states,
                    pinned: self.pinned.clone(),
                    dormant: dormant.clone(),
                    fusion: self.fusion,
                    has_device,
                    host_native_mask,
                },
                Arc::clone(&made),
            )
        });
        Ok((made, dormant))
    }

    fn ensure_state_ports(&mut self, graph: &Graph) {
        self.state_ports.get_or_insert_with(|| {
            let mut ports = Vec::new();
            for node in &graph.nodes {
                for (port, binding) in &node.inputs {
                    if let Binding::Previous {
                        source: Source::Node { node, port: from },
                        ..
                    } = binding
                    {
                        ports.push(((node.clone(), from.clone()), port.clone()));
                    }
                }
            }
            ports.sort();
            ports.dedup();
            ports
        });
    }

    /// The extent each port holding state has now, in order of node and
    /// port: a plan reads it for what reads the state.
    fn state_extents(&mut self, graph: &Graph, runtime: &Runtime) -> Vec<Option<Domain>> {
        self.ensure_state_ports(graph);
        self.state_ports
            .as_ref()
            .expect("initialized")
            .iter()
            .map(|(key, _)| {
                self.ledger
                    .committed(key)
                    .and_then(|handle| runtime.host().domain(handle).ok())
            })
            .collect()
    }

    /// Decides what executes, as [`Evaluator::plan`] says, for inputs it
    /// has not planned for.
    #[allow(clippy::too_many_arguments)]
    fn plan_anew(
        &mut self,
        graph: &Graph,
        order: &[usize],
        runtime: &mut Runtime,
        externals: &BTreeMap<String, Handle>,
        overrides: &BTreeMap<String, Value>,
        context: &Context,
        needed: Option<&BTreeSet<NodeId>>,
        inline_lazy: bool,
    ) -> Result<(Arc<Vec<Group>>, BTreeSet<NodeId>), EvaluateError> {
        let has_device = runtime.has_device();
        let host_native_mask = native_host_mask(runtime);
        let scheduled = if has_device {
            std::borrow::Cow::Owned(graph.schedule_for_device_with(order, |node, visit| {
                if let Some(version) = runtime.kernel(&node.kernel)
                    && let Some(op) = version.native()
                {
                    let inputs = &version.manifest().inputs;
                    for &slot in runtime.native_host_inputs(op) {
                        if let Some(port) = inputs.get(slot) {
                            visit(&port.name);
                        }
                    }
                }
            }))
        } else {
            std::borrow::Cow::Borrowed(order)
        };
        let order: &[usize] = &scheduled;
        let mut versions = Vec::with_capacity(order.len());
        for index in order {
            let node = &graph.nodes[*index];
            let version = runtime.kernel(&node.kernel).ok_or_else(|| {
                // Everything published, for the suggestion.
                let wanted = node.kernel.to_string();
                let published: Vec<String> = runtime
                    .kernels()
                    .map(|version| version.id().to_string())
                    .collect();
                let near =
                    entelechy_abi::names::nearest(&wanted, published.iter().map(String::as_str))
                        .map(str::to_owned);
                EvaluateError::UnknownKernel {
                    node: node.id.clone(),
                    kernel: node.kernel.clone(),
                    near,
                    refused: None,
                }
            })?;
            versions.push(version);
        }
        // Every node's binding its manifest decides, before any runs.
        // During scoped live evaluation (`needed = Some(set)`), unreachable
        // draft nodes that are still missing inputs stay dormant without
        // blocking live outputs; strict whole-graph evaluation (`needed = None`)
        // still checks every node.
        let mut dormant: BTreeSet<NodeId> = BTreeSet::new();
        for (index, version) in order.iter().zip(&versions) {
            let node = &graph.nodes[*index];
            let structs = version.module().map_or(&[][..], |module| &module.structs);
            if let Err(err) = binding_fault(graph, node, version.manifest(), structs) {
                if matches!(err, EvaluateError::UnboundInput { .. })
                    && needed.is_some_and(|set| !set.contains(&node.id))
                {
                    dormant.insert(node.id.clone());
                    continue;
                }
                return Err(err);
            }
        }
        let nodes = graph.index();
        // What each node runs over and the extent it gives, in order: a
        // producer's extent is known before its readers are planned.
        let mut domains: BTreeMap<NodeId, Domain> = BTreeMap::new();
        let mut plans = Vec::with_capacity(order.len());
        for (index, version) in order.iter().zip(&versions) {
            let node = &graph.nodes[*index];
            if dormant.contains(&node.id) {
                plans.push(Planned {
                    runs: None,
                    extent: None,
                    elements: None,
                    carried: None,
                });
                continue;
            }
            let planned = self.planned(
                graph, &nodes, node, version, runtime, externals, &domains, overrides, context,
            );
            if let Some(extent) = planned.extent {
                domains.insert(node.id.clone(), extent);
            }
            plans.push(planned);
        }
        // The same graph, laws, extents, pins and fusion make the same
        // plan: the last one is reused, and fusion is decided once, not
        // each frame. The graph is the one the last plan was made from
        // ([`Evaluator::order_of`]); the rest is compared here.
        let parts: Vec<(Generation, Planned)> = versions
            .iter()
            .zip(&plans)
            .map(|(version, planned)| (version.generation(), planned.clone()))
            .collect();
        if let Some((last, executing)) = &self.last_plan
            && last.fusion == self.fusion
            && last.has_device == has_device
            && last.host_native_mask == host_native_mask
            && last.parts == parts
            && last.pinned == self.pinned
            && last.dormant == dormant
        {
            return Ok((Arc::clone(executing), dormant));
        }
        let key = PlanKey {
            parts,
            pinned: self.pinned.clone(),
            dormant: dormant.clone(),
            fusion: self.fusion,
            has_device,
            host_native_mask,
        };
        let mut groups: Vec<Group> = order
            .iter()
            .zip(versions)
            .map(|(index, version)| {
                let node = &graph.nodes[*index];
                Group {
                    node: node.clone(),
                    parts: vec![(node.id.clone(), version.generation())],
                    version,
                    absorbed: Vec::new(),
                    counted: Vec::new(),
                    apart: Vec::new(),
                    links: Vec::new(),
                    repeat: 1,
                    chain: None,
                    fused: None,
                    names: std::sync::OnceLock::new(),
                }
            })
            .collect();
        if !self.fusion {
            self.fused.clear();
            #[cfg(feature = "specialize")]
            {
                self.specialized.clear();
                self.specialized_declined.clear();
            }
            self.forget_pending(runtime, |_| false);
            let executing = Arc::new(groups);
            self.last_plan = Some((key, Arc::clone(&executing)));
            return Ok((executing, dormant));
        }
        #[cfg(feature = "specialize")]
        self.specialize_groups(&mut groups, runtime);
        // How many readers each output has: bindings and graph outputs.
        let mut readers: BTreeMap<(NodeId, String), usize> = BTreeMap::new();
        let mut count = |source: &Source| {
            if let Source::Node { node, port } = source {
                *readers.entry((node.clone(), port.clone())).or_default() += 1;
            }
        };
        for node in &graph.nodes {
            if dormant.contains(&node.id) {
                continue;
            }
            for binding in node.inputs.values() {
                match binding {
                    Binding::Now(source) => count(source),
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        count(source);
                        count(initial);
                        // State sources must be materialized; count twice.
                        count(source);
                    }
                }
            }
        }
        for (_, source) in &graph.outputs {
            count(source);
        }
        // The readers that ask an output only its count or size, each a map:
        // it can read the extent from params instead, so it holds no
        // fusion back.
        let mut counting: BTreeMap<(NodeId, String), Vec<(NodeId, String)>> = BTreeMap::new();
        for group in &groups {
            let Some(module) = group.module() else {
                continue;
            };
            if group.node.is_async
                || !group.node.awake.is_empty()
                || module.manifest.mode != entelechy_ir::Mode::Map
                || !module.manifest.memories.is_empty()
            {
                continue;
            }
            for (name, binding) in &group.node.inputs {
                let Binding::Now(Source::Node { node, port }) = binding else {
                    continue;
                };
                let input = module.manifest.inputs.iter().position(|i| &i.name == name);
                if input.is_some_and(|input| entelechy_ir::counts_only(module, input as u32)) {
                    counting
                        .entry((node.clone(), port.clone()))
                        .or_default()
                        .push((group.node.id.clone(), name.clone()));
                }
            }
        }
        let mut absorbed_into: BTreeMap<NodeId, usize> = BTreeMap::new();
        // A fused group and a reader counting what it absorbed: both run
        // their new versions, or neither does.
        let mut ties: Vec<(usize, usize)> = Vec::new();
        // Each group's position by node; groups are only rewired here,
        // so positions hold.
        let at: BTreeMap<NodeId, usize> = groups
            .iter()
            .enumerate()
            .map(|(position, group)| (group.node.id.clone(), position))
            .collect();
        let originals = groups.clone();
        for position in 0..groups.len() {
            if dormant.contains(&groups[position].node.id) {
                continue;
            }
            // The elements this group runs over and the extent its
            // readers see, where known before execution.
            let Planned { runs, extent, .. } = plans[position].clone();
            // Each binding names a producer to try; one fed through
            // several ports is tried once, with all of them.
            let bindings: Vec<Binding> = groups[position].node.inputs.values().cloned().collect();
            for binding in bindings {
                let Binding::Now(Source::Node {
                    node: producer_id, ..
                }) = binding
                else {
                    continue;
                };
                if dormant.contains(&producer_id) || absorbed_into.contains_key(&producer_id) {
                    continue;
                }
                // What keeps the two apart whatever the producer is read
                // as; said once this group is found its only reader.
                let consumer_id = groups[position].node.id.clone();
                let producer_node = nodes.get(&producer_id).map(|at| &graph.nodes[*at]);
                let held = if self.is_effectively_pinned(&producer_id) {
                    Some("it is pinned".to_owned())
                } else if groups[position].node.is_async {
                    Some(format!("`{consumer_id}` runs async"))
                } else if !groups[position].node.awake.is_empty() {
                    Some(format!("`{consumer_id}` sleeps by `awake`"))
                } else if producer_node.is_some_and(|node| node.is_async) {
                    Some("it runs async".to_owned())
                } else if producer_node.is_some_and(|node| !node.awake.is_empty()) {
                    Some("it sleeps by `awake`".to_owned())
                } else {
                    None
                };
                let Some(producer_position) = at.get(&producer_id).copied() else {
                    continue;
                };
                let producer_domain = domains.get(&producer_id).copied();
                let consumer = &groups[position];
                // Every port of this consumer the producer feeds, as
                // (port, consumer input, producer output). The producer
                // fuses only when these are all its readers.
                let consumer_manifest = consumer.manifest();
                let producer_manifest = groups[producer_position].manifest();
                let mut links: Vec<(String, u32, u32)> = Vec::new();
                for (name, bound) in &consumer.node.inputs {
                    let Binding::Now(Source::Node { node, port: from }) = bound else {
                        continue;
                    };
                    if node != &producer_id {
                        continue;
                    }
                    let input = consumer_manifest
                        .inputs
                        .iter()
                        .position(|i| &i.name == name);
                    let output = producer_manifest
                        .outputs
                        .iter()
                        .position(|o| &o.name == from);
                    let (Some(input), Some(output)) = (input, output) else {
                        continue;
                    };
                    links.push((name.clone(), input as u32, output as u32));
                }
                // The readers that only count the producer outside this
                // group: each at the group it is in now, under the port it
                // reads through there, and the output it counts.
                let mut outside: Vec<(usize, String, u32)> = Vec::new();
                for (k, out) in producer_manifest.outputs.iter().enumerate() {
                    let key = (producer_id.clone(), out.name.clone());
                    for (reader, port) in counting.get(&key).into_iter().flatten() {
                        let mut owner = at[reader];
                        while let Some(next) = absorbed_into.get(&originals[owner].node.id) {
                            owner = *next;
                        }
                        if owner == position {
                            continue;
                        }
                        let name = if owner == at[reader] {
                            port.clone()
                        } else {
                            entelechy_ir::fused_name(&reader.0, port)
                        };
                        outside.push((owner, name, k as u32));
                    }
                }
                let only_readers = producer_manifest
                    .outputs
                    .iter()
                    .enumerate()
                    .all(|(k, out)| {
                        let linked = links.iter().filter(|link| link.2 == k as u32).count();
                        let counted = outside.iter().filter(|o| o.2 == k as u32).count();
                        let read = readers
                            .get(&(producer_id.clone(), out.name.clone()))
                            .copied()
                            .unwrap_or(0);
                        read == linked + counted
                    });
                if links.is_empty() || !only_readers {
                    continue;
                }
                // From here this group is the producer's only reader: what
                // keeps the two apart is said in its plan.
                if let Some(why) = held {
                    keep_apart(&mut groups[position], &producer_id, why);
                    continue;
                }
                // Only IR maps fuse: native operations have no IR, and a
                // reduction is not one element per consumer element.
                let (Some(consumer_module), Some(producer_module)) =
                    (consumer.module(), groups[producer_position].module())
                else {
                    let native = if consumer.module().is_none() {
                        format!("`{consumer_id}`")
                    } else {
                        "it".to_owned()
                    };
                    let why = format!("{native} is a native operation, which has no IR to fuse");
                    keep_apart(&mut groups[position], &producer_id, why);
                    continue;
                };
                if consumer_module.manifest.mode != entelechy_ir::Mode::Map
                    || producer_module.manifest.mode != entelechy_ir::Mode::Map
                {
                    let why = "only maps fuse; a reduction or a scan runs on its own".to_owned();
                    keep_apart(&mut groups[position], &producer_id, why);
                    continue;
                }
                // Read at its own element, the producer runs first; on a GPU
                // device, read at a small 2D stencil neighborhood, the producer
                // becomes a workgroup-cached `#tile_r*` helper; read at rows,
                // the producer is called at each.
                #[derive(Clone, Copy, PartialEq, Eq)]
                enum FusionKind {
                    Pointwise,
                    Indexed,
                    Stencil(u32),
                }
                let uses: Vec<entelechy_ir::InputUse> = links
                    .iter()
                    .map(|link| entelechy_ir::input_use(consumer_module, link.1))
                    .collect();
                let kind = if uses.iter().all(|use_| !use_.addressed)
                    && uses.iter().any(|use_| use_.sampled)
                {
                    FusionKind::Pointwise
                } else if has_device
                    && uses.iter().any(|use_| use_.addressed)
                    && !producer_module
                        .functions
                        .iter()
                        .any(|f| entelechy_ir::tile_fn_radius(&f.name).is_some())
                    && consumer_module
                        .manifest
                        .outputs
                        .first()
                        .is_some_and(|p| p.shape() == entelechy_abi::Shape::Grid)
                    && links.iter().all(|link| {
                        consumer_module.manifest.inputs[link.1 as usize].shape()
                            == entelechy_abi::Shape::Grid
                    })
                {
                    let const_params: BTreeMap<u32, Value> = consumer_module
                        .manifest
                        .params
                        .iter()
                        .enumerate()
                        .filter_map(|(k, param)| match consumer.node.params.get(&param.name) {
                            Some(ParamValue::Literal(val)) => Some((k as u32, val.clone())),
                            None => Some((k as u32, param.default.clone())),
                            Some(ParamValue::Graph(_)) => None,
                        })
                        .collect();
                    let peer_inputs: Vec<u32> = links.iter().map(|link| link.1).collect();
                    let mut max_radius = 0u32;
                    let mut all_stencil = true;
                    let mut unique_outputs: Vec<u32> = Vec::new();
                    for (link, use_) in links.iter().zip(&uses) {
                        if !use_.sampled && !use_.addressed && use_.counted {
                            continue;
                        }
                        match entelechy_ir::stencil_radius_with_peers(
                            consumer_module,
                            link.1,
                            &peer_inputs,
                            &const_params,
                        ) {
                            Some(r) => {
                                max_radius = max_radius.max(r);
                                if !unique_outputs.contains(&link.2) {
                                    unique_outputs.push(link.2);
                                }
                            }
                            None => {
                                all_stencil = false;
                                break;
                            }
                        }
                    }
                    if all_stencil
                        && (1..=entelechy_ir::MAX_STENCIL_RADIUS).contains(&max_radius)
                        && !unique_outputs.is_empty()
                    {
                        if module_has_loop(producer_module) {
                            let why = "it holds a loop, so recomputing it over a tile's border costs more than storing it".to_owned();
                            keep_apart(&mut groups[position], &producer_id, why);
                            continue;
                        }
                        if stencil_tile_bytes(
                            consumer_module,
                            producer_module,
                            &unique_outputs,
                            max_radius,
                            8,
                        ) <= MAX_STENCIL_TILE_BYTES
                        {
                            FusionKind::Stencil(max_radius)
                        } else {
                            let why = format!(
                                "its workgroup tile would pass {MAX_STENCIL_TILE_BYTES} bytes of shared memory"
                            );
                            keep_apart(&mut groups[position], &producer_id, why);
                            continue;
                        }
                    } else {
                        let why = format!(
                            "`{consumer_id}` reads it neither at its own element (`sample`), nor within a small 2D stencil, nor at rows its entry names outside any loop"
                        );
                        keep_apart(&mut groups[position], &producer_id, why);
                        continue;
                    }
                } else if uses.iter().any(|use_| use_.addressed)
                    && links.iter().all(|link| {
                        entelechy_ir::row_reads(consumer_module, link.1).is_some()
                            || entelechy_ir::counts_only(consumer_module, link.1)
                    })
                {
                    // Read at one offset of the reader's element, no row
                    // is made twice. Read wherever the reader's work
                    // leads, the producer is called once for each asking:
                    // that costs less than storing it while the askings
                    // are no more than the rows it would make, both known
                    // before the frame, and the rows are more than a few.
                    let offsets = links.iter().all(|link| {
                        entelechy_ir::offset_read(consumer_module, link.1)
                            || entelechy_ir::counts_only(consumer_module, link.1)
                    });
                    if !offsets {
                        let places: u64 = links
                            .iter()
                            .filter_map(|link| entelechy_ir::row_reads(consumer_module, link.1))
                            .map(|places| places as u64)
                            .sum();
                        let asked = runs.map(|domain| domain.count() as u64 * places);
                        let made = producer_domain.map(|domain| domain.count() as u64);
                        match (asked, made) {
                            // A few rows cost nothing to store, and stored
                            // they stop what reads them where they come
                            // out as they were.
                            (Some(_), Some(made)) if made <= entelechy_kernel::FEW_ELEMENTS => {
                                let why = format!(
                                    "it makes {made} rows, too few for calling it to spare anything"
                                );
                                keep_apart(&mut groups[position], &producer_id, why);
                                continue;
                            }
                            (Some(asked), Some(made)) if asked <= made => {}
                            (Some(asked), Some(made)) => {
                                let why = format!(
                                    "`{consumer_id}` asks it for {asked} rows and it makes {made}: stored, each is made once"
                                );
                                keep_apart(&mut groups[position], &producer_id, why);
                                continue;
                            }
                            _ => {
                                let why = format!(
                                    "how many rows `{consumer_id}` asks it for, or how many it makes, is not known before the frame"
                                );
                                keep_apart(&mut groups[position], &producer_id, why);
                                continue;
                            }
                        }
                    }
                    FusionKind::Indexed
                } else {
                    let why = format!(
                        "`{consumer_id}` reads it neither at its own element (`sample`) nor at rows its entry names outside any loop"
                    );
                    keep_apart(&mut groups[position], &producer_id, why);
                    continue;
                };
                let indexed = kind == FusionKind::Indexed;
                // The producer's extent comes in by params wherever it is
                // read at an offset or counted, so it must be known now.
                let by_params = match kind {
                    FusionKind::Indexed => true,
                    FusionKind::Stencil(_) => {
                        !outside.is_empty()
                            || links.iter().any(|link| {
                                entelechy_ir::stencil_needs_extent(consumer_module, link.1)
                            })
                    }
                    FusionKind::Pointwise => {
                        !outside.is_empty() || uses.iter().any(|use_| use_.counted)
                    }
                };
                let known = producer_domain.filter(|domain| domain.count() > 0);
                if by_params && known.is_none() {
                    let why = "its extent is not known before the frame".to_owned();
                    keep_apart(&mut groups[position], &producer_id, why);
                    continue;
                }
                // Whether the producer feeds the consumer's first input,
                // which sets its extent when it has no `domain`.
                let reads_first = links.iter().any(|link| link.1 == 0);
                // A consumer with no `domain` runs over its first input's
                // extent; when that input is the producer, the extents
                // match and the producer's expression moves onto the
                // fused node under the fused port names. A consumer that
                // reads at an offset runs over its own, known now.
                let carried = match (producer_domain, runs) {
                    (Some(_), _) if indexed => None,
                    (Some(a), Some(b)) if a == b => None,
                    (None, None)
                        if consumer.node.domain.is_none()
                            && reads_first
                            && matches!(
                                groups[producer_position].node.domain,
                                Some(DomainSpec::Expr(_))
                            ) =>
                    {
                        let Some(DomainSpec::Expr(expr)) = &groups[producer_position].node.domain
                        else {
                            unreachable!("just matched")
                        };
                        Some(expr.clone())
                    }
                    (None, None)
                        if !indexed
                            && same_extent_origin(&groups, &at, producer_position, position) =>
                    {
                        match &consumer.node.domain {
                            Some(DomainSpec::Expr(DomainExpr::Size(port)))
                                if links.iter().any(|link| link.0 == *port) =>
                            {
                                match &groups[producer_position].node.domain {
                                    Some(DomainSpec::Expr(expr)) => Some(expr.clone()),
                                    None => groups[producer_position]
                                        .version
                                        .manifest()
                                        .inputs
                                        .first()
                                        .map(|p| DomainExpr::Size(p.name.clone())),
                                    _ => None,
                                }
                            }
                            _ => None,
                        }
                    }
                    _ => {
                        let why =
                            "the two do not run over one extent known before the frame".to_owned();
                        keep_apart(&mut groups[position], &producer_id, why);
                        continue;
                    }
                };
                // A consumer read at an offset keeps its own domain, its
                // counts of the fused ports read from the extent now.
                let linked: Vec<String> = links.iter().map(|link| link.0.clone()).collect();
                let indexed_domain = match known {
                    Some(extent) if indexed => {
                        match without_ports(&consumer.node.domain, runs, &linked, extent) {
                            Some(domain) => Some(domain),
                            None => {
                                let why = format!(
                                    "`{consumer_id}`'s domain cannot be said without the ports it would fuse"
                                );
                                keep_apart(&mut groups[position], &producer_id, why);
                                continue;
                            }
                        }
                    }
                    _ => None,
                };
                let producer = &groups[producer_position];
                // A fused group holds a bounded number of nodes, so a long
                // chain fuses into several, each compiled in bounded time.
                if consumer.parts.len() + producer.parts.len() > MAX_FUSED {
                    let why = format!("together they would hold more than {MAX_FUSED} nodes");
                    keep_apart(&mut groups[position], &producer_id, why);
                    continue;
                }
                let mut parts = consumer.parts.clone();
                parts.extend(producer.parts.iter().cloned());
                let mut counted = consumer.counted.clone();
                counted.extend(producer.counted.iter().cloned());
                let pairs: Vec<(u32, u32)> = links.iter().map(|link| (link.1, link.2)).collect();
                // Which ports were joined is part of what the fused version
                // is: the same members joined otherwise fuse anew.
                let stencil_r = match kind {
                    FusionKind::Stencil(r) => r,
                    _ => 0,
                };
                let mut fused_links = consumer.links.clone();
                fused_links.extend(producer.links.iter().cloned());
                fused_links.push((producer.node.id.clone(), pairs.clone(), stencil_r));
                let members = Members {
                    parts: parts.clone(),
                    counted: counted.clone(),
                    links: fused_links.clone(),
                };
                // The IR fuses here; only a group that executes is
                // prepared, once the plan is made.
                if let Some((_, why)) = self
                    .declined
                    .get(&consumer_id)
                    .filter(|(declined, _)| *declined == members)
                {
                    let why = why.clone();
                    keep_apart(&mut groups[position], &producer_id, why);
                    continue;
                }
                let fused_result = match kind {
                    FusionKind::Pointwise => entelechy_ir::fuse_outputs(
                        consumer_module,
                        &pairs,
                        producer_module,
                        &producer.node.id.0,
                    ),
                    FusionKind::Indexed => entelechy_ir::fuse_indexed(
                        consumer_module,
                        &pairs,
                        producer_module,
                        &producer.node.id.0,
                    ),
                    FusionKind::Stencil(radius) => entelechy_ir::fuse_stencil(
                        consumer_module,
                        &pairs,
                        producer_module,
                        &producer.node.id.0,
                        radius,
                    ),
                };
                let module = match fused_result {
                    Ok(module) => {
                        let instructions = entelechy_ir::sizes(&module).total();
                        let carried_after = entelechy_ir::carried(&module).total;
                        let carried_before = entelechy_ir::carried(consumer_module).total;
                        if instructions > MAX_FUSED_INSTRUCTIONS {
                            let why = format!(
                                "together they would hold {instructions} instructions, past {MAX_FUSED_INSTRUCTIONS}"
                            );
                            self.declined
                                .insert(consumer_id.clone(), (members, why.clone()));
                            keep_apart(&mut groups[position], &producer_id, why);
                            continue;
                        }
                        if carried_after > MAX_FUSED_CARRIED && carried_after > carried_before {
                            let why = format!(
                                "together they would carry {carried_after} struct words through branches, past {MAX_FUSED_CARRIED}"
                            );
                            self.declined
                                .insert(consumer_id.clone(), (members, why.clone()));
                            keep_apart(&mut groups[position], &producer_id, why);
                            continue;
                        }
                        Arc::new(module)
                    }
                    Err(error) if error.declines => {
                        let why = error.to_string();
                        self.declined
                            .insert(consumer_id.clone(), (members, why.clone()));
                        keep_apart(&mut groups[position], &producer_id, why);
                        continue;
                    }
                    Err(error) => {
                        return Err(EvaluateError::Fusion {
                            node: consumer.node.id.clone(),
                            message: error.to_string(),
                        });
                    }
                };
                // Rewire: the fused input disappears; the producer's inputs
                // and params join under `producer/name`.
                let producer = &groups[producer_position];
                let prefix = producer.node.id.0.clone();
                let mut inputs = consumer.node.inputs.clone();
                for (linked, _, _) in &links {
                    inputs.remove(linked);
                }
                for (name, binding) in &producer.node.inputs {
                    inputs.insert(entelechy_ir::fused_name(&prefix, name), binding.clone());
                }
                let mut params = consumer.node.params.clone();
                for (name, value) in &producer.node.params {
                    params.insert(entelechy_ir::fused_name(&prefix, name), value.clone());
                }
                let producer_params: Vec<String> = producer
                    .manifest()
                    .params
                    .iter()
                    .map(|param| param.name.clone())
                    .collect();
                // Each reader counting the producer elsewhere drops the
                // Field for the extent's params, its whole group at once.
                let mut recounted: BTreeMap<usize, Vec<(u32, String)>> = BTreeMap::new();
                let mut blocked = false;
                for (owner, name, _) in &outside {
                    let group = &groups[*owner];
                    let bound = matches!(
                        group.node.inputs.get(name),
                        Some(Binding::Now(Source::Node { node, .. })) if node == &producer_id
                    );
                    let input = group.manifest().inputs.iter().position(|i| &i.name == name);
                    match (bound, input, group.module()) {
                        (true, Some(input), Some(module))
                            if entelechy_ir::counts_only(module, input as u32) =>
                        {
                            recounted
                                .entry(*owner)
                                .or_default()
                                .push((input as u32, name.clone()));
                        }
                        _ => blocked = true,
                    }
                }
                // Each such reader's domain, its counts of the producer
                // read from the extent now.
                let mut reader_domains = BTreeMap::new();
                for (owner, inputs) in &recounted {
                    let gone: Vec<String> = inputs.iter().map(|(_, name)| name.clone()).collect();
                    let extent = known.expect("a counted producer's extent is known");
                    match without_ports(
                        &groups[*owner].node.domain,
                        plans[*owner].runs,
                        &gone,
                        extent,
                    ) {
                        Some(domain) => {
                            reader_domains.insert(*owner, domain);
                        }
                        None => blocked = true,
                    }
                }
                if blocked {
                    continue;
                }
                let mut readers_now = Vec::with_capacity(recounted.len());
                for (owner, inputs) in &recounted {
                    let group = &groups[*owner];
                    let module = group.module().expect("checked above");
                    let prefixed: Vec<(u32, String)> = inputs
                        .iter()
                        .map(|(input, _)| (*input, producer_id.0.to_string()))
                        .collect();
                    let module = entelechy_ir::counted(module, &prefixed).map_err(|error| {
                        EvaluateError::Fusion {
                            node: group.node.id.clone(),
                            message: error.to_string(),
                        }
                    })?;
                    readers_now.push((*owner, Arc::new(module)));
                }
                let given = known.map(extent_values);
                if let Some(given) = &given {
                    give_extent(&mut params, &module.manifest, &prefix, given);
                }
                let mut absorbed = consumer.absorbed.clone();
                absorbed.push(producer_id.clone());
                absorbed.extend(producer.absorbed.iter().cloned());
                // What the producer kept apart is now the group's to say.
                let mut apart = consumer.apart.clone();
                apart.extend(producer.apart.iter().cloned());
                let group = &mut groups[position];
                group.fused = Some(module);
                group.parts = parts;
                group.counted = counted;
                group.links = fused_links;
                group.absorbed = absorbed;
                group.apart = apart;
                group.node.inputs = inputs;
                group.node.params = params;
                if let Some(domain) = indexed_domain {
                    group.node.domain = domain;
                } else if let Some(expr) = carried {
                    group.node.domain =
                        Some(DomainSpec::Expr(expr.renamed(&prefix, &producer_params)));
                } else if group.node.domain.is_none() {
                    group.node.domain = runs.map(DomainSpec::Literal);
                }
                for (owner, module) in readers_now {
                    let reader = &mut groups[owner];
                    for (_, name) in &recounted[&owner] {
                        reader.node.inputs.remove(name);
                    }
                    let given = given
                        .as_ref()
                        .expect("a counted producer's extent is known");
                    give_extent(&mut reader.node.params, &module.manifest, &prefix, given);
                    reader.node.domain = reader_domains.remove(&owner).expect("found above");
                    reader.counted.push(producer_id.clone());
                    reader.fused = Some(module);
                    ties.push((position, owner));
                }
                absorbed_into.insert(producer_id, position);
                // What the producer fused is inside the consumer's now.
                groups[producer_position].fused = None;
            }
            if let Some(extent) = extent {
                domains.insert(groups[position].node.id.clone(), extent);
            }
            // The plan reports what an expression resolved to.
            if let Some(runs) = runs
                && matches!(groups[position].node.domain, Some(DomainSpec::Expr(_)))
            {
                groups[position].node.domain = Some(DomainSpec::Literal(runs));
            }
        }
        // Each fused group executing is prepared now; one still being
        // prepared runs unfused this frame, its members as they were.
        let owners: Vec<usize> = (0..originals.len())
            .map(|mut position| {
                while let Some(next) = absorbed_into.get(&originals[position].node.id) {
                    position = *next;
                }
                position
            })
            .collect();
        let owner = |position: usize| owners[position];
        let mut settled = true;
        let mut unfused = BTreeSet::new();
        for (position, group) in groups.iter_mut().enumerate() {
            if owner(position) != position {
                continue;
            }
            let Some(module) = group.fused.take() else {
                continue;
            };
            let id = group.node.id.clone();
            let members = group.members();
            let beside = Arc::clone(&group.version);
            match self.fused_version(runtime, &id, members, &beside, inline_lazy, || {
                Ok((*module).clone())
            })? {
                Some(version) => group.version = version,
                None => {
                    settled = false;
                    unfused.insert(position);
                }
            }
        }
        // A group still preparing holds back every group tied to it.
        let mut changed = true;
        while changed {
            changed = false;
            for (a, b) in &ties {
                let (a, b) = (owner(*a), owner(*b));
                if unfused.contains(&a) != unfused.contains(&b) {
                    unfused.insert(a);
                    unfused.insert(b);
                    changed = true;
                }
            }
        }
        let mut groups: Vec<Option<Group>> = groups.into_iter().map(Some).collect();
        let executing: Vec<Group> = (0..groups.len())
            .filter_map(|position| {
                let at = owner(position);
                if unfused.contains(&at) {
                    Some(originals[position].clone())
                } else if at == position {
                    groups[position].take()
                } else {
                    None
                }
            })
            .collect();
        let executing = self.repeated(executing, &readers);
        // Only the fused versions this plan runs are kept.
        let kept: BTreeSet<NodeId> = (0..groups.len())
            .filter(|position| owner(*position) == *position)
            .map(|position| originals[position].node.id.clone())
            .collect();
        self.fused.retain(|node, _| kept.contains(node));
        self.forget_pending(runtime, |node| kept.contains(node));
        let executing = Arc::new(executing);
        self.last_plan = settled.then(|| (key, Arc::clone(&executing)));
        Ok((executing, dormant))
    }

    /// Specializes heavy Kernels whose literal or default `Int`/`Bool`
    /// parameters drive control-flow branches, pruning unreachable arms ahead
    /// of fusion and device shader compilation.
    #[cfg(feature = "specialize")]
    fn specialize_groups(&mut self, groups: &mut [Group], runtime: &mut Runtime) {
        let mut active_keys: BTreeSet<SpecKey> = BTreeSet::new();
        for group in groups.iter_mut() {
            let Some(module) = group.version.module() else {
                continue;
            };
            let Some((before_flat, fixed)) = fixed_selector_consts(&group.node, module) else {
                continue;
            };
            let spec_key: SpecKey = (
                group.node.kernel.clone(),
                group.version.generation(),
                fixed.clone(),
            );
            active_keys.insert(spec_key.clone());
            if self.specialized_declined.contains(&spec_key) {
                continue;
            }
            if let Some(cached) = self.specialized.get(&spec_key) {
                group.version = Arc::clone(cached);
                if let Some(first) = group.parts.first_mut() {
                    first.1 = cached.generation();
                }
                continue;
            }
            let Some((id, validated)) =
                try_specialize_module(&group.node.kernel, module, before_flat, &fixed)
            else {
                self.specialized_declined.insert(spec_key);
                continue;
            };
            let source = format!("// specialized: {} ({fixed:?})\n", group.node.kernel);
            match runtime.prepare_module(validated, &source) {
                Ok(candidate) => {
                    let version = runtime.detach(candidate, id);
                    self.specialized.insert(spec_key, Arc::clone(&version));
                    group.version = Arc::clone(&version);
                    if let Some(first) = group.parts.first_mut() {
                        first.1 = version.generation();
                    }
                }
                Err(_) => {
                    self.specialized_declined.insert(spec_key);
                }
            }
        }
        self.specialized.retain(|k, _| active_keys.contains(k));
        self.specialized_declined
            .retain(|k| active_keys.contains(k));
    }

    /// Runs `times = N` with a `carry` (N nodes, each chained to the one
    /// before on one port) as one repeated execution; intermediates are
    /// never made. The last node keeps its name and output.
    pub(super) fn repeated(
        &self,
        groups: Vec<Group>,
        readers: &BTreeMap<(NodeId, String), usize>,
    ) -> Vec<Group> {
        let mut out: Vec<Group> = Vec::with_capacity(groups.len());
        for group in groups {
            let joined = match out.last() {
                Some(previous) => self.chained(previous, &group, readers),
                None => None,
            };
            let Some((input, output)) = joined else {
                out.push(group);
                continue;
            };
            // The run so far is taken whole, not copied, so joining N
            // nodes costs N.
            let previous = out.pop().expect("a group to join");
            let mut absorbed = previous.absorbed;
            absorbed.push(previous.node.id);
            absorbed.extend(group.absorbed);
            let mut parts = previous.parts;
            parts.extend(group.parts);
            // The run takes the first node's inputs and the last's name.
            let mut node = group.node;
            node.inputs = previous.node.inputs;
            let mut counted = previous.counted;
            counted.extend(group.counted);
            let mut apart = previous.apart;
            apart.extend(group.apart);
            let mut links = previous.links;
            links.extend(group.links);
            out.push(Group {
                node,
                version: group.version,
                parts,
                absorbed,
                counted,
                apart,
                links,
                repeat: previous.repeat + 1,
                chain: Some((input, output)),
                fused: None,
                names: std::sync::OnceLock::new(),
            });
        }
        out
    }

    /// The chained ports (manifest input and output indices) when `next`
    /// repeats `previous`: same Kernel and generation, one input bound to
    /// `previous`, everything else equal, no other readers in between,
    /// and nothing pinned, fused or off the frame.
    pub(super) fn chained(
        &self,
        previous: &Group,
        next: &Group,
        readers: &BTreeMap<(NodeId, String), usize>,
    ) -> Option<(usize, usize)> {
        // `previous` is a node or a run of this chain; `next` is a node.
        let joinable = match previous.chain {
            None => previous.absorbed.is_empty(),
            Some(_) => true,
        };
        if !joinable
            || previous.node.kernel != next.node.kernel
            || previous.version.generation() != next.version.generation()
            || !next.absorbed.is_empty()
            || next.repeat != 1
            || next.chain.is_some()
            || previous.node.is_async
            || next.node.is_async
            || previous.node.awake != next.node.awake
            || previous.node.params != next.node.params
            || previous.node.domain != next.node.domain
            || self.is_effectively_pinned(&previous.node.id)
        {
            return None;
        }
        let manifest = next.version.manifest();
        // Only a map repeats.
        if manifest.mode != entelechy_ir::Mode::Map || next.version.module().is_none() {
            return None;
        }
        // Exactly one port differs, bound to the previous output.
        let mut chained = None;
        for (port, binding) in &next.node.inputs {
            if previous.node.inputs.get(port) == Some(binding) {
                continue;
            }
            let Binding::Now(Source::Node { node, port: from }) = binding else {
                return None;
            };
            if node != &previous.node.id || chained.is_some() {
                return None;
            }
            if readers.get(&(node.clone(), from.clone())).copied() != Some(1) {
                return None;
            }
            let input = manifest.inputs.iter().position(|i| &i.name == port)?;
            let output = manifest.outputs.iter().position(|o| &o.name == from)?;
            chained = Some((input, output));
        }
        // Every port of the one before must be a port of this one too.
        if previous.node.inputs.len() != next.node.inputs.len() {
            return None;
        }
        // A map of several outputs repeats only when the chained output
        // is the only one read before the last time.
        let (_, carried) = chained?;
        let unread = manifest.outputs.iter().enumerate().all(|(k, port)| {
            k == carried
                || readers
                    .get(&(previous.node.id.clone(), port.name.clone()))
                    .is_none_or(|count| *count == 0)
        });
        if !unread {
            return None;
        }
        chained
    }

    /// The fused version for `parts` when ready (kept, prepared inline, or
    /// collected from the worker); `None` while it is still preparing.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fused_version(
        &mut self,
        runtime: &mut Runtime,
        consumer: &NodeId,
        members: Members,
        beside: &KernelVersion,
        inline_lazy: bool,
        fuse: impl FnOnce() -> Result<entelechy_ir::Validated, entelechy_ir::FuseError>,
    ) -> Result<Option<Arc<KernelVersion>>, EvaluateError> {
        if let Some(existing) = self.fused.get(consumer)
            && existing.members == members
        {
            return Ok(Some(Arc::clone(&existing.version)));
        }
        if self
            .declined
            .get(consumer)
            .is_some_and(|(declined, _)| *declined == members)
        {
            return Ok(None);
        }
        let fusion = |message: String| EvaluateError::Fusion {
            node: consumer.clone(),
            message,
        };
        let result = match self.pending.get(consumer) {
            Some(pending) if pending.members == members => {
                let ticket = pending.ticket;
                let Some(result) = runtime.poll(ticket) else {
                    return Ok(None);
                };
                self.pending.remove(consumer);
                result
            }
            other => {
                if let Some(superseded) = other {
                    runtime.discard(superseded.ticket);
                    self.pending.remove(consumer);
                }
                // A declined fusion (a Field the port cannot take, a
                // budgeted Kernel) runs unfused, as does one the backend
                // refuses below; any other refusal is an engine error.
                let module = match fuse() {
                    Ok(module) => module,
                    Err(error) if error.declines => {
                        self.declined
                            .insert(consumer.clone(), (members, error.to_string()));
                        return Ok(None);
                    }
                    Err(error) => return Err(fusion(error.to_string())),
                };
                // The group is prepared, built and timed under the id it
                // runs under, not its consumer's.
                let mut module = module.into_module();
                module.manifest.id = fused_id(consumer);
                let module =
                    entelechy_ir::validate(module).map_err(|error| fusion(error.to_string()))?;
                let source = format!(
                    "// fused: {}\n",
                    members
                        .parts
                        .iter()
                        .map(|(node, generation)| format!("{node}@{generation}"))
                        .chain(
                            members
                                .counted
                                .iter()
                                .map(|node| format!("count of {node}"))
                        )
                        .collect::<Vec<_>>()
                        .join(" + ")
                );
                if inline_lazy {
                    runtime.prepare_module(module, &source)
                } else {
                    let ticket = runtime.prepare_later_beside(module, source, beside);
                    self.pending.insert(
                        consumer.clone(),
                        Pending {
                            members: members.clone(),
                            ticket,
                        },
                    );
                    let Some(result) = runtime.poll(ticket) else {
                        return Ok(None);
                    };
                    self.pending.remove(consumer);
                    result
                }
            }
        };
        let candidate = match result {
            Ok(candidate) => candidate,
            // The backend took each member alone but refuses the group (a
            // processor's stack, a device's limits): it runs unfused, as a
            // fusion the IR declines does.
            Err(PrepareError::Backend(reason)) => {
                let why = format!("the backend refuses them together: {reason}");
                self.refused.push(Refused {
                    node: consumer.clone(),
                    members: members.parts.iter().map(|(node, _)| node.clone()).collect(),
                    reason,
                });
                self.declined.insert(consumer.clone(), (members, why));
                return Ok(None);
            }
            Err(error) => return Err(fusion(error.to_string())),
        };
        let version = runtime.detach(candidate, fused_id(consumer));
        self.fused.insert(
            consumer.clone(),
            Fused {
                members,
                version: Arc::clone(&version),
            },
        );
        Ok(Some(version))
    }

    /// Drops pending preparations for nodes `keep` rejects.
    pub(super) fn forget_pending(&mut self, runtime: &mut Runtime, keep: impl Fn(&NodeId) -> bool) {
        let dropped: Vec<NodeId> = self
            .pending
            .keys()
            .filter(|node| !keep(node))
            .cloned()
            .collect();
        for node in dropped {
            if let Some(pending) = self.pending.remove(&node) {
                runtime.discard(pending.ticket);
            }
        }
    }

    /// What a group runs over and the extent its outputs have, each where
    /// it can be known before execution: it runs over its `domain`, or
    /// its first input's extent (a reduction over one row, as
    /// [`Evaluator::bind`] binds it), and its outputs' extent is
    /// where [`entelechy_kernel::extent`] says its mode takes it from.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn planned(
        &self,
        graph: &Graph,
        nodes: &BTreeMap<&NodeId, usize>,
        node: &Node,
        version: &KernelVersion,
        runtime: &Runtime,
        externals: &BTreeMap<String, Handle>,
        domains: &BTreeMap<NodeId, Domain>,
        overrides: &BTreeMap<String, Value>,
        context: &Context,
    ) -> Planned {
        let manifest = version.manifest();
        let size = |handle: Handle| runtime.host().domain(handle).ok();
        let plain = |source: &Source| match source {
            Source::External(name) => externals.get(name).and_then(|h| size(*h)),
            Source::Node { node, .. } => domains.get(node).copied(),
        };
        // A memory port has the memory's extent: its last commit, else
        // its initial value's.
        let of_source = |source: &Source| match source {
            Source::Node { node, port } => {
                match nodes
                    .get(node)
                    .and_then(|at| graph.nodes[*at].inputs.get(port))
                {
                    Some(Binding::Previous { initial, .. }) => self
                        .ledger
                        .committed(&(node.clone(), port.clone()))
                        .and_then(size)
                        .or_else(|| plain(initial)),
                    _ => plain(source),
                }
            }
            external => plain(external),
        };
        let of_binding = |binding: &Binding| match binding {
            Binding::Now(source) => of_source(source),
            Binding::Previous {
                source: Source::Node { node, port },
                initial,
                ..
            } => self
                .ledger
                .committed(&(node.clone(), port.clone()))
                .and_then(size)
                .or_else(|| of_source(initial)),
            Binding::Previous { .. } => None,
        };
        let input = |at: usize| {
            manifest
                .inputs
                .get(at)
                .and_then(|port| node.inputs.get(&port.name))
                .and_then(of_binding)
        };
        let runs = if manifest.mode == entelechy_ir::Mode::Reduce {
            Some(Domain::Rows(1))
        } else {
            self.planned_runs(graph, node, version, &of_binding, overrides, context)
                .or_else(|| node.domain.is_none().then(|| input(0)).flatten())
        };
        let extent = match entelechy_kernel::extent(manifest.mode) {
            entelechy_kernel::Extent::Invocation => runs,
            entelechy_kernel::Extent::OneRow => Some(Domain::Rows(1)),
            entelechy_kernel::Extent::Input(at) => input(at),
        };
        let elements = match manifest.mode {
            entelechy_ir::Mode::Reduce | entelechy_ir::Mode::Prefix { .. } => {
                input(0).map(|domain| domain.count() as u64)
            }
            _ => runs.map(|domain| domain.count() as u64),
        };
        let carried = match manifest.mode {
            entelechy_ir::Mode::Scatter { base, .. } => {
                input(base as usize).map(|domain| domain.count() as u64)
            }
            _ => Some(0),
        };
        Planned {
            runs,
            extent,
            elements,
            carried,
        }
    }

    /// The domain a group's `domain` resolves to before execution; `None`
    /// without one, or when it reads a Field's value.
    fn planned_runs(
        &self,
        graph: &Graph,
        node: &Node,
        version: &KernelVersion,
        of_binding: &dyn Fn(&Binding) -> Option<Domain>,
        overrides: &BTreeMap<String, Value>,
        context: &Context,
    ) -> Option<Domain> {
        let manifest = version.manifest();
        match &node.domain {
            Some(DomainSpec::Literal(domain)) => Some(*domain),
            Some(DomainSpec::Expr(expr)) => {
                let port = |name: &str| node.inputs.get(name).and_then(of_binding);
                let param = |name: &str| {
                    let manifest_default = manifest
                        .params
                        .iter()
                        .find(|p| p.name == name)
                        .map(|p| p.default.clone());
                    match node.params.get(name) {
                        Some(ParamValue::Literal(value)) => Some(value.clone()),
                        Some(ParamValue::Graph(name)) => graph_param(graph, name, overrides),
                        None => manifest_default.or_else(|| graph_param(graph, name, overrides)),
                    }
                };
                // A domain that reads a Field's value is unknown before
                // execution, so nothing fuses into it.
                expr.resolve(&port, &param, &window_context(context), &|_, _| None)
                    .ok()
            }
            None => None,
        }
    }
}

fn state_extents_match(
    ports: Option<&[((NodeId, String), String)]>,
    ledger: &super::ledger::Ledger,
    expected: &[Option<Domain>],
    runtime: &Runtime,
) -> bool {
    let Some(ports) = ports else {
        return false;
    };
    ports.len() == expected.len()
        && ports.iter().zip(expected).all(|((key, _), wanted)| {
            let current = ledger
                .committed(key)
                .and_then(|handle| runtime.host().domain(handle).ok());
            current == *wanted
        })
}

/// What a plan reads besides the graph, each small to compare: the
/// published Kernels' revision, the caller's Fields and parameters, the
/// window, the extent of each port holding state, the pins and whether
/// fusion is on. The same graph and the same inputs make the same plan.
#[derive(PartialEq)]
pub(super) struct PlanInputs {
    kernels: u64,
    /// Deduplicated `(KernelId, Generation)` versions referenced by this
    /// graph's nodes so unrelated `Runtime::reinstate` transitions across
    /// sibling Multiverse workspaces never evict this Evaluator's L1 plan cache.
    node_generations: Vec<(KernelId, Generation)>,
    externals: BTreeMap<String, Handle>,
    overrides: BTreeMap<String, Value>,
    window: [f32; 2],
    scale: f32,
    states: Vec<Option<Domain>>,
    pinned: BTreeSet<NodeId>,
    dormant: BTreeSet<NodeId>,
    fusion: bool,
    has_device: bool,
    host_native_mask: u64,
}

/// What a plan was made from besides the graph: each node's law and
/// planned extents in order, the pins, and whether fusion is on.
pub(super) struct PlanKey {
    parts: Vec<(Generation, Planned)>,
    pinned: BTreeSet<NodeId>,
    dormant: BTreeSet<NodeId>,
    fusion: bool,
    has_device: bool,
    host_native_mask: u64,
}

/// What the plan knows of a group before execution.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Planned {
    /// The elements it runs over.
    pub runs: Option<Domain>,
    /// The extent its outputs have, which its readers see.
    pub extent: Option<Domain>,
    /// Element count used by runtime sizing (`input(0)` for reductions and
    /// prefixes, `runs` otherwise).
    pub elements: Option<u64>,
    /// Target element count carried by a scatter (`input(base)`), or `Some(0)`
    /// for other modes.
    pub carried: Option<u64>,
}

/// Resolves a node's manifest parameters from node overrides, graph params,
/// and manifest defaults; `None` if any parameter is still unresolved.
pub(super) fn resolved_params(
    graph: &Graph,
    node: &Node,
    module: &entelechy_ir::Module,
    overrides: &BTreeMap<String, Value>,
) -> Option<Vec<Value>> {
    module
        .manifest
        .params
        .iter()
        .map(|param| match node.params.get(&param.name) {
            Some(ParamValue::Literal(value)) => {
                entelechy_ir::value_as(value, param.ty, &module.structs)
            }
            Some(ParamValue::Graph(name)) => graph_param(graph, name, overrides)
                .and_then(|value| entelechy_ir::value_as(&value, param.ty, &module.structs)),
            None => Some(param.default.clone()),
        })
        .collect()
}

/// The values of a producer's extent params ([`entelechy_ir::extent_params`]):
/// its element count and its extent, as `count` and `size` give them.
fn extent_values(domain: Domain) -> [Value; 2] {
    let size = match domain {
        Domain::Rows(n) => Value::Int(n as i32),
        Domain::Grid(w, h) => Value::Vec2([w as f32, h as f32]),
        Domain::Volume(w, h, d) => Value::Vec3([w as f32, h as f32, d as f32]),
    };
    [Value::Int(domain.count() as i32), size]
}

/// A node's domain once its ports `gone` leave it, each bound to a
/// producer of extent `extent`: what it resolves to when known now, else
/// its expression with their counts and sizes read from that extent;
/// `None` when it reads a value of one, which only the Field holds.
fn without_ports(
    domain: &Option<DomainSpec>,
    runs: Option<Domain>,
    gone: &[String],
    extent: Domain,
) -> Option<Option<DomainSpec>> {
    if let Some(runs) = runs {
        return Some(Some(DomainSpec::Literal(runs)));
    }
    match domain {
        Some(DomainSpec::Expr(expr)) => {
            if expr
                .values_read()
                .iter()
                .any(|(port, _)| gone.contains(port))
            {
                return None;
            }
            let known = |port: &str| gone.iter().any(|g| g == port).then_some(extent);
            Some(Some(DomainSpec::Expr(expr.with_extents(&known))))
        }
        other => Some(other.clone()),
    }
}

/// Sets the extent params of the producer `prefix` that `manifest` reads.
fn give_extent(
    params: &mut BTreeMap<String, ParamValue>,
    manifest: &entelechy_kernel::Manifest,
    prefix: &str,
    values: &[Value; 2],
) {
    for (name, value) in entelechy_ir::extent_params(prefix).into_iter().zip(values) {
        if manifest.params.iter().any(|param| param.name == name) {
            params.insert(name, ParamValue::Literal(value.clone()));
        }
    }
}

/// The id a fused group executes under: `fused.<node>@1` with the node
/// name made id-safe.
pub(super) fn fused_id(node: &NodeId) -> KernelId {
    let segment: String = node
        .0
        .chars()
        .map(|c| match c.to_ascii_lowercase() {
            c @ ('a'..='z' | '0'..='9' | '_') => c,
            _ => '_',
        })
        .collect();
    let segment = if segment.starts_with(|c: char| c.is_ascii_digit()) || segment.is_empty() {
        format!("n{segment}")
    } else {
        segment
    };
    KernelId::new(&format!("fused.{segment}"), 1).expect("sanitized segment forms a valid id")
}

/// The id a literal-selector specialized Kernel executes under:
/// `spec.<kernel>_p<idx>_<val>@<version>`.
#[cfg(feature = "specialize")]
fn specialized_id(kernel: &KernelId, fixed: &[(u32, SpecConst)]) -> KernelId {
    use std::hash::{Hash, Hasher};
    let mut segment: String = kernel
        .name()
        .chars()
        .map(|c| match c.to_ascii_lowercase() {
            c @ ('a'..='z' | '0'..='9' | '_') => c,
            _ => '_',
        })
        .collect();
    if segment.starts_with(|c: char| c.is_ascii_digit()) || segment.is_empty() {
        segment.insert(0, 'k');
    }
    let mut suffix = String::new();
    for &(idx, val) in fixed {
        suffix.push_str("_p");
        suffix.push_str(&idx.to_string());
        suffix.push('_');
        match val {
            SpecConst::Int(n) if n < 0 => {
                suffix.push('n');
                suffix.push_str(&n.unsigned_abs().to_string());
            }
            SpecConst::Int(n) => suffix.push_str(&n.to_string()),
            SpecConst::Bool(true) => suffix.push('t'),
            SpecConst::Bool(false) => suffix.push('f'),
        }
    }
    if segment.len() + suffix.len() > 80 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        kernel.hash(&mut hasher);
        fixed.hash(&mut hasher);
        let hash = hasher.finish();
        segment.truncate(48);
        suffix = format!("_{hash:016x}");
    }
    KernelId::new(&format!("spec.{segment}{suffix}"), kernel.version())
        .expect("sanitized specialized segment forms a valid id")
}

/// A graph parameter's value: the caller's override, or its default.
pub(super) fn graph_param(
    graph: &Graph,
    name: &str,
    overrides: &BTreeMap<String, Value>,
) -> Option<Value> {
    overrides.get(name).cloned().or_else(|| {
        graph
            .params
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.default.clone())
    })
}

/// `; did you mean `x`?` for [`entelechy_abi::names::nearest`]'s match.
pub(super) fn suggest(near: &Option<String>) -> String {
    entelechy_abi::names::suggestion(near.as_deref())
}

/// Says in `group`'s plan that `producer`, which only it reads, runs
/// apart from it, and why; once a producer.
fn keep_apart(group: &mut Group, producer: &NodeId, why: String) {
    if !group.apart.iter().any(|(node, _)| node == producer) {
        group.apart.push((producer.clone(), why));
    }
}

#[derive(PartialEq, Eq)]
enum ExtentOrigin {
    Node(NodeId),
    External(String),
}

/// Follows `domain = size(port)` and inherited-input-0 links through `Map`
/// nodes to prove two dynamic-extent nodes execute over the exact same Domain.
fn extent_origin(
    groups: &[Group],
    at: &BTreeMap<NodeId, usize>,
    mut pos: usize,
) -> Option<ExtentOrigin> {
    for _ in 0..32 {
        let group = &groups[pos];
        let manifest = group.manifest();
        if manifest.mode != entelechy_ir::Mode::Map {
            return Some(ExtentOrigin::Node(group.node.id.clone()));
        }
        let port = match &group.node.domain {
            Some(DomainSpec::Expr(DomainExpr::Size(port))) => port.as_str(),
            None => manifest.inputs.first()?.name.as_str(),
            _ => return Some(ExtentOrigin::Node(group.node.id.clone())),
        };
        match group.node.inputs.get(port)? {
            Binding::Now(Source::Node { node: upstream, .. }) => {
                if let Some(&up_pos) = at.get(upstream) {
                    pos = up_pos;
                } else {
                    return Some(ExtentOrigin::Node(upstream.clone()));
                }
            }
            Binding::Now(Source::External(name)) => {
                return Some(ExtentOrigin::External(name.clone()));
            }
            Binding::Previous { .. } => return None,
        }
    }
    None
}

fn same_extent_origin(groups: &[Group], at: &BTreeMap<NodeId, usize>, a: usize, b: usize) -> bool {
    let Some(oa) = extent_origin(groups, at, a) else {
        return false;
    };
    extent_origin(groups, at, b).is_some_and(|ob| oa == ob)
}
