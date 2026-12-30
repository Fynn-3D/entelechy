//! Plan layout, per-frame working state, made-once output chilling, and
//! host/device readback slot metadata shared across frames of one plan.

use super::*;

/// A node whose outputs are made once, and its readers.
pub(super) type MadeOnce = (NodeId, Vec<NodeId>);

/// The smallest outputs let go cold once made ([`Evaluator::chill_made_once`]):
/// smaller ones cost more to make again than they hold.
const COLD_LEAST: usize = 1 << 20;

/// The nodes of a plan whose outputs are made once, each with its readers:
/// a settled node's (one that reads no clock, input, window or state,
/// runs in its turn, is never asleep, and reads only settled nodes), read
/// only by settled nodes.
fn made_once(groups: &[Group]) -> Vec<MadeOnce> {
    let at: BTreeMap<&NodeId, usize> = groups
        .iter()
        .enumerate()
        .map(|(at, group)| (&group.node.id, at))
        .collect();
    // Groups come producers first.
    let mut moving = vec![false; groups.len()];
    let mut readers: BTreeMap<&NodeId, Vec<usize>> = BTreeMap::new();
    for (index, group) in groups.iter().enumerate() {
        let requires = &group.manifest().requires;
        // (a node that may sleep keeps what it gave for its readers: never
        // let go as made once)
        let mut moves = group.node.is_async
            || !group.node.awake.is_empty()
            || requires.contains(Capability::TimeRead)
            || requires.contains(Capability::InputRead)
            || matches!(&group.node.domain, Some(DomainSpec::Expr(expr)) if expr.reads_context());
        for binding in group.node.inputs.values() {
            match binding {
                Binding::Previous { .. } => moves = true,
                Binding::Now(Source::Node { node, .. }) => {
                    moves |= at.get(node).is_some_and(|producer| moving[*producer]);
                    readers.entry(node).or_default().push(index);
                }
                Binding::Now(Source::External(_)) => {}
            }
        }
        moving[index] = moves;
    }
    groups
        .iter()
        .enumerate()
        .filter(|(index, _)| !moving[*index])
        .filter_map(|(_, group)| {
            let readers = readers.get(&group.node.id)?;
            readers.iter().all(|reader| !moving[*reader]).then(|| {
                (
                    group.node.id.clone(),
                    readers
                        .iter()
                        .map(|reader| groups[*reader].node.id.clone())
                        .collect(),
                )
            })
        })
        .collect()
}

/// The nodes whose outputs are never let go to make room: the scene's
/// outputs, the sources and first values of its state, the nodes that may
/// sleep, and the pinned.
fn held_nodes(graph: &Graph, pinned: &BTreeSet<NodeId>) -> BTreeSet<NodeId> {
    let mut held = pinned.clone();
    // What sleeps is what its readers take while it does.
    for node in &graph.nodes {
        if !node.awake.is_empty() {
            held.insert(node.id.clone());
        }
    }
    for (_, source) in &graph.outputs {
        if let Source::Node { node, .. } = source {
            held.insert(node.clone());
        }
    }
    for node in &graph.nodes {
        for binding in node.inputs.values() {
            if let Binding::Previous {
                source, initial, ..
            } = binding
            {
                for source in [source, initial] {
                    if let Source::Node { node, .. } = source {
                        held.insert(node.clone());
                    }
                }
            }
        }
    }
    held
}

/// What a frame's runs gather, and where it is, for making room.
pub(super) struct Frame {
    pub(super) executed: Vec<NodeId>,
    /// Whether each group of the plan ran, by its place.
    pub(super) ran: Vec<bool>,
    /// Whether each group produced a new output epoch on this frame.
    pub(super) changed: Vec<bool>,
    pub(super) timings: Vec<(NodeId, std::time::Duration)>,
    /// The nodes that waited for the device ([`Report::waits`]).
    pub(super) waits: Vec<(NodeId, std::time::Duration)>,
    /// The node being bound and run, and the device's wait count as it
    /// began ([`Frame::waiting_for`]).
    pub(super) waiting: Option<(NodeId, std::time::Duration)>,
    pub(super) clocked: Vec<(NodeId, std::ops::Range<usize>)>,
    /// Every node run on the frame, in order, with its device status,
    /// checked before anything commits.
    pub(super) checks: Vec<(NodeId, Vec<Box<dyn entelechy_kernel::Check>>)>,
    pub(super) placements: Vec<Placed>,
    pub(super) let_go: usize,
    /// Where each node runs and is read in the plan, what it holds, and
    /// which of its groups this frame runs.
    pub(super) layout: Arc<Layout>,
    /// Held besides the layout's: what is asked for by name.
    pub(super) asked: BTreeSet<NodeId>,
}

impl Frame {
    pub(super) fn new(layout: Arc<Layout>, asked: BTreeSet<NodeId>) -> Self {
        Self {
            executed: Vec::new(),
            ran: vec![false; layout.place.len()],
            changed: vec![false; layout.place.len()],
            timings: Vec::new(),
            waits: Vec::new(),
            waiting: None,
            clocked: Vec::new(),
            checks: Vec::new(),
            placements: Vec::new(),
            let_go: 0,
            layout,
            asked,
        }
    }

    /// Counts what the device was waited for since the node before began
    /// as that node's, `waited` being the device's wait count now, and
    /// begins counting `node`'s.
    pub(super) fn waiting_for(&mut self, node: Option<&NodeId>, waited: std::time::Duration) {
        if let Some((id, since)) = self.waiting.take() {
            let spent = waited.saturating_sub(since);
            if !spent.is_zero() {
                self.waits.push((id, spent));
            }
        }
        self.waiting = node.map(|node| (node.clone(), waited));
    }

    /// Whether `id`'s outputs are never let go on this frame.
    pub(super) fn holds(&self, id: &NodeId) -> bool {
        self.layout.held.contains(id) || self.asked.contains(id)
    }

    /// Everything never let go on this frame.
    pub(super) fn held(&self) -> BTreeSet<NodeId> {
        self.layout
            .held
            .iter()
            .chain(&self.asked)
            .cloned()
            .collect()
    }
}

/// What a plan's frames share, found once a plan: the group each node runs
/// in, where each node's outputs are last read and who reads each, what is
/// never let go (the scene's outputs, the state's sources and the pinned),
/// and, for the nodes a demand reaches, which groups run.
pub(super) struct Layout {
    pub(super) runs_at: BTreeMap<NodeId, usize>,
    pub(super) last_read: BTreeMap<NodeId, usize>,
    pub(super) readers: BTreeMap<NodeId, Vec<NodeId>>,
    pub(super) held: BTreeSet<NodeId>,
    /// Whether each group runs; every group when `None`.
    pub(super) runs: Option<Vec<bool>>,
    /// Who reads each node `<-` in the graph, fused or not, and who reads it
    /// `<~` as state or exposes it as a graph output ([`Evaluator::weigh_alike`]).
    pub(super) graph_readers: BTreeMap<NodeId, Vec<NodeId>>,
    pub(super) state_readers: BTreeMap<NodeId, Vec<NodeId>>,
    pub(super) graph_outputs: BTreeSet<NodeId>,
    /// The nodes fused into others, each once, in order.
    pub(super) absorbed: Vec<NodeId>,
    /// The nodes of the groups a frame runs, in order, and each group's
    /// place among them.
    pub(super) names: Arc<Vec<NodeId>>,
    pub(super) place: Vec<u32>,
    /// Each running group that fused others, with them.
    pub(super) fused: Arc<Vec<(NodeId, Vec<NodeId>)>>,
    /// The group each fused node runs in, by its place: a node fused into
    /// another has no run of its own, and ran when that group did.
    pub(super) fused_at: BTreeMap<NodeId, usize>,
    /// The groups that read each group `<-`, by place.
    pub(super) readers_at: Vec<Vec<usize>>,
    /// The upstream groups each group reads `<-`, by place (transpose of `readers_at`).
    pub(super) now_producers_at: Vec<Vec<usize>>,
    /// Groups cheap enough on a device that a synchronous mid-frame
    /// `same_resident` GPU flush on a non-state upstream producer costs far
    /// more than running the group inside the open batch.
    pub(super) light_sync_reader: Vec<bool>,
    /// Whether a group's key may change with nothing it reads `<-`
    /// changing while the parameters and the caller's Fields stay as they
    /// were: it reads the clock, input or state, runs off the frame, takes
    /// its domain from the window or its scale, or reads a node the plan
    /// does not run.
    pub(super) moving: Vec<bool>,
    /// Transitive closure of `moving`: whether a group itself moves or reads
    /// any upstream group that moves. Static frame-0 producers have `false`.
    pub(super) dynamic: Vec<bool>,
    /// The nodes whose outputs group `at` reads last, which a frame lets go
    /// cold once it has run when they are new frame after frame
    /// ([`CHILL_STREAK`]). What is never let go, and what an `async` node
    /// reads, is not among them.
    pub(super) chill_after: Vec<Vec<NodeId>>,
    /// Output slots of each group that the Host reads directly (`awake`,
    /// `value` in a domain, an `async` reader's inputs, or backend-declared
    /// Host-read native operation inputs).
    pub(super) host_outputs: Vec<Vec<usize>>,
    /// Groups producing inputs a downstream native operation reads in Host
    /// memory (and small `<= FEW_ELEMENTS` control chains feeding them):
    /// modest pure host-input runs prefer the ordered (CPU/JIT) backend to
    /// avoid a GPU flush and download.
    pub(super) prefer_host: Vec<bool>,
    /// Output slots of GPU producers read via `<~` by a `prefer_host` control
    /// chain: when the output is tiny (`<= SMALL_STATE_PREFETCH`), it is
    /// prefetched asynchronously right after execution so the next frame's
    /// control chain runs on CPU with zero mid-frame GPU stall.
    pub(super) state_few_prefetch: Vec<Vec<usize>>,
    /// Output slots of static (`!dynamic`) groups read by a dynamic
    /// `<= FEW_ELEMENTS` group: materialized once on Frame 1 when small so
    /// downstream control/state chains start in Host memory instead of
    /// entering a `<~` GPU self-loop.
    pub(super) static_few_outputs: Vec<Vec<usize>>,
    /// `(output_slot, reader)` pairs for each group's executing readers,
    /// prefetched when `reader` runs routed off the main device.
    pub(super) slot_readers: Vec<Vec<(usize, NodeId)>>,
    /// Pre-compiled slot bindings for every group and graph output.
    pub(super) compiled: CompiledPlan,
}

impl Layout {
    pub(super) fn new(
        graph: &Graph,
        groups: &[Group],
        pinned: &BTreeSet<NodeId>,
        host_read_outputs: &BTreeSet<String>,
        needed: Option<&BTreeSet<NodeId>>,
        runtime: &Runtime,
    ) -> Self {
        let mut last_read: BTreeMap<NodeId, usize> = BTreeMap::new();
        let mut readers: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        let mut runs_at: BTreeMap<NodeId, usize> = BTreeMap::new();
        for (at, group) in groups.iter().enumerate() {
            runs_at.insert(group.node.id.clone(), at);
            for binding in group.node.inputs.values() {
                if let Binding::Now(Source::Node { node, .. }) = binding {
                    last_read.insert(node.clone(), at);
                    readers
                        .entry(node.clone())
                        .or_default()
                        .push(group.node.id.clone());
                }
            }
        }
        let runs = needed.map(|needed| {
            groups
                .iter()
                .map(|group| needed.contains(&group.node.id))
                .collect()
        });
        let mut graph_readers: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        let mut state_readers: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        let mut graph_outputs: BTreeSet<NodeId> = BTreeSet::new();
        let mut kept: BTreeSet<NodeId> = BTreeSet::new();
        for (_, source) in &graph.outputs {
            if let Source::Node { node, .. } = source {
                graph_outputs.insert(node.clone());
                kept.insert(node.clone());
            }
        }
        for reader in &graph.nodes {
            for binding in reader.inputs.values() {
                match binding {
                    Binding::Now(Source::Node { node, .. }) => graph_readers
                        .entry(node.clone())
                        .or_default()
                        .push(reader.id.clone()),
                    Binding::Previous {
                        source: Source::Node { node, .. },
                        ..
                    } => {
                        state_readers
                            .entry(node.clone())
                            .or_default()
                            .push(reader.id.clone());
                        kept.insert(node.clone());
                    }
                    _ => {}
                }
            }
        }
        let mut deps = Vec::with_capacity(groups.len());
        let mut moving = Vec::with_capacity(groups.len());
        let mut dynamic = Vec::with_capacity(groups.len());
        for group in groups {
            let requires = &group.manifest().requires;
            // A domain written from counts, values and parameters is as its
            // inputs and the parameters are; one that reads the window or
            // its scale moves with the evaluation's context.
            let mut moves = group.node.is_async
                || requires.contains(Capability::TimeRead)
                || requires.contains(Capability::InputRead)
                || matches!(&group.node.domain, Some(DomainSpec::Expr(expr)) if expr.reads_context());
            let mut reads = Vec::new();
            for binding in group.node.inputs.values() {
                match binding {
                    Binding::Now(Source::Node { node, .. }) => match runs_at.get(node) {
                        Some(at) => reads.push(*at),
                        None => moves = true,
                    },
                    // A caller's Field is keyed by its handle, and a frame
                    // leans only under the same Fields ([`Quiet`]).
                    Binding::Now(Source::External(_)) => {}
                    Binding::Previous { .. } => moves = true,
                }
            }
            let dyn_now = moves
                || reads
                    .iter()
                    .any(|&p| dynamic.get(p).copied().unwrap_or(false));
            deps.push(reads);
            moving.push(moves);
            dynamic.push(dyn_now);
        }
        let held = held_nodes(graph, pinned);
        let mut chill_after = vec![Vec::new(); groups.len()];
        for (at, group) in groups.iter().enumerate() {
            let id = &group.node.id;
            let read_by_async = groups
                .iter()
                .enumerate()
                .any(|(reader, g)| g.node.is_async && deps[reader].contains(&at));
            if !held.contains(id)
                && !kept.contains(id)
                && !read_by_async
                && let Some(last) = last_read.get(id)
            {
                chill_after[*last].push(id.clone());
            }
        }
        let absorbed: BTreeSet<&NodeId> = groups.iter().flat_map(|g| g.absorbed.iter()).collect();
        let running = |at: usize| runs.as_ref().is_none_or(|runs: &Vec<bool>| runs[at]);
        let mut names = Vec::new();
        let mut place = vec![u32::MAX; groups.len()];
        let mut fused = Vec::new();
        for (at, group) in groups.iter().enumerate() {
            if running(at) {
                place[at] = names.len() as u32;
                names.push(group.node.id.clone());
                if !group.absorbed.is_empty() {
                    fused.push((group.node.id.clone(), group.absorbed.clone()));
                }
            }
        }
        let mut readers_at = vec![Vec::new(); groups.len()];
        for (at, reads) in deps.iter().enumerate() {
            for read in reads {
                readers_at[*read].push(at);
            }
        }
        let fused_at: BTreeMap<NodeId, usize> = fused
            .iter()
            .filter_map(|(group, absorbed)| Some((runs_at.get(group)?, absorbed)))
            .flat_map(|(at, absorbed)| absorbed.iter().map(|node| (node.clone(), *at)))
            .collect();
        let output_slot = |producer: &NodeId, port: &str| -> Option<(usize, usize)> {
            let at = *runs_at.get(producer)?;
            let slot = groups[at]
                .manifest()
                .outputs
                .iter()
                .position(|output| output.name == port)?;
            Some((at, slot))
        };
        let mut host_outputs = vec![Vec::new(); groups.len()];
        let mut prefer_host = vec![false; groups.len()];
        let mut state_few_prefetch = vec![Vec::new(); groups.len()];
        let mut static_few_outputs = vec![Vec::new(); groups.len()];
        let mut slot_readers: Vec<Vec<(usize, NodeId)>> = vec![Vec::new(); groups.len()];
        let light_sync_reader: Vec<bool> = groups
            .iter()
            .map(|group| {
                if group.node.is_async || group.chain.is_some() || group.version.native().is_some()
                {
                    return false;
                }
                let Some(module) = group.version.module() else {
                    return false;
                };
                if module.typical_reads_params() {
                    return false;
                }
                let typical = module.typical_work();
                match group.node.domain {
                    Some(DomainSpec::Literal(domain)) => {
                        let count = domain.count() as u64;
                        count <= 2_048 && count.saturating_mul(typical) <= 131_072
                    }
                    // Single-input inherited domain (`None`): when its sole
                    // producer has `outputs_bytes <= SMALL_COMPARED` (<= 1024
                    // 4-byte elements), `typical <= 128` is <= 131,072 ops
                    // (~0.02 ms on GPU vs 0.5-2.5 ms for a sync flush).
                    None => group.node.inputs.len() == 1 && typical <= 128,
                    Some(DomainSpec::Expr(_)) => false,
                }
            })
            .collect();
        let mark_host = |host_outputs: &mut [Vec<usize>], at: usize, slot: usize| {
            if !host_outputs[at].contains(&slot) {
                host_outputs[at].push(slot);
            }
        };
        if !host_read_outputs.is_empty() {
            for (out_name, source) in &graph.outputs {
                if host_read_outputs.contains(out_name)
                    && let Source::Node {
                        node: producer,
                        port,
                    } = source
                    && let Some((at, out_slot)) = output_slot(producer, port)
                {
                    mark_host(&mut host_outputs, at, out_slot);
                    prefer_host[at] = true;
                }
            }
        }
        for node in &graph.nodes {
            for awake in &node.awake {
                if let Source::Node {
                    node: producer,
                    port,
                } = &awake.source
                    && let Some((at, slot)) = output_slot(producer, port)
                {
                    mark_host(&mut host_outputs, at, slot);
                }
            }
        }
        for (reader_at, group) in groups.iter().enumerate() {
            let reader_is_dynamic_few = dynamic[reader_at]
                && matches!(
                    group.node.domain,
                    Some(DomainSpec::Literal(domain))
                        if domain.count() as u64 <= entelechy_kernel::FEW_ELEMENTS
                );
            if let Some(DomainSpec::Expr(expr)) = &group.node.domain {
                let indirect_port =
                    matches!(group.manifest().mode, entelechy_ir::Mode::Scatter { .. })
                        .then(|| {
                            if group.node.is_async {
                                return None;
                            }
                            let spec = expr.indirect_rows_spec()?;
                            if !runtime
                                .supports_indirect_scatter(&group.version, spec.max_expr.is_some())
                            {
                                return None;
                            }
                            let slot = group
                                .manifest()
                                .inputs
                                .iter()
                                .position(|i| i.name == spec.port)?;
                            (group.manifest().inputs[slot].element() == Type::Int)
                                .then_some(spec.port)
                        })
                        .flatten();
                for (in_port, _) in expr.values_read() {
                    if indirect_port.as_deref() == Some(in_port.as_str()) {
                        continue;
                    }
                    if let Some(binding) = group.node.inputs.get(&in_port) {
                        let source = match binding {
                            Binding::Now(source) | Binding::Previous { source, .. } => source,
                        };
                        if let Source::Node {
                            node: producer,
                            port,
                        } = source
                            && let Some((at, slot)) = output_slot(producer, port)
                        {
                            mark_host(&mut host_outputs, at, slot);
                        }
                    }
                }
            }
            if let Some(op) = group.version.native() {
                let inputs = &group.version.manifest().inputs;
                for &slot in runtime.native_host_inputs(op) {
                    if let Some(port) = inputs.get(slot)
                        && let Some(binding) = group.node.inputs.get(&port.name)
                    {
                        let source = match binding {
                            Binding::Now(source) | Binding::Previous { source, .. } => source,
                        };
                        if let Source::Node {
                            node: producer,
                            port,
                        } = source
                            && let Some((at, out_slot)) = output_slot(producer, port)
                        {
                            mark_host(&mut host_outputs, at, out_slot);
                            prefer_host[at] = true;
                        }
                    }
                }
            }
            for binding in group.node.inputs.values() {
                if reader_is_dynamic_few {
                    let initial = match binding {
                        Binding::Previous { initial, .. } => Some(initial),
                        Binding::Now(_) => None,
                    };
                    if let Some(Source::Node {
                        node: producer,
                        port,
                    }) = initial
                        && let Some((at, slot)) = output_slot(producer, port)
                        && !dynamic[at]
                    {
                        mark_host(&mut static_few_outputs, at, slot);
                    }
                }
                let source = match binding {
                    Binding::Now(source) | Binding::Previous { source, .. } => source,
                };
                if let Source::Node {
                    node: producer,
                    port,
                } = source
                    && let Some((at, slot)) = output_slot(producer, port)
                {
                    if reader_is_dynamic_few && !dynamic[at] {
                        mark_host(&mut static_few_outputs, at, slot);
                    }
                    if group.node.is_async {
                        mark_host(&mut host_outputs, at, slot);
                    } else {
                        let pair = (slot, group.node.id.clone());
                        if !slot_readers[at].contains(&pair) {
                            slot_readers[at].push(pair);
                        }
                    }
                }
            }
        }
        // Identify statically small (`<= FEW_ELEMENTS`) control groups in
        // topological order, then propagate `prefer_host` backward through
        // `<= FEW_ELEMENTS` control chains and mark tiny `<~` feedback slots
        // for early async prefetch so downstream `native_host_inputs` (such as
        // `native.trace@2` `instances`) never stall mid-frame on GPU readbacks.
        let mut few_group = vec![false; groups.len()];
        for (idx, group) in groups.iter().enumerate() {
            few_group[idx] = match group.node.domain {
                Some(DomainSpec::Literal(domain)) => {
                    domain.count() as u64 <= entelechy_kernel::FEW_ELEMENTS
                }
                None if !group.node.inputs.is_empty()
                    && group.version.native().is_none()
                    && !matches!(group.manifest().mode, entelechy_ir::Mode::Reduce) =>
                {
                    group.node.inputs.values().all(|binding| match binding {
                        Binding::Now(Source::Node { node, .. })
                        | Binding::Previous {
                            source: Source::Node { node, .. },
                            ..
                        } => runs_at.get(node).is_some_and(|&p| few_group[p]),
                        _ => false,
                    })
                }
                _ => false,
            };
        }
        loop {
            let mut changed = false;
            for reader_at in (0..groups.len()).rev() {
                if !prefer_host[reader_at] {
                    continue;
                }
                for binding in groups[reader_at].node.inputs.values() {
                    match binding {
                        Binding::Now(Source::Node {
                            node: producer,
                            port,
                        }) => {
                            if let Some((at, slot)) = output_slot(producer, port)
                                && few_group[at]
                            {
                                mark_host(&mut host_outputs, at, slot);
                                if !prefer_host[at] {
                                    prefer_host[at] = true;
                                    changed = true;
                                }
                            }
                        }
                        Binding::Previous {
                            source:
                                Source::Node {
                                    node: producer,
                                    port,
                                },
                            ..
                        } => {
                            if let Some((at, slot)) = output_slot(producer, port) {
                                if at != reader_at {
                                    mark_host(&mut state_few_prefetch, at, slot);
                                }
                                if few_group[at] && !prefer_host[at] {
                                    prefer_host[at] = true;
                                    changed = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let compiled = CompiledPlan::new(graph, groups, &runs_at);
        Self {
            runs_at,
            last_read,
            readers,
            held,
            runs,
            graph_readers,
            state_readers,
            graph_outputs,
            absorbed: absorbed.into_iter().cloned().collect(),
            names: Arc::new(names),
            place,
            fused_at,
            fused: Arc::new(fused),
            readers_at,
            now_producers_at: deps,
            light_sync_reader,
            moving,
            dynamic,
            chill_after,
            host_outputs,
            prefer_host,
            state_few_prefetch,
            static_few_outputs,
            slot_readers,
            compiled,
        }
    }

    /// Whether group `at` runs.
    pub(super) fn runs(&self, at: usize) -> bool {
        self.runs.as_ref().is_none_or(|runs| runs[at])
    }

    /// Marks the groups reading group `at` to bind: its outputs changed.
    pub(super) fn touch_readers(&self, at: usize, dirty: &mut [bool]) {
        for reader in &self.readers_at[at] {
            dirty[*reader] = true;
        }
    }
}

/// A plan's layout, with the plan and the reach it was found for.
pub(super) struct LayoutFor {
    groups: Arc<Vec<Group>>,
    needed: Option<Arc<BTreeSet<NodeId>>>,
    layout: Arc<Layout>,
}

impl Evaluator {
    /// The layout of plan `groups` for the nodes `needed` reaches, kept
    /// while both are the ones it was found for.
    pub(super) fn layout_of(
        &mut self,
        graph: &Graph,
        groups: &Arc<Vec<Group>>,
        needed: Option<&Arc<BTreeSet<NodeId>>>,
        runtime: &Runtime,
    ) -> Arc<Layout> {
        if let Some(known) = &self.layout
            && Arc::ptr_eq(&known.groups, groups)
            && match (&known.needed, needed) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
        {
            return Arc::clone(&known.layout);
        }
        let eff_pinned = self.effective_pinned();
        let layout = Arc::new(Layout::new(
            graph,
            groups,
            &eff_pinned,
            &self.host_outputs,
            needed.map(|needed| needed.as_ref()),
            runtime,
        ));
        self.layout = Some(LayoutFor {
            groups: Arc::clone(groups),
            needed: needed.cloned(),
            layout: Arc::clone(&layout),
        });
        layout
    }

    /// Lets go cold, once the frame is done, the outputs made once
    /// ([`made_once`]) whose readers all hold what they made of them,
    /// larger than [`COLD_LEAST`]. Nothing reads them again until
    /// something upstream, or a reader's Kernel or parameters, change; then
    /// they are made again ([`Evaluator::warm`]). What `held` names stays.
    pub(super) fn chill_made_once(
        &mut self,
        groups: &Arc<Vec<Group>>,
        held: &BTreeSet<NodeId>,
        runtime: &mut Runtime,
    ) {
        // Which they are is the plan's, found once a plan.
        if !self
            .made_once
            .as_ref()
            .is_some_and(|(plan, _)| Arc::ptr_eq(plan, groups))
        {
            self.made_once = Some((Arc::clone(groups), made_once(groups)));
        }
        let Some((_, made)) = &self.made_once else {
            return;
        };
        let has = |id: &NodeId| self.ledger.entry(id).is_some() || self.ledger.cold(id).is_some();
        let chilled: Vec<NodeId> =
            made.iter()
                .filter(|(id, readers)| {
                    !held.contains(id)
                        && self.ledger.entry(id).is_some_and(|cached| {
                            outputs_bytes(runtime, &cached.outputs) >= COLD_LEAST
                        })
                        && readers.iter().all(has)
                })
                .map(|(id, _)| id.clone())
                .collect();
        for id in chilled {
            self.chill(&id, runtime);
        }
    }
}
