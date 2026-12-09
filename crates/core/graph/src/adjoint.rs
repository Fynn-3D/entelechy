//! Single-frame reverse-mode automatic differentiation over a [`Graph`].
//!
//! Walks the active subgraph from a seeded output cotangent (`∂L / ∂Y`) back
//! to requested upstream Fields (`NodeOutput`, `External`) and parameters
//! (`GraphParam`, `NodeParam`) in reverse topological order, invoking
//! IR-synthesized VJP Kernels ([`entelechy_ir::adjoint`]) through detached
//! [`KernelVersion`]s on the existing `Runtime` (`cpu`, `jit`, or `gpu`).
//!
//! Fan-out gradient accumulation runs directly on-device via synthesized
//! pointwise `Mode::Map` add Kernels with zero CPU readback. `<~` feedback
//! bindings stop cleanly at the frame boundary, providing a natural hook for
//! future multi-frame backpropagation through time (BPTT).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;

use entelechy_abi::{
    Capabilities, Capability, Context, Domain, FieldData, Handle, HostError, Invocation, PortType,
    Scalar, Schema, Shape, Type, Value,
};
use entelechy_ir::adjoint::{AdjointError, AdjointKernel, AdjointKind, AdjointTarget, adjoint};
use entelechy_ir::{
    BinaryOp, Function, Instruction, KernelId, Manifest, Mode, Module, Op, Port, StructDef,
    ValueId, optimize, template, validate,
};
use entelechy_kernel::{ExecutionError, Generation, KernelVersion, PrepareError, Runtime};

use crate::{
    Binding, DomainSpec, EvaluateError, Evaluator, Graph, GraphError, Node, NodeId, ParamValue,
    Source,
};

pub use crate::adjoint_expand::{ExpandedAdjoints, expand_adjoints};
use crate::adjoint_expand::{flat_type_for_logical, logical_scalars};
pub use crate::bptt::{BpttConfig, MAX_BPTT_STEPS, differentiate_trajectory};

/// A quantity in a [`Graph`] to differentiate with respect to.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GradTarget {
    /// A top-level graph parameter (`param name: T;`); gradients from every
    /// node binding this graph parameter are summed automatically.
    GraphParam(String),
    /// A specific parameter on a specific node.
    NodeParam {
        /// Target node id.
        node: NodeId,
        /// Parameter name on that node's Kernel.
        param: String,
    },
    /// An output port of a node within the frame (e.g. a weights or geometry
    /// Field).
    NodeOutput {
        /// Producing node id.
        node: NodeId,
        /// Output port name.
        port: String,
    },
    /// An external input Field supplied to the graph.
    External(String),
}

/// How the output cotangent (`∂L / ∂(node.port)`) is supplied to
/// [`differentiate_graph`].
#[derive(Clone, Debug)]
pub enum SeedSpec {
    /// An explicit caller-owned cotangent Field [`Handle`] matching
    /// `(node, port)`'s shape and schema. Never released by
    /// [`differentiate_graph`].
    Handle(Handle),
    /// Construct the cotangent Field directly against the forward primal's
    /// `(Schema, Domain)`, seeding `scale` at `at` (or uniformly across all
    /// elements when `at` is `None`) and logical scalar lane `scalar_index`
    /// (or every floating-point scalar lane when `scalar_index` is `None`).
    Construct {
        /// Element coordinate `[x, y, z]` (`None` = all elements uniformly).
        at: Option<[u32; 3]>,
        /// Logical scalar index within an element (matching
        /// [`entelechy_ir::number_names`] order; `None` = every floating-point
        /// scalar lane).
        scalar_index: Option<usize>,
        /// Scalar multiplier (`1.0` for standard `∂out / ∂wrt`).
        scale: f64,
    },
}

/// Output cotangent seeding the reverse-mode pass (`∂L / ∂(node.port)`).
#[derive(Clone, Debug)]
pub struct GradSeed {
    /// Target node producing the scalar or tensor loss.
    pub node: NodeId,
    /// Output port name on `node`.
    pub port: String,
    /// How the cotangent Field is supplied or constructed.
    pub spec: SeedSpec,
}

impl GradSeed {
    /// Creates a [`GradSeed`] from an existing caller-owned cotangent [`Handle`].
    pub fn new(node: impl Into<NodeId>, port: impl Into<String>, cotangent: Handle) -> Self {
        Self {
            node: node.into(),
            port: port.into(),
            spec: SeedSpec::Handle(cotangent),
        }
    }

    /// Creates a [`GradSeed`] from a declarative [`SeedSpec`].
    pub fn from_spec(node: impl Into<NodeId>, port: impl Into<String>, spec: SeedSpec) -> Self {
        Self {
            node: node.into(),
            port: port.into(),
            spec,
        }
    }

    /// Allocates a 1-element `Rows` cotangent Field seeding `1.0` at scalar
    /// word index `word_index` (for example `0` for a `Float` loss or the
    /// `sum` field of `LiveLoss { sum: Float; count: Int; }`).
    pub fn scalar_one(
        runtime: &mut Runtime,
        schema: Schema,
        word_index: usize,
    ) -> Result<Handle, HostError> {
        let mut words = vec![0u32; schema.value_words()];
        if let Some(slot) = words.get_mut(word_index) {
            match schema.scalars().get(word_index) {
                Some(Scalar::Double) => {
                    let bits = 1.0f64.to_bits();
                    *slot = bits as u32;
                    if let Some(hi) = words.get_mut(word_index + 1) {
                        *hi = (bits >> 32) as u32;
                    }
                }
                _ => {
                    *slot = 1.0f32.to_bits();
                }
            }
        }
        let data = FieldData::from_values(schema, Domain::Rows(1), &words)?;
        runtime.host_mut().adopt(data)
    }
}

/// Gradients produced by [`differentiate_graph`] or [`differentiate_trajectory`].
#[derive(Clone, Debug, Default)]
pub struct GraphGradients {
    /// Scalar objective value `L = ⟨cotangent, Y⟩` evaluated at the seeded
    /// output when seeded via [`SeedSpec::Construct`].
    pub value: Option<f64>,
    /// Field gradients (`NodeOutput` and `External` targets). The caller owns
    /// these handles and should release them via [`GraphGradients::release_all`]
    /// when finished.
    pub fields: BTreeMap<GradTarget, Handle>,
    /// Parameter gradients (`GraphParam` and `NodeParam` targets).
    pub params: BTreeMap<GradTarget, Value>,
    /// Nodes whose VJP Kernels executed during the reverse sweep, in execution
    /// (reverse topological) order.
    pub nodes_differentiated: Vec<NodeId>,
    /// Number of forward/reverse time steps differentiated (`1` for single-frame
    /// AD, `> 1` for multi-frame BPTT).
    pub steps: usize,
    /// Number of `<~` state checkpoints stored during the forward rollout (`0`
    /// for single-frame AD).
    pub checkpoints: usize,
    /// Number of checkpointed segment forward steps recomputed during the
    /// backward pass (`0` for single-frame AD or uncheckpointed full tape).
    pub recomputations: usize,
}

impl GraphGradients {
    /// Releases every Field handle held in [`Self::fields`].
    pub fn release_all(&mut self, runtime: &mut Runtime) {
        let handles: Vec<Handle> = self.fields.values().copied().collect();
        self.fields.clear();
        for h in handles {
            let _ = runtime.release(h);
        }
    }
}

/// Errors returned while differentiating a [`Graph`].
#[derive(Debug)]
pub enum GraphAdjointError {
    /// The graph structure is invalid (e.g. cycle or missing node).
    Graph(GraphError),
    /// Resolving forward inputs or domains failed.
    Evaluate(EvaluateError),
    /// Synthesizing the IR adjoint failed for `node`.
    Adjoint {
        /// Node whose Kernel could not be differentiated.
        node: NodeId,
        /// Underlying IR adjoint diagnostic.
        error: AdjointError,
    },
    /// Preparing a synthesized VJP or helper Kernel on the backend failed.
    Prepare(PrepareError),
    /// Executing a forward or reverse Kernel failed.
    Execution {
        /// Node being evaluated or differentiated.
        node: NodeId,
        /// Execution error.
        error: ExecutionError,
    },
    /// Host allocation or readback failed.
    Host(HostError),
    /// Invalid differentiation request (missing target, unknown port, or native op).
    Invalid(String),
}

impl fmt::Display for GraphAdjointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(e) => write!(f, "graph error: {e}"),
            Self::Evaluate(e) => write!(f, "evaluation error: {e}"),
            Self::Adjoint { node, error } => {
                write!(f, "cannot differentiate node `{node}`: {error}")
            }
            Self::Prepare(e) => write!(f, "failed to prepare adjoint kernel: {e}"),
            Self::Execution { node, error } => {
                write!(f, "adjoint execution failed at node `{node}`: {error}")
            }
            Self::Host(e) => write!(f, "host error during adjoint: {e}"),
            Self::Invalid(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for GraphAdjointError {}

impl From<GraphError> for GraphAdjointError {
    fn from(e: GraphError) -> Self {
        Self::Graph(e)
    }
}

impl From<EvaluateError> for GraphAdjointError {
    fn from(e: EvaluateError) -> Self {
        Self::Evaluate(e)
    }
}

impl From<PrepareError> for GraphAdjointError {
    fn from(e: PrepareError) -> Self {
        Self::Prepare(e)
    }
}

impl From<HostError> for GraphAdjointError {
    fn from(e: HostError) -> Self {
        Self::Host(e)
    }
}

/// Prepared, detached VJP Kernels cached per `(KernelId, Generation, Target)`.
#[derive(Clone)]
pub(crate) struct CompiledAdjoint {
    pub(crate) kind: AdjointKind,
    pub(crate) cotangents_first: bool,
    pub(crate) vjp: Arc<KernelVersion>,
    pub(crate) reconstruct: Option<Arc<KernelVersion>>,
}

/// Reusable cache of prepared VJP Kernels, on-device fan-out add Kernels, and
/// synthesized graph-expansion helper Kernels.
#[derive(Default)]
pub struct AdjointCache {
    vjps: HashMap<(KernelId, Generation, AdjointTarget), CompiledAdjoint>,
    adders: HashMap<(Shape, Vec<Scalar>), Arc<KernelVersion>>,
    pub(crate) helpers: HashMap<u64, Arc<KernelVersion>>,
}

impl AdjointCache {
    /// Creates an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all cached detached versions (for example when switching runtimes).
    pub fn clear(&mut self) {
        self.vjps.clear();
        self.adders.clear();
        self.helpers.clear();
    }

    pub(crate) fn get_or_prepare_vjp(
        &mut self,
        node: &NodeId,
        version: &Arc<KernelVersion>,
        target: AdjointTarget,
        runtime: &mut Runtime,
    ) -> Result<CompiledAdjoint, GraphAdjointError> {
        let key = (version.id().clone(), version.generation(), target);
        if let Some(hit) = self.vjps.get(&key) {
            return Ok(hit.clone());
        }
        let module = version.module().ok_or_else(|| {
            GraphAdjointError::Invalid(format!(
                "node `{node}` runs native op `{}`, which has no differentiable IR module",
                version.id()
            ))
        })?;
        let built: AdjointKernel =
            adjoint(module, target).map_err(|error| GraphAdjointError::Adjoint {
                node: node.clone(),
                error,
            })?;
        let vjp_id = built.vjp.manifest.id.clone();
        let vjp_cand = runtime.prepare_module(built.vjp, "")?;
        let vjp_ver = runtime.detach(vjp_cand, vjp_id);

        let recon_ver = match built.reconstruct {
            Some(recon) => {
                let rid = recon.manifest.id.clone();
                let rc = runtime.prepare_module(recon, "")?;
                Some(runtime.detach(rc, rid))
            }
            None => None,
        };

        let compiled = CompiledAdjoint {
            kind: built.kind,
            cotangents_first: built.cotangents_first,
            vjp: vjp_ver,
            reconstruct: recon_ver,
        };
        self.vjps.insert(key, compiled.clone());
        Ok(compiled)
    }

    /// Prepares (or retrieves) a pointwise `Mode::Map` Kernel adding two
    /// identically laid out Fields on-device (for fan-out gradient accumulation).
    pub(crate) fn get_or_prepare_adder(
        &mut self,
        shape: Shape,
        schema: &Schema,
        runtime: &mut Runtime,
    ) -> Result<Arc<KernelVersion>, GraphAdjointError> {
        let key = (shape, schema.scalars().to_vec());
        if let Some(hit) = self.adders.get(&key) {
            return Ok(Arc::clone(hit));
        }
        let module = build_field_add_module(shape, schema)?;
        let id = module.manifest.id.clone();
        let cand = runtime.prepare_module(module, "")?;
        let ver = runtime.detach(cand, id);
        self.adders.insert(key, Arc::clone(&ver));
        Ok(ver)
    }
}

/// Executes a single-kernel reverse-mode VJP directly on `runtime`, returning
/// the resulting gradient [`Handle`] (owned by the caller).
///
/// Useful both internally inside [`differentiate_graph`] and for direct
/// single-Kernel gradient verification against finite differences.
#[allow(clippy::too_many_arguments)]
pub fn execute_adjoint_kernel(
    node: &NodeId,
    version: &Arc<KernelVersion>,
    target: AdjointTarget,
    fwd_invocation: &Invocation,
    cotangents: &[Handle],
    cache: &mut AdjointCache,
    runtime: &mut Runtime,
) -> Result<Handle, GraphAdjointError> {
    let compiled = cache.get_or_prepare_vjp(node, version, target, runtime)?;
    let exec = |node: &NodeId, ver: &Arc<KernelVersion>, inv: &Invocation, rt: &mut Runtime| {
        rt.execute(ver, inv)
            .map_err(|error| GraphAdjointError::Execution {
                node: node.clone(),
                error,
            })
    };

    // The execution domain of the forward kernel: for `Mode::Reduce`, the
    // forward `Invocation::domain` is `Rows(1)` (the reduced output), whereas
    // each element ran over `fwd_invocation.inputs[0]`'s domain.
    let exec_domain = match version.manifest().mode {
        Mode::Reduce => runtime.host().domain(fwd_invocation.inputs[0])?,
        _ => fwd_invocation.domain,
    };

    match compiled.kind {
        AdjointKind::PointwiseMap => {
            let inputs = pack_handles(
                compiled.cotangents_first,
                &fwd_invocation.inputs,
                cotangents,
                None,
            );
            let inv = Invocation {
                inputs,
                params: fwd_invocation.params.clone(),
                domain: exec_domain,
                context: fwd_invocation.context,
            };
            let outs = exec(node, &compiled.vjp, &inv, runtime)?;
            Ok(outs[0])
        }
        AdjointKind::ParamReduce => {
            let inputs = pack_handles(
                compiled.cotangents_first,
                &fwd_invocation.inputs,
                cotangents,
                None,
            );
            let inv = Invocation {
                inputs,
                params: fwd_invocation.params.clone(),
                domain: Domain::Rows(1),
                context: fwd_invocation.context,
            };
            let outs = exec(node, &compiled.vjp, &inv, runtime)?;
            Ok(outs[0])
        }
        AdjointKind::FixedPointScatter { float_words } => {
            let AdjointTarget::Input(in_idx) = target else {
                unreachable!()
            };
            let target_handle = fwd_invocation.inputs[in_idx as usize];
            let target_domain = runtime.host().domain(target_handle)?;
            let acc_len = target_domain.count().saturating_mul(float_words as usize);
            let acc_handle = runtime.host_mut().create(
                Schema::new(vec![Scalar::Int; 4]),
                Domain::Rows(acc_len.max(1) as u32),
            )?;
            let inputs = pack_handles(
                compiled.cotangents_first,
                &fwd_invocation.inputs,
                cotangents,
                Some(acc_handle),
            );
            let scatter_inv = Invocation {
                inputs,
                params: fwd_invocation.params.clone(),
                domain: exec_domain,
                context: fwd_invocation.context,
            };
            let scatter_res = exec(node, &compiled.vjp, &scatter_inv, runtime);
            let _ = runtime.release(acc_handle);
            let scatter_outs = scatter_res?;
            let accumulated = scatter_outs[0];

            let recon_ver = compiled.reconstruct.as_ref().expect("reconstruct module");
            let recon_inv = Invocation {
                inputs: vec![accumulated, target_handle],
                params: Vec::new(),
                domain: target_domain,
                context: fwd_invocation.context,
            };
            let recon_res = exec(node, recon_ver, &recon_inv, runtime);
            let _ = runtime.release(accumulated);
            let recon_outs = recon_res?;
            Ok(recon_outs[0])
        }
    }
}

/// Computes single-frame reverse-mode gradients of `seed` (`∂L / ∂(seed.node.seed.port)`)
/// with respect to every target in `targets` across `graph`.
///
/// The forward state of `evaluator` is read without mutating committed `<~`
/// state; any fused or cold intermediate ancestor is materialized ephemerally
/// and released cleanly before returning.
#[allow(clippy::too_many_arguments)]
pub fn differentiate_graph(
    evaluator: &mut Evaluator,
    graph: &Graph,
    runtime: &mut Runtime,
    cache: &mut AdjointCache,
    externals: &BTreeMap<String, Handle>,
    context: &Context,
    params: &BTreeMap<String, Value>,
    seed: GradSeed,
    targets: &[GradTarget],
) -> Result<GraphGradients, GraphAdjointError> {
    // If the graph contains `.esn` `grad` nodes, expand them into concrete IR
    // VJP nodes first so `op: "grad"` works seamlessly (including 2nd-order AD).
    if graph.has_adjoints()
        && let Some(exp) = expand_adjoints(graph, runtime, cache, externals)?
    {
        let mut mapped_seed = seed;
        if let Some((n, p)) = exp
            .port_aliases
            .get(&(mapped_seed.node.clone(), mapped_seed.port.clone()))
        {
            mapped_seed.node = n.clone();
            mapped_seed.port = p.clone();
        }
        let mapped_targets: Vec<GradTarget> = targets
            .iter()
            .map(|t| match t {
                GradTarget::NodeOutput { node, port } => {
                    if let Some((n, p)) = exp.port_aliases.get(&(node.clone(), port.clone())) {
                        GradTarget::NodeOutput {
                            node: n.clone(),
                            port: p.clone(),
                        }
                    } else {
                        t.clone()
                    }
                }
                other => other.clone(),
            })
            .collect();
        let mut grads = differentiate_graph(
            evaluator,
            &exp.graph,
            runtime,
            cache,
            externals,
            context,
            params,
            mapped_seed,
            &mapped_targets,
        )?;
        // Remap aliased Field gradient keys back to the caller's original targets.
        let mut remapped_fields = BTreeMap::new();
        for (orig, mapped) in targets.iter().zip(&mapped_targets) {
            if let Some(h) = grads.fields.remove(mapped) {
                remapped_fields.insert(orig.clone(), h);
            }
        }
        grads.fields = remapped_fields;
        return Ok(grads);
    }

    let order = graph.order()?;
    let by_id = graph.index();
    let Some(&seed_idx) = by_id.get(&seed.node) else {
        return Err(GraphAdjointError::Invalid(format!(
            "seed node `{}` does not exist in graph",
            seed.node
        )));
    };

    // 1. Collect backward-reachable nodes from `seed.node` through `Binding::Now`
    //    (plus uninitialized `<~` initial sources so scenes with feedback state
    //    can be differentiated even before frame 1 commits state).
    let mut ancestors: BTreeSet<NodeId> = BTreeSet::new();
    let mut stack = vec![seed_idx];
    while let Some(idx) = stack.pop() {
        let node = &graph.nodes[idx];
        if !ancestors.insert(node.id.clone()) {
            continue;
        }
        for binding in node.inputs.values() {
            match binding {
                Binding::Now(Source::Node { node: up, .. }) => {
                    if let Some(&up_idx) = by_id.get(up) {
                        stack.push(up_idx);
                    }
                }
                Binding::Previous {
                    source, initial, ..
                } => {
                    let has_state = match source {
                        Source::Node { node: sn, port: sp } => {
                            evaluator.committed_state(sn, sp).is_some()
                        }
                        Source::External(name) => externals.contains_key(name),
                    };
                    if !has_state
                        && let Source::Node { node: init_up, .. } = initial
                        && let Some(&up_idx) = by_id.get(init_up)
                    {
                        stack.push(up_idx);
                    }
                }
                Binding::Now(Source::External(_)) => {}
            }
        }
    }

    // 2. Collect forward-reachable nodes from `targets` through `Binding::Now`.
    let target_set: BTreeSet<GradTarget> = targets.iter().cloned().collect();
    let mut forward_active: BTreeSet<NodeId> = BTreeSet::new();
    let mut forward_sources: BTreeSet<(NodeId, String)> = BTreeSet::new();
    let mut forward_exts: BTreeSet<String> = BTreeSet::new();

    for t in targets {
        match t {
            GradTarget::NodeOutput { node, port } => {
                forward_sources.insert((node.clone(), port.clone()));
            }
            GradTarget::External(name) => {
                forward_exts.insert(name.clone());
            }
            GradTarget::NodeParam { node, .. } => {
                if ancestors.contains(node) {
                    forward_active.insert(node.clone());
                }
            }
            GradTarget::GraphParam(gp) => {
                for node in &graph.nodes {
                    if ancestors.contains(&node.id)
                        && node
                            .params
                            .values()
                            .any(|pv| matches!(pv, ParamValue::Graph(name) if name == gp))
                    {
                        forward_active.insert(node.id.clone());
                    }
                }
            }
        }
    }

    // Propagate forward reachability in topological order.
    for &idx in &order {
        let node = &graph.nodes[idx];
        if !ancestors.contains(&node.id) {
            continue;
        }
        let reads_active = node.inputs.values().any(|binding| match binding {
            Binding::Now(Source::Node { node: up, port }) => {
                forward_active.contains(up) || forward_sources.contains(&(up.clone(), port.clone()))
            }
            Binding::Now(Source::External(name)) => forward_exts.contains(name),
            Binding::Previous { .. } => false,
        });
        if reads_active {
            forward_active.insert(node.id.clone());
        }
    }

    // 3. Ensure unfused primal outputs & resolved Invocations exist for every
    //    ancestor node (reusing cached handles whenever available).
    let mut temp_handles: BTreeSet<Handle> = BTreeSet::new();
    let mut primals: BTreeMap<(NodeId, String), Handle> = BTreeMap::new();
    let mut invocations: BTreeMap<NodeId, (Arc<KernelVersion>, Invocation)> = BTreeMap::new();

    let result = (|| -> Result<GraphGradients, GraphAdjointError> {
        for &idx in &order {
            let node = &graph.nodes[idx];
            if !ancestors.contains(&node.id) {
                continue;
            }
            let version = runtime.kernel(&node.kernel).ok_or_else(|| {
                GraphAdjointError::Invalid(format!(
                    "node `{}` references missing kernel `{}`",
                    node.id, node.kernel
                ))
            })?;

            // Resolve forward inputs from `primals` -> `evaluator.cached` -> `externals`.
            let inv = resolve_node_invocation(
                graph, node, &version, evaluator, &primals, externals, context, params, runtime,
            )?;

            // Reuse cached outputs only when the node is unfused AND its exact
            // CacheKey (generation, domain, params, clock/input, upstream handles)
            // matches this invocation. Otherwise execute fresh into `temp_handles`.
            let mut all_cached =
                evaluator.cache_matches_unfused(node, &version, &inv, &temp_handles);
            if all_cached {
                for out_port in &version.manifest().outputs {
                    if let Some(h) = evaluator.cached(&node.id, &out_port.name) {
                        primals.insert((node.id.clone(), out_port.name.clone()), h);
                    } else {
                        all_cached = false;
                        break;
                    }
                }
            }
            if !all_cached {
                let outs = runtime.execute(&version, &inv).map_err(|error| {
                    GraphAdjointError::Execution {
                        node: node.id.clone(),
                        error,
                    }
                })?;
                for (out_port, h) in version.manifest().outputs.iter().zip(outs) {
                    temp_handles.insert(h);
                    primals.insert((node.id.clone(), out_port.name.clone()), h);
                }
            }

            if forward_active.contains(&node.id) {
                invocations.insert(node.id.clone(), (version, inv));
            }
        }

        // 3b. Resolve (or construct) the seed cotangent Handle against the
        //     seed primal's `(Schema, Domain)` and compute exact objective value.
        let primal_seed_h = *primals
            .get(&(seed.node.clone(), seed.port.clone()))
            .ok_or_else(|| {
                GraphAdjointError::Invalid(format!(
                    "node `{}` has no output port `{}`",
                    seed.node, seed.port
                ))
            })?;
        let (seed_cotangent, caller_seed_handle, seed_value) = match &seed.spec {
            SeedSpec::Handle(h) => {
                let expected_dom = runtime.host().domain(primal_seed_h)?;
                let expected_sch = runtime.host().schema(primal_seed_h)?.clone();
                let got_dom = runtime.host().domain(*h)?;
                let got_sch = runtime.host().schema(*h)?.clone();
                if got_dom != expected_dom || got_sch != expected_sch {
                    return Err(GraphAdjointError::Invalid(format!(
                        "seed cotangent layout ({:?}, {}) does not match `{}.{}` ({:?}, {})",
                        got_dom, got_sch, seed.node, seed.port, expected_dom, expected_sch
                    )));
                }
                (*h, Some(*h), None)
            }
            SeedSpec::Construct {
                at,
                scalar_index,
                scale,
            } => {
                let (cot_h, value) = construct_seed_and_value(
                    &seed.node,
                    &seed.port,
                    primal_seed_h,
                    *at,
                    *scalar_index,
                    *scale,
                    runtime,
                )?;
                temp_handles.insert(cot_h);
                (cot_h, None, Some(value))
            }
        };

        // 4. Reverse topological sweep accumulating cotangents.
        let mut node_cots: BTreeMap<(NodeId, String), Handle> = BTreeMap::new();
        let mut ext_cots: BTreeMap<String, Handle> = BTreeMap::new();
        let mut param_grads: BTreeMap<GradTarget, Value> = BTreeMap::new();
        let mut nodes_differentiated: Vec<NodeId> = Vec::new();

        node_cots.insert((seed.node.clone(), seed.port.clone()), seed_cotangent);

        for &idx in order.iter().rev() {
            let node = &graph.nodes[idx];
            if !forward_active.contains(&node.id) {
                continue;
            }
            let Some((version, inv)) = invocations.get(&node.id) else {
                continue;
            };
            let has_cotangent = version
                .manifest()
                .outputs
                .iter()
                .any(|p| node_cots.contains_key(&(node.id.clone(), p.name.clone())));
            if !has_cotangent {
                continue;
            }

            // Build dense cotangent list matching `version.manifest().outputs`.
            let mut cot_handles = Vec::with_capacity(version.manifest().outputs.len());
            for out_port in &version.manifest().outputs {
                if let Some(&h) = node_cots.get(&(node.id.clone(), out_port.name.clone())) {
                    cot_handles.push(h);
                } else {
                    let primal_h = primals[&(node.id.clone(), out_port.name.clone())];
                    let dom = runtime.host().domain(primal_h)?;
                    let sch = runtime.host().schema(primal_h)?.clone();
                    let zero_h = runtime.host_mut().create(sch, dom)?;
                    temp_handles.insert(zero_h);
                    cot_handles.push(zero_h);
                }
            }

            nodes_differentiated.push(node.id.clone());

            // 4a. Propagate gradients to each active input binding.
            for (in_idx, in_port) in version.manifest().inputs.iter().enumerate() {
                let Some(binding) = node.inputs.get(&in_port.name) else {
                    continue;
                };
                match binding {
                    Binding::Now(Source::Node { node: up, port }) => {
                        let wants_up = forward_active.contains(up)
                            || forward_sources.contains(&(up.clone(), port.clone()));
                        if !wants_up {
                            continue;
                        }
                        let grad_h = execute_adjoint_kernel(
                            &node.id,
                            version,
                            AdjointTarget::Input(in_idx as u32),
                            inv,
                            &cot_handles,
                            cache,
                            runtime,
                        )?;
                        temp_handles.insert(grad_h);
                        accumulate_field_cotangent(
                            &mut node_cots,
                            (up.clone(), port.clone()),
                            grad_h,
                            &mut temp_handles,
                            seed_cotangent,
                            cache,
                            runtime,
                        )?;
                    }
                    Binding::Now(Source::External(ext_name)) => {
                        if !forward_exts.contains(ext_name) {
                            continue;
                        }
                        let grad_h = execute_adjoint_kernel(
                            &node.id,
                            version,
                            AdjointTarget::Input(in_idx as u32),
                            inv,
                            &cot_handles,
                            cache,
                            runtime,
                        )?;
                        temp_handles.insert(grad_h);
                        accumulate_field_cotangent(
                            &mut ext_cots,
                            ext_name.clone(),
                            grad_h,
                            &mut temp_handles,
                            seed_cotangent,
                            cache,
                            runtime,
                        )?;
                    }
                    Binding::Previous { .. } => {
                        // Single-frame boundary; `<~` previous-frame state is not
                        // unwound across frames in Phase 1.
                    }
                }
            }

            // 4b. Differentiate requested node & graph parameters.
            for (p_idx, p_decl) in version.manifest().params.iter().enumerate() {
                let node_target = GradTarget::NodeParam {
                    node: node.id.clone(),
                    param: p_decl.name.clone(),
                };
                let graph_target = node.params.get(&p_decl.name).and_then(|pv| match pv {
                    ParamValue::Graph(name) => Some(GradTarget::GraphParam(name.clone())),
                    ParamValue::Literal(_) => None,
                });
                let wants_node = target_set.contains(&node_target);
                let wants_graph = graph_target
                    .as_ref()
                    .is_some_and(|gt| target_set.contains(gt));
                if !wants_node && !wants_graph {
                    continue;
                }
                let grad_h = execute_adjoint_kernel(
                    &node.id,
                    version,
                    AdjointTarget::Param(p_idx as u32),
                    inv,
                    &cot_handles,
                    cache,
                    runtime,
                )?;
                temp_handles.insert(grad_h);
                runtime
                    .materialize(grad_h)
                    .map_err(|error| GraphAdjointError::Execution {
                        node: node.id.clone(),
                        error,
                    })?;
                let structs = version
                    .module()
                    .map(|m| m.structs.as_slice())
                    .unwrap_or(&[]);
                let val = {
                    let data = runtime.host().data(grad_h)?;
                    decode_value(p_decl.ty, structs, data.storage())
                };
                if wants_node {
                    accum_param_value(&mut param_grads, node_target, val.clone());
                }
                if wants_graph && let Some(gt) = graph_target {
                    accum_param_value(&mut param_grads, gt, val);
                }
            }
        }

        // 5. Collect requested target results (retaining ownership of returned
        //    Field handles and filling zero defaults for disconnected targets).
        let mut fields = BTreeMap::new();
        let mut final_params = BTreeMap::new();

        for t in targets {
            match t {
                GradTarget::NodeOutput { node, port } => {
                    if let Some(&h) = node_cots.get(&(node.clone(), port.clone())) {
                        // Never transfer a caller-owned `SeedSpec::Handle`; clone if identical.
                        let out_h = if caller_seed_handle == Some(h) {
                            clone_field_handle(runtime, h)?
                        } else {
                            temp_handles.remove(&h);
                            h
                        };
                        fields.insert(t.clone(), out_h);
                    } else if let Some(&p_h) = primals.get(&(node.clone(), port.clone())) {
                        let dom = runtime.host().domain(p_h)?;
                        let sch = runtime.host().schema(p_h)?.clone();
                        let z = runtime.host_mut().create(sch, dom)?;
                        fields.insert(t.clone(), z);
                    } else if let Some(cached_h) = evaluator.cached(node, port) {
                        let dom = runtime.host().domain(cached_h)?;
                        let sch = runtime.host().schema(cached_h)?.clone();
                        let z = runtime.host_mut().create(sch, dom)?;
                        fields.insert(t.clone(), z);
                    } else {
                        return Err(GraphAdjointError::Invalid(format!(
                            "cannot determine domain/schema for target `{node}.{port}`"
                        )));
                    }
                }
                GradTarget::External(name) => {
                    if let Some(&h) = ext_cots.get(name) {
                        temp_handles.remove(&h);
                        fields.insert(t.clone(), h);
                    } else if let Some(&eh) = externals.get(name) {
                        let dom = runtime.host().domain(eh)?;
                        let sch = runtime.host().schema(eh)?.clone();
                        let z = runtime.host_mut().create(sch, dom)?;
                        fields.insert(t.clone(), z);
                    } else {
                        return Err(GraphAdjointError::Invalid(format!(
                            "external `{name}` is not supplied"
                        )));
                    }
                }
                GradTarget::GraphParam(name) => {
                    if let Some(v) = param_grads.get(t) {
                        final_params.insert(t.clone(), v.clone());
                    } else if let Some(gp) = graph.params.iter().find(|p| p.name == *name) {
                        final_params.insert(t.clone(), zero_like(&gp.default));
                    } else {
                        return Err(GraphAdjointError::Invalid(format!(
                            "unknown graph parameter `{name}`"
                        )));
                    }
                }
                GradTarget::NodeParam { node, param } => {
                    if let Some(v) = param_grads.get(t) {
                        final_params.insert(t.clone(), v.clone());
                    } else {
                        let n = graph.node(node).ok_or_else(|| {
                            GraphAdjointError::Invalid(format!("unknown node `{node}`"))
                        })?;
                        let ver = runtime.kernel(&n.kernel).ok_or_else(|| {
                            GraphAdjointError::Invalid(format!("missing kernel `{}`", n.kernel))
                        })?;
                        let p = ver
                            .manifest()
                            .params
                            .iter()
                            .find(|p| p.name == *param)
                            .ok_or_else(|| {
                                GraphAdjointError::Invalid(format!(
                                    "node `{node}` has no parameter `{param}`"
                                ))
                            })?;
                        final_params.insert(t.clone(), zero_like(&p.default));
                    }
                }
            }
        }

        Ok(GraphGradients {
            value: seed_value,
            fields,
            params: final_params,
            nodes_differentiated,
            steps: 1,
            checkpoints: 0,
            recomputations: 0,
        })
    })();

    for h in temp_handles {
        let _ = runtime.release(h);
    }
    result
}

/// Builds a cotangent Field handle for [`SeedSpec::Construct`] matching
/// `primal_h`'s `(Schema, Domain)` and evaluates the exact scalar objective
/// `L = ⟨cotangent, Y⟩` over the seeded elements and scalar lanes.
pub(crate) fn construct_seed_and_value(
    node: &NodeId,
    port: &str,
    primal_h: Handle,
    at: Option<[u32; 3]>,
    scalar_index: Option<usize>,
    scale: f64,
    runtime: &mut Runtime,
) -> Result<(Handle, f64), GraphAdjointError> {
    if !scale.is_finite() {
        return Err(GraphAdjointError::Invalid(format!(
            "`scale` must be finite, got {scale}"
        )));
    }
    runtime
        .materialize(primal_h)
        .map_err(|error| GraphAdjointError::Execution {
            node: node.clone(),
            error,
        })?;
    let (domain, schema, primal_words) = {
        let data = runtime.host().data(primal_h)?;
        (
            data.domain(),
            data.schema().clone(),
            data.values().into_owned(),
        )
    };
    let count = domain.count();
    if count == 0 {
        return Err(GraphAdjointError::Invalid(format!(
            "`{node}.{port}` has zero elements"
        )));
    }

    // Collect logical scalar slots `(word_offset, Scalar)` matching
    // `entelechy_ir::number_names` ordering (`Double`/`Long` take 2 words).
    let mut logical_slots: Vec<(usize, Scalar)> = Vec::new();
    let mut w = 0usize;
    let scalars = schema.scalars();
    while w < scalars.len() {
        let s = scalars[w];
        logical_slots.push((w, s));
        w += s.words();
    }

    let seeded_slots: Vec<(usize, Scalar)> = match scalar_index {
        Some(idx) => {
            let &(word_off, scalar) = logical_slots.get(idx).ok_or_else(|| {
                GraphAdjointError::Invalid(format!(
                    "scalar index {idx} is out of range for `{node}.{port}` ({} fields)",
                    logical_slots.len()
                ))
            })?;
            if !matches!(scalar, Scalar::Float | Scalar::Double) {
                return Err(GraphAdjointError::Invalid(format!(
                    "field {idx} of `{node}.{port}` is `{scalar:?}`, which is discrete and not differentiable"
                )));
            }
            vec![(word_off, scalar)]
        }
        None => {
            let floats: Vec<_> = logical_slots
                .into_iter()
                .filter(|(_, s)| matches!(s, Scalar::Float | Scalar::Double))
                .collect();
            if floats.is_empty() {
                return Err(GraphAdjointError::Invalid(format!(
                    "`{node}.{port}` has no floating-point fields to differentiate (schema: {schema})"
                )));
            }
            floats
        }
    };

    let elem_range: std::ops::Range<usize> = match at {
        Some([x, y, z]) => {
            let flat = match domain {
                Domain::Rows(n) if x < n && y == 0 && z == 0 => x as usize,
                Domain::Grid(gw, gh) if x < gw && y < gh && z == 0 => {
                    (y as usize) * (gw as usize) + (x as usize)
                }
                Domain::Volume(vw, vh, vd) if x < vw && y < vh && z < vd => {
                    ((z as usize) * (vh as usize) + (y as usize)) * (vw as usize) + (x as usize)
                }
                _ => {
                    return Err(GraphAdjointError::Invalid(format!(
                        "coordinate [{x}, {y}, {z}] is outside `{node}.{port}` ({:?})",
                        domain
                    )));
                }
            };
            flat..(flat + 1)
        }
        None => 0..count,
    };

    let per = schema.value_words().max(1);
    let mut words = vec![0u32; count * per];
    let mut objective = 0.0f64;
    let scale_f32 = scale as f32;
    let scale_f32_bits = scale_f32.to_bits();
    let scale_f64_bits = scale.to_bits();

    for elem in elem_range {
        let base = elem * per;
        for &(word_off, scalar) in &seeded_slots {
            let idx = base + word_off;
            match scalar {
                Scalar::Float => {
                    words[idx] = scale_f32_bits;
                    let primal_v = f64::from(f32::from_bits(primal_words[idx]));
                    objective += f64::from(scale_f32) * primal_v;
                }
                Scalar::Double => {
                    words[idx] = scale_f64_bits as u32;
                    words[idx + 1] = (scale_f64_bits >> 32) as u32;
                    let lo = u64::from(primal_words[idx]);
                    let hi = u64::from(primal_words[idx + 1]);
                    let primal_v = f64::from_bits(lo | (hi << 32));
                    objective += scale * primal_v;
                }
                _ => {}
            }
        }
    }

    let data = FieldData::from_values(schema, domain, &words)?;
    let handle = runtime.host_mut().adopt(data)?;
    Ok((handle, objective))
}

/// Resolves a node's unfused forward [`Invocation`] using `primals` (for
/// `Binding::Now`), `committed` / `primals` (for `Binding::Previous`), and
/// `externals`.
#[allow(clippy::too_many_arguments)]
fn resolve_node_invocation(
    graph: &Graph,
    node: &Node,
    version: &Arc<KernelVersion>,
    evaluator: &Evaluator,
    primals: &BTreeMap<(NodeId, String), Handle>,
    externals: &BTreeMap<String, Handle>,
    context: &Context,
    params: &BTreeMap<String, Value>,
    runtime: &mut Runtime,
) -> Result<Invocation, GraphAdjointError> {
    let resolve_source = |src: &Source| -> Result<Handle, GraphAdjointError> {
        match src {
            Source::External(name) => externals.get(name).copied().ok_or_else(|| {
                GraphAdjointError::Invalid(format!(
                    "node `{}` reads missing external `{name}`",
                    node.id
                ))
            }),
            Source::Node {
                node: src_node,
                port,
            } => primals
                .get(&(src_node.clone(), port.clone()))
                .copied()
                .or_else(|| evaluator.cached(src_node, port))
                .ok_or_else(|| {
                    GraphAdjointError::Invalid(format!(
                        "node `{}` reads uncached upstream `{src_node}.{port}`",
                        node.id
                    ))
                }),
        }
    };

    let mut inputs = Vec::with_capacity(version.manifest().inputs.len());
    let mut input_domains = BTreeMap::new();
    for port in &version.manifest().inputs {
        let binding = node.inputs.get(&port.name).ok_or_else(|| {
            GraphAdjointError::Invalid(format!(
                "node `{}` missing input binding `{}`",
                node.id, port.name
            ))
        })?;
        let handle = match binding {
            Binding::Now(src) => resolve_source(src)?,
            Binding::Previous {
                source, initial, ..
            } => {
                let from_state = match source {
                    Source::Node { node: sn, port: sp } => evaluator.committed_state(sn, sp),
                    Source::External(name) => externals.get(name).copied(),
                };
                match from_state {
                    Some(h) => h,
                    None => resolve_source(initial)?,
                }
            }
        };
        let dom = runtime.host().domain(handle)?;
        input_domains.insert(port.name.clone(), dom);
        inputs.push(handle);
    }

    // Resolve parameters (node override -> graph param -> manifest default).
    let mut resolved_params = Vec::with_capacity(version.manifest().params.len());
    let mut param_map: BTreeMap<String, Value> = BTreeMap::new();
    for gp in &graph.params {
        let val = params
            .get(&gp.name)
            .cloned()
            .unwrap_or_else(|| gp.default.clone());
        param_map.insert(gp.name.clone(), val);
    }
    for p in &version.manifest().params {
        let val = match node.params.get(&p.name) {
            Some(ParamValue::Literal(v)) => v.shaped_like(&p.default).unwrap_or_else(|| v.clone()),
            Some(ParamValue::Graph(gp_name)) => param_map
                .get(gp_name)
                .map(|v| v.shaped_like(&p.default).unwrap_or_else(|| v.clone()))
                .unwrap_or_else(|| p.default.clone()),
            None => p.default.clone(),
        };
        resolved_params.push(val);
    }

    // Resolve domain.
    let domain = match &node.domain {
        Some(DomainSpec::Literal(d)) => *d,
        Some(DomainSpec::Expr(expr)) => expr
            .resolve(
                &|port| input_domains.get(port).copied(),
                &|name| param_map.get(name).cloned(),
                &|name| match name {
                    "window" if context.has_window() => Some(Value::Vec2(context.window)),
                    "scale" => Some(Value::Float(context.scale)),
                    _ => None,
                },
                &|_, _| None,
            )
            .map_err(|e| {
                GraphAdjointError::Invalid(format!(
                    "node `{}` domain resolution failed: {e}",
                    node.id
                ))
            })?,
        None => match version.manifest().mode {
            Mode::Reduce => Domain::Rows(1),
            _ => inputs
                .first()
                .map(|&h| runtime.host().domain(h))
                .transpose()?
                .unwrap_or(Domain::Rows(1)),
        },
    };

    Ok(Invocation {
        inputs,
        params: resolved_params,
        domain,
        context: *context,
    })
}

fn pack_handles(
    cotangents_first: bool,
    fwd_inputs: &[Handle],
    cotangents: &[Handle],
    grad_acc: Option<Handle>,
) -> Vec<Handle> {
    let mut out =
        Vec::with_capacity(fwd_inputs.len() + cotangents.len() + usize::from(grad_acc.is_some()));
    if cotangents_first {
        out.extend_from_slice(cotangents);
        out.extend_from_slice(fwd_inputs);
    } else {
        out.extend_from_slice(fwd_inputs);
        out.extend_from_slice(cotangents);
    }
    if let Some(acc) = grad_acc {
        out.push(acc);
    }
    out
}

/// Accumulates `delta` into `map[key]`; when a previous cotangent exists
/// (fan-out), adds both Fields on-device using a cached `Mode::Map` add Kernel.
pub(crate) fn accumulate_field_cotangent<K: Ord>(
    map: &mut BTreeMap<K, Handle>,
    key: K,
    delta: Handle,
    temp_handles: &mut BTreeSet<Handle>,
    seed_handle: Handle,
    cache: &mut AdjointCache,
    runtime: &mut Runtime,
) -> Result<(), GraphAdjointError> {
    let Some(&prev) = map.get(&key) else {
        map.insert(key, delta);
        return Ok(());
    };
    let domain = runtime.host().domain(delta)?;
    let schema = runtime.host().schema(delta)?.clone();
    let adder = cache.get_or_prepare_adder(domain.shape(), &schema, runtime)?;
    let inv = Invocation {
        inputs: vec![prev, delta],
        params: Vec::new(),
        domain,
        context: Context::default(),
    };
    let outs = runtime
        .execute(&adder, &inv)
        .map_err(|error| GraphAdjointError::Execution {
            node: NodeId::from("__grad_add"),
            error,
        })?;
    let sum = outs[0];
    temp_handles.insert(sum);
    map.insert(key, sum);
    // Release superseded intermediate handles (never releasing the caller's seed).
    if prev != seed_handle && temp_handles.remove(&prev) {
        let _ = runtime.release(prev);
    }
    if delta != seed_handle && temp_handles.remove(&delta) {
        let _ = runtime.release(delta);
    }
    Ok(())
}

/// Builds a tiny `Mode::Map` Kernel adding two Fields of arbitrary flat
/// `(Shape, Schema)` directly on the device (`Float`/`Double` lanes summed,
/// non-float lanes zeroed).
fn build_field_add_module(
    shape: Shape,
    schema: &Schema,
) -> Result<entelechy_ir::Validated, GraphAdjointError> {
    let raw_scalars = schema.scalars();
    let logical = logical_scalars(raw_scalars);
    let (elem_ty, structs) = flat_type_for_logical(&logical);

    let mut body = Vec::new();
    let mut next = 0u32;
    let mut push = |ty: Type, op: Op| -> ValueId {
        let id = ValueId(next);
        next += 1;
        body.push(Instruction { id, ty, op });
        id
    };

    let a = push(elem_ty, Op::Sample(0));
    let b = push(elem_ty, Op::Sample(1));
    let res = match elem_ty {
        Type::Struct(_) => {
            let mut parts = Vec::with_capacity(logical.len());
            for (k, &s) in logical.iter().enumerate() {
                let st = Type::Scalar(s);
                if matches!(s, Scalar::Float | Scalar::Double) {
                    let fa = push(st, Op::Extract(a, k as u32));
                    let fb = push(st, Op::Extract(b, k as u32));
                    parts.push(push(st, Op::Binary(BinaryOp::Add, fa, fb)));
                } else {
                    parts.push(push(st, Op::Const(template(st, &structs))));
                }
            }
            push(elem_ty, Op::Construct(parts))
        }
        _ => push(elem_ty, Op::Binary(BinaryOp::Add, a, b)),
    };

    let port = |name: &str| Port {
        name: name.to_owned(),
        ty: PortType {
            element: elem_ty,
            shape,
            schema: Schema::new(raw_scalars.to_vec()),
        },
    };
    let mut requires = Capabilities::none();
    requires.insert(Capability::FieldRead);
    requires.insert(Capability::FieldWrite);

    let hash = crate::adjoint_expand::hash_layout(b"add", shape, raw_scalars, &[]);
    let id = KernelId::new(&format!("ad_syn.add_{hash:016x}"), 1)
        .map_err(|e| GraphAdjointError::Invalid(e.to_string()))?;

    let module = Module {
        manifest: Manifest {
            id,
            mode: Mode::Map,
            requires,
            inputs: vec![port("a"), port("b")],
            params: Vec::new(),
            outputs: vec![port("out")],
            memories: Vec::new(),
            budget: entelechy_ir::DEFAULT_BUDGET,
        },
        structs,
        functions: Vec::new(),
        entry: Function {
            name: "entry".to_owned(),
            args: Vec::new(),
            body,
            results: vec![res],
            bindings: Vec::new(),
        },
        merge: None,
        init: None,
    };

    let validated = validate(module)
        .map_err(|e| GraphAdjointError::Invalid(format!("invalid fan-out add IR: {e}")))?;
    validate(optimize((*validated).clone()))
        .map_err(|e| GraphAdjointError::Invalid(format!("invalid optimized add IR: {e}")))
}

pub(crate) fn clone_field_handle(
    runtime: &mut Runtime,
    handle: Handle,
) -> Result<Handle, GraphAdjointError> {
    runtime
        .materialize(handle)
        .map_err(|error| GraphAdjointError::Execution {
            node: NodeId::from("__grad_seed_clone"),
            error,
        })?;
    let copied = runtime.host().data(handle)?.clone();
    Ok(runtime.host_mut().adopt(copied)?)
}

pub(crate) fn decode_value(ty: Type, structs: &[StructDef], words: &[u32]) -> Value {
    let mut off = 0usize;
    decode_value_at(ty, structs, words, &mut off)
}

fn decode_value_at(ty: Type, structs: &[StructDef], words: &[u32], off: &mut usize) -> Value {
    let next_f32 = |off: &mut usize| -> f32 {
        let v = f32::from_bits(words[*off]);
        *off += 1;
        v
    };
    let next_i32 = |off: &mut usize| -> i32 {
        let v = words[*off] as i32;
        *off += 1;
        v
    };
    let next_f64 = |off: &mut usize| -> f64 {
        let lo = u64::from(words[*off]);
        let hi = u64::from(words[*off + 1]);
        *off += 2;
        f64::from_bits(lo | (hi << 32))
    };
    let next_i64 = |off: &mut usize| -> i64 {
        let lo = u64::from(words[*off]);
        let hi = u64::from(words[*off + 1]);
        *off += 2;
        (lo | (hi << 32)) as i64
    };
    match ty {
        Type::Float => Value::Float(next_f32(off)),
        Type::Int => Value::Int(next_i32(off)),
        Type::Bool => Value::Bool(next_i32(off) != 0),
        Type::Vec2 => Value::Vec2([next_f32(off), next_f32(off)]),
        Type::Vec3 => Value::Vec3([next_f32(off), next_f32(off), next_f32(off)]),
        Type::Vec4 => Value::Vec4([next_f32(off), next_f32(off), next_f32(off), next_f32(off)]),
        Type::IVec2 => Value::IVec2([next_i32(off), next_i32(off)]),
        Type::IVec3 => Value::IVec3([next_i32(off), next_i32(off), next_i32(off)]),
        Type::IVec4 => Value::IVec4([next_i32(off), next_i32(off), next_i32(off), next_i32(off)]),
        Type::Mat2 => Value::Mat2([next_f32(off), next_f32(off), next_f32(off), next_f32(off)]),
        Type::Mat3 => Value::Mat3(Box::new(std::array::from_fn(|_| next_f32(off)))),
        Type::Mat4 => Value::Mat4(Box::new(std::array::from_fn(|_| next_f32(off)))),
        Type::Double => Value::Double(next_f64(off)),
        Type::Long => Value::Long(next_i64(off)),
        Type::DVec2 => Value::DVec2([next_f64(off), next_f64(off)]),
        Type::DVec3 => Value::DVec3(Box::new([next_f64(off), next_f64(off), next_f64(off)])),
        Type::DVec4 => Value::DVec4(Box::new(std::array::from_fn(|_| next_f64(off)))),
        Type::LVec2 => Value::LVec2([next_i64(off), next_i64(off)]),
        Type::LVec3 => Value::LVec3(Box::new([next_i64(off), next_i64(off), next_i64(off)])),
        Type::DMat2 => Value::DMat2(Box::new(std::array::from_fn(|_| next_f64(off)))),
        Type::DMat3 => Value::DMat3(Box::new(std::array::from_fn(|_| next_f64(off)))),
        Type::DMat4 => Value::DMat4(Box::new(std::array::from_fn(|_| next_f64(off)))),
        Type::Struct(idx) => {
            let fields = &structs[idx as usize].fields;
            Value::Record(
                fields
                    .iter()
                    .map(|f| decode_value_at(f.ty, structs, words, off))
                    .collect(),
            )
        }
        other => template(other, structs),
    }
}

pub(crate) fn accum_param_value(
    map: &mut BTreeMap<GradTarget, Value>,
    target: GradTarget,
    delta: Value,
) {
    match map.get_mut(&target) {
        None => {
            map.insert(target, delta);
        }
        Some(prev) => {
            *prev = add_values(prev, &delta);
        }
    }
}

fn add_values(a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Float(x), Value::Float(y)) => Value::Float(x + y),
        (Value::Double(x), Value::Double(y)) => Value::Double(x + y),
        (Value::Vec2(x), Value::Vec2(y)) => Value::Vec2([x[0] + y[0], x[1] + y[1]]),
        (Value::Vec3(x), Value::Vec3(y)) => Value::Vec3([x[0] + y[0], x[1] + y[1], x[2] + y[2]]),
        (Value::Vec4(x), Value::Vec4(y)) => {
            Value::Vec4([x[0] + y[0], x[1] + y[1], x[2] + y[2], x[3] + y[3]])
        }
        (Value::Mat2(x), Value::Mat2(y)) => Value::Mat2(std::array::from_fn(|i| x[i] + y[i])),
        (Value::Mat3(x), Value::Mat3(y)) => {
            Value::Mat3(Box::new(std::array::from_fn(|i| x[i] + y[i])))
        }
        (Value::Mat4(x), Value::Mat4(y)) => {
            Value::Mat4(Box::new(std::array::from_fn(|i| x[i] + y[i])))
        }
        (Value::DVec2(x), Value::DVec2(y)) => Value::DVec2([x[0] + y[0], x[1] + y[1]]),
        (Value::DVec3(x), Value::DVec3(y)) => {
            Value::DVec3(Box::new([x[0] + y[0], x[1] + y[1], x[2] + y[2]]))
        }
        (Value::DVec4(x), Value::DVec4(y)) => {
            Value::DVec4(Box::new(std::array::from_fn(|i| x[i] + y[i])))
        }
        (Value::DMat2(x), Value::DMat2(y)) => {
            Value::DMat2(Box::new(std::array::from_fn(|i| x[i] + y[i])))
        }
        (Value::DMat3(x), Value::DMat3(y)) => {
            Value::DMat3(Box::new(std::array::from_fn(|i| x[i] + y[i])))
        }
        (Value::DMat4(x), Value::DMat4(y)) => {
            Value::DMat4(Box::new(std::array::from_fn(|i| x[i] + y[i])))
        }
        (Value::Record(xs), Value::Record(ys)) if xs.len() == ys.len() => {
            Value::Record(xs.iter().zip(ys).map(|(x, y)| add_values(x, y)).collect())
        }
        _ => a.clone(),
    }
}

pub(crate) fn zero_like(v: &Value) -> Value {
    match v {
        Value::Float(_) => Value::Float(0.0),
        Value::Int(_) => Value::Int(0),
        Value::Bool(_) => Value::Bool(false),
        Value::Vec2(_) => Value::Vec2([0.0; 2]),
        Value::Vec3(_) => Value::Vec3([0.0; 3]),
        Value::Vec4(_) => Value::Vec4([0.0; 4]),
        Value::IVec2(_) => Value::IVec2([0; 2]),
        Value::IVec3(_) => Value::IVec3([0; 3]),
        Value::IVec4(_) => Value::IVec4([0; 4]),
        Value::Mat2(_) => Value::Mat2([0.0; 4]),
        Value::Mat3(_) => Value::Mat3(Box::new([0.0; 9])),
        Value::Mat4(_) => Value::Mat4(Box::new([0.0; 16])),
        Value::Double(_) => Value::Double(0.0),
        Value::Long(_) => Value::Long(0),
        Value::DVec2(_) => Value::DVec2([0.0; 2]),
        Value::DVec3(_) => Value::DVec3(Box::new([0.0; 3])),
        Value::DVec4(_) => Value::DVec4(Box::new([0.0; 4])),
        Value::LVec2(_) => Value::LVec2([0; 2]),
        Value::LVec3(_) => Value::LVec3(Box::new([0; 3])),
        Value::DMat2(_) => Value::DMat2(Box::new([0.0; 4])),
        Value::DMat3(_) => Value::DMat3(Box::new([0.0; 9])),
        Value::DMat4(_) => Value::DMat4(Box::new([0.0; 16])),
        Value::Record(items) => Value::Record(items.iter().map(zero_like).collect()),
    }
}
