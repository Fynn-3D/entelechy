//! Multi-frame reverse-mode backpropagation through time (BPTT) with
//! square-root state checkpointing over a [`Graph`].
//!
//! Unrolls `<~` ([`Binding::Previous`]) feedback state across `T` time steps
//! without mutating the live [`Evaluator`]'s committed state:
//! - Forward pass retains only $O(\sqrt{T})$ immutable GPU/Host state
//!   checkpoints (zero copy via [`Runtime::retain`]) and keeps the final
//!   segment's tape directly.
//! - Backward pass walks segments in reverse, recomputing each earlier segment
//!   from its checkpoint and sweeping reverse-mode VJPs across both same-frame
//!   `<-` ([`Binding::Now`]) and cross-frame `<~` ([`Binding::Previous`])
//!   edges, summing `GraphParam`/`NodeParam` and `External` gradients across
//!   all `T` steps and propagating `step == 0` cotangents through `from`
//!   initial sources (or back to committed starting state $S_0$).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use entelechy_abi::{Context, Domain, Handle, Invocation, Schema, Value};
use entelechy_ir::Mode;
use entelechy_ir::adjoint::AdjointTarget;
use entelechy_kernel::{KernelVersion, Runtime};

use crate::adjoint::{
    AdjointCache, GradSeed, GradTarget, GraphAdjointError, GraphGradients, SeedSpec,
    accum_param_value, accumulate_field_cotangent, clone_field_handle, construct_seed_and_value,
    decode_value, differentiate_graph, execute_adjoint_kernel, expand_adjoints, zero_like,
};
use crate::{Binding, DomainSpec, Evaluator, Graph, Node, NodeId, ParamValue, Source};

/// Upper safety bound on the number of BPTT rollout steps in a single request.
pub const MAX_BPTT_STEPS: usize = 4_096;

/// Default time step (`1 / 60` s) between consecutive BPTT frames when none is
/// specified by the caller.
pub const DEFAULT_BPTT_DT: f64 = 1.0 / 60.0;

/// Configuration for multi-frame checkpointed BPTT via
/// [`differentiate_trajectory`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BpttConfig {
    /// Number of forward/reverse time steps (`1..=MAX_BPTT_STEPS`).
    pub steps: usize,
    /// Time delta in seconds added to `context.time` between consecutive steps
    /// (finite, `>= 0.0`).
    pub dt: f64,
    /// Optional checkpoint interval in steps (`>= 1`). When `None`, defaults
    /// to `isqrt(steps).max(1)` for $O(\sqrt{T})$ memory.
    pub checkpoint_every: Option<usize>,
    /// When `true`, starts step `0` from every `<~` binding's `from initial`
    /// source rather than the [`Evaluator`]'s committed state, without
    /// modifying the live evaluator.
    pub from_initial: bool,
}

impl Default for BpttConfig {
    fn default() -> Self {
        Self {
            steps: 1,
            dt: DEFAULT_BPTT_DT,
            checkpoint_every: None,
            from_initial: false,
        }
    }
}

/// Owned state map for one BPTT boundary: every handle holds one explicit
/// retain count owned by this map.
type StateMap = BTreeMap<(NodeId, String), Handle>;

/// Forward execution record for one step inside the active backward segment.
struct StepTape {
    /// Primal handles produced in this step (one owned reference each).
    primals: BTreeMap<(NodeId, String), Handle>,
    /// Unfused `(version, invocation)` for each forward-active node in this step.
    invocations: BTreeMap<NodeId, (Arc<KernelVersion>, Invocation)>,
    /// `(node_id, input_port_name)` pairs whose `Binding::Previous` read from
    /// previous state $S_t$ (as opposed to falling back to `from initial`).
    used_state: BTreeSet<(NodeId, String)>,
}

/// Computes multi-frame reverse-mode gradients across `config.steps` time steps
/// with $O(\sqrt{T})$ state checkpointing, leaving `evaluator`'s committed
/// `<~` state untouched.
///
/// When `config.steps == 1 && !config.from_initial`, delegates directly to
/// single-frame [`differentiate_graph`].
#[allow(clippy::too_many_arguments)]
pub fn differentiate_trajectory(
    evaluator: &mut Evaluator,
    graph: &Graph,
    runtime: &mut Runtime,
    cache: &mut AdjointCache,
    externals: &BTreeMap<String, Handle>,
    context: &Context,
    params: &BTreeMap<String, Value>,
    seed: GradSeed,
    targets: &[GradTarget],
    config: BpttConfig,
) -> Result<GraphGradients, GraphAdjointError> {
    if config.steps == 0 || config.steps > MAX_BPTT_STEPS {
        return Err(GraphAdjointError::Invalid(format!(
            "`steps` must be between 1 and {MAX_BPTT_STEPS}, got {}",
            config.steps
        )));
    }
    if !config.dt.is_finite() || config.dt < 0.0 {
        return Err(GraphAdjointError::Invalid(format!(
            "`dt` must be a finite non-negative number, got {}",
            config.dt
        )));
    }
    if let Some(k) = config.checkpoint_every
        && k == 0
    {
        return Err(GraphAdjointError::Invalid(
            "`checkpoint_every` must be at least 1".to_owned(),
        ));
    }

    if config.steps == 1 && !config.from_initial {
        return differentiate_graph(
            evaluator, graph, runtime, cache, externals, context, params, seed, targets,
        );
    }

    // Expand `.esn` `grad` nodes first so BPTT seamlessly differentiates
    // through in-graph reverse-mode training loops as well (meta-gradients!).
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
        let mut grads = differentiate_trajectory(
            evaluator,
            &exp.graph,
            runtime,
            cache,
            externals,
            context,
            params,
            mapped_seed,
            &mapped_targets,
            config,
        )?;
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

    // 1. Multi-frame backward reachability from `seed.node` across both
    //    `Binding::Now` and `Binding::Previous` (both `source` and `initial`).
    let mut closure_nodes: BTreeSet<NodeId> = BTreeSet::new();
    let mut state_ports: BTreeSet<(NodeId, String)> = BTreeSet::new();
    {
        let mut stack = vec![seed_idx];
        while let Some(idx) = stack.pop() {
            let node = &graph.nodes[idx];
            if !closure_nodes.insert(node.id.clone()) {
                continue;
            }
            for binding in node.inputs.values() {
                match binding {
                    Binding::Now(Source::Node { node: up, .. }) => {
                        if let Some(&up_idx) = by_id.get(up) {
                            stack.push(up_idx);
                        }
                    }
                    Binding::Now(Source::External(_)) => {}
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        if let Source::Node { node: sn, port: sp } = source {
                            state_ports.insert((sn.clone(), sp.clone()));
                            if let Some(&sn_idx) = by_id.get(sn) {
                                stack.push(sn_idx);
                            }
                        }
                        if let Source::Node { node: init_up, .. } = initial
                            && let Some(&up_idx) = by_id.get(init_up)
                        {
                            stack.push(up_idx);
                        }
                    }
                }
            }
        }
    }

    // Same-frame `Now` ancestors needed for intermediate steps (feeding `<~`
    // state ports) vs the final step (feeding `seed.node`). Heavy render-only
    // nodes outside `step_needed` skip steps `0 .. T-1` automatically!
    let step_needed = now_ancestors(graph, &by_id, state_ports.iter().map(|(n, _)| n.clone()));
    let final_needed = now_ancestors(graph, &by_id, std::iter::once(seed.node.clone()));

    // 2. Multi-frame forward-active fixed point from `targets` across both
    //    `Binding::Now` and `Binding::Previous` (`source` and `initial`).
    let target_set: BTreeSet<GradTarget> = targets.iter().cloned().collect();
    let mut target_node_outputs: BTreeSet<(NodeId, String)> = BTreeSet::new();
    let mut forward_active: BTreeSet<NodeId> = BTreeSet::new();
    let mut forward_sources: BTreeSet<(NodeId, String)> = BTreeSet::new();
    let mut forward_exts: BTreeSet<String> = BTreeSet::new();

    for t in targets {
        match t {
            GradTarget::NodeOutput { node, port } => {
                target_node_outputs.insert((node.clone(), port.clone()));
                forward_sources.insert((node.clone(), port.clone()));
            }
            GradTarget::External(name) => {
                forward_exts.insert(name.clone());
            }
            GradTarget::NodeParam { node, .. } => {
                if closure_nodes.contains(node) {
                    forward_active.insert(node.clone());
                }
            }
            GradTarget::GraphParam(gp) => {
                for node in &graph.nodes {
                    if closure_nodes.contains(&node.id)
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

    loop {
        let mut grew = false;
        for &idx in &order {
            let node = &graph.nodes[idx];
            if !closure_nodes.contains(&node.id) || forward_active.contains(&node.id) {
                continue;
            }
            let reads_active = node.inputs.values().any(|binding| match binding {
                Binding::Now(Source::Node { node: up, port }) => {
                    forward_active.contains(up)
                        || forward_sources.contains(&(up.clone(), port.clone()))
                }
                Binding::Now(Source::External(name)) => forward_exts.contains(name),
                Binding::Previous {
                    source, initial, ..
                } => {
                    let src_active = match source {
                        Source::Node { node: sn, port: sp } => {
                            forward_active.contains(sn)
                                || forward_sources.contains(&(sn.clone(), sp.clone()))
                        }
                        Source::External(name) => forward_exts.contains(name),
                    };
                    let init_active = match initial {
                        Source::Node { node: in_n, port } => {
                            forward_active.contains(in_n)
                                || forward_sources.contains(&(in_n.clone(), port.clone()))
                        }
                        Source::External(name) => forward_exts.contains(name),
                    };
                    src_active || init_active
                }
            });
            if reads_active && forward_active.insert(node.id.clone()) {
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    let steps = config.steps;
    let stride = config
        .checkpoint_every
        .unwrap_or_else(|| integer_sqrt(steps).max(1))
        .clamp(1, steps);
    let num_segments = steps.div_ceil(stride);
    let last_seg_start = (num_segments - 1) * stride;

    // Owned containers cleaned up unconditionally on both Ok and Err.
    let mut checkpoints: Vec<Option<StateMap>> = vec![None; num_segments];
    let mut last_seg_tapes: Vec<StepTape> = Vec::new();
    let mut working_state: StateMap = StateMap::new();
    let mut seg_tapes: Vec<StepTape> = Vec::new();
    let mut cot_temp_handles: BTreeSet<Handle> = BTreeSet::new();
    let mut target_layouts: BTreeMap<(NodeId, String), (Domain, Schema)> = BTreeMap::new();
    let mut carry_state_cots: BTreeMap<(NodeId, String), Handle> = BTreeMap::new();
    let mut initial_state_cots: BTreeMap<(NodeId, String), Handle> = BTreeMap::new();
    let mut final_target_cots: BTreeMap<(NodeId, String), Handle> = BTreeMap::new();
    let mut step0_target_cots: BTreeMap<(NodeId, String), Handle> = BTreeMap::new();
    let mut ext_cots: BTreeMap<String, Handle> = BTreeMap::new();

    let result = (|| -> Result<GraphGradients, GraphAdjointError> {
        // 3. Build initial state S_0 (retained independently from `evaluator`).
        if !config.from_initial {
            for (sn, sp) in &state_ports {
                if let Some(h) = evaluator.committed_state(sn, sp) {
                    runtime.retain(h)?;
                    working_state.insert((sn.clone(), sp.clone()), h);
                    if target_node_outputs.contains(&(sn.clone(), sp.clone())) {
                        let dom = runtime.host().domain(h)?;
                        let sch = runtime.host().schema(h)?.clone();
                        target_layouts.insert((sn.clone(), sp.clone()), (dom, sch));
                    }
                }
            }
        }

        // 4. Forward rollout saving only O(sqrt(T)) state checkpoints + keeping
        //    the final segment's tapes directly to avoid recomputing it.
        let mut checkpoints_stored = 0usize;
        for t in 0..steps {
            if t % stride == 0 {
                let seg_idx = t / stride;
                checkpoints[seg_idx] = Some(retain_state_map(&working_state, runtime)?);
                checkpoints_stored += 1;
            }
            let step_ctx = step_context(context, t, config.dt);
            let is_final = t + 1 == steps;
            let needed = step_node_set(
                graph,
                &by_id,
                if is_final {
                    &final_needed
                } else {
                    &step_needed
                },
                &working_state,
            );
            let tape = execute_forward_step(
                graph,
                &order,
                &needed,
                &forward_active,
                &working_state,
                externals,
                &step_ctx,
                params,
                runtime,
            )?;

            // Record layouts for any requested `NodeOutput` target seen on step 0 or final.
            if t == 0 || is_final {
                for key in &target_node_outputs {
                    if !target_layouts.contains_key(key)
                        && let Some(&h) = tape.primals.get(key)
                    {
                        let dom = runtime.host().domain(h)?;
                        let sch = runtime.host().schema(h)?.clone();
                        target_layouts.insert(key.clone(), (dom, sch));
                    }
                }
            }

            // Advance `working_state` to S_{t+1} using step `t`'s produced state ports.
            if !is_final {
                advance_state_map(&mut working_state, &state_ports, &tape.primals, runtime)?;
            }

            if t >= last_seg_start {
                last_seg_tapes.push(tape);
            } else {
                release_tape(tape, runtime);
            }
        }
        release_state_map(&mut working_state, runtime);

        // 5. Resolve or construct the seed cotangent against step `T - 1`'s primal.
        let final_tape = last_seg_tapes
            .last()
            .expect("steps >= 1 guarantees final segment has at least one tape");
        let primal_seed_h = *final_tape
            .primals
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
                cot_temp_handles.insert(cot_h);
                (cot_h, None, Some(value))
            }
        };

        // 6. Segmented reverse-mode sweep from the last segment down to segment 0.
        let mut param_grads: BTreeMap<GradTarget, Value> = BTreeMap::new();
        let mut nodes_differentiated: Vec<NodeId> = Vec::new();
        let mut nodes_diff_seen: BTreeSet<NodeId> = BTreeSet::new();
        let mut recomputations = 0usize;

        for seg_idx in (0..num_segments).rev() {
            let seg_start = seg_idx * stride;
            let seg_end = ((seg_idx + 1) * stride).min(steps) - 1;

            // Obtain tapes for `[seg_start ..= seg_end]` (reuse final segment;
            // recompute earlier segments cleanly from their stored checkpoint).
            if seg_idx == num_segments - 1 {
                seg_tapes = std::mem::take(&mut last_seg_tapes);
            } else {
                let cp = checkpoints[seg_idx]
                    .as_ref()
                    .expect("every segment stores its starting checkpoint");
                let mut seg_state = retain_state_map(cp, runtime)?;
                let seg_res = (|| -> Result<(), GraphAdjointError> {
                    for t in seg_start..=seg_end {
                        let step_ctx = step_context(context, t, config.dt);
                        let needed = step_node_set(graph, &by_id, &step_needed, &seg_state);
                        let tape = execute_forward_step(
                            graph,
                            &order,
                            &needed,
                            &forward_active,
                            &seg_state,
                            externals,
                            &step_ctx,
                            params,
                            runtime,
                        )?;
                        recomputations += 1;
                        if t < seg_end {
                            advance_state_map(
                                &mut seg_state,
                                &state_ports,
                                &tape.primals,
                                runtime,
                            )?;
                        }
                        seg_tapes.push(tape);
                    }
                    Ok(())
                })();
                release_state_map(&mut seg_state, runtime);
                seg_res?;
            }

            // Sweep steps inside this segment in reverse order (`seg_end ..= seg_start`).
            for d in (0..seg_tapes.len()).rev() {
                let t = seg_start + d;
                let tape = &seg_tapes[d];
                let mut step_node_cots = std::mem::take(&mut carry_state_cots);
                let mut next_carry_state_cots: BTreeMap<(NodeId, String), Handle> = BTreeMap::new();

                if t + 1 == steps {
                    accumulate_field_cotangent(
                        &mut step_node_cots,
                        (seed.node.clone(), seed.port.clone()),
                        seed_cotangent,
                        &mut cot_temp_handles,
                        seed_cotangent,
                        cache,
                        runtime,
                    )?;
                }

                for &idx in order.iter().rev() {
                    let node = &graph.nodes[idx];
                    if !forward_active.contains(&node.id) {
                        continue;
                    }
                    let Some((version, inv)) = tape.invocations.get(&node.id) else {
                        continue;
                    };
                    let has_cotangent =
                        version.manifest().outputs.iter().any(|p| {
                            step_node_cots.contains_key(&(node.id.clone(), p.name.clone()))
                        });
                    if !has_cotangent {
                        continue;
                    }

                    // Build dense output cotangents matching `version.manifest().outputs`.
                    let mut cot_handles = Vec::with_capacity(version.manifest().outputs.len());
                    for out_port in &version.manifest().outputs {
                        if let Some(&h) =
                            step_node_cots.get(&(node.id.clone(), out_port.name.clone()))
                        {
                            cot_handles.push(h);
                        } else {
                            let primal_h = tape.primals[&(node.id.clone(), out_port.name.clone())];
                            let dom = runtime.host().domain(primal_h)?;
                            let sch = runtime.host().schema(primal_h)?.clone();
                            let zero_h = runtime.host_mut().create(sch, dom)?;
                            cot_temp_handles.insert(zero_h);
                            cot_handles.push(zero_h);
                        }
                    }

                    if nodes_diff_seen.insert(node.id.clone()) {
                        nodes_differentiated.push(node.id.clone());
                    }

                    // 6a. Propagate gradients to each active input binding.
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
                                cot_temp_handles.insert(grad_h);
                                accumulate_field_cotangent(
                                    &mut step_node_cots,
                                    (up.clone(), port.clone()),
                                    grad_h,
                                    &mut cot_temp_handles,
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
                                cot_temp_handles.insert(grad_h);
                                accumulate_field_cotangent(
                                    &mut ext_cots,
                                    ext_name.clone(),
                                    grad_h,
                                    &mut cot_temp_handles,
                                    seed_cotangent,
                                    cache,
                                    runtime,
                                )?;
                            }
                            Binding::Previous {
                                source, initial, ..
                            } => {
                                let used_state = tape
                                    .used_state
                                    .contains(&(node.id.clone(), in_port.name.clone()));
                                if used_state {
                                    match source {
                                        Source::Node { node: sn, port: sp } => {
                                            let wants_sn = forward_active.contains(sn)
                                                || forward_sources
                                                    .contains(&(sn.clone(), sp.clone()));
                                            if !wants_sn {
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
                                            cot_temp_handles.insert(grad_h);
                                            let dest = if t > 0 {
                                                &mut next_carry_state_cots
                                            } else {
                                                &mut initial_state_cots
                                            };
                                            accumulate_field_cotangent(
                                                dest,
                                                (sn.clone(), sp.clone()),
                                                grad_h,
                                                &mut cot_temp_handles,
                                                seed_cotangent,
                                                cache,
                                                runtime,
                                            )?;
                                        }
                                        Source::External(ext_name) => {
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
                                            cot_temp_handles.insert(grad_h);
                                            accumulate_field_cotangent(
                                                &mut ext_cots,
                                                ext_name.clone(),
                                                grad_h,
                                                &mut cot_temp_handles,
                                                seed_cotangent,
                                                cache,
                                                runtime,
                                            )?;
                                        }
                                    }
                                } else {
                                    // Step read `from initial`: flow cotangent into `initial`
                                    // inside this same step (guaranteed earlier in `order`).
                                    match initial {
                                        Source::Node {
                                            node: init_n,
                                            port: init_p,
                                        } => {
                                            let wants_init = forward_active.contains(init_n)
                                                || forward_sources
                                                    .contains(&(init_n.clone(), init_p.clone()));
                                            if !wants_init {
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
                                            cot_temp_handles.insert(grad_h);
                                            accumulate_field_cotangent(
                                                &mut step_node_cots,
                                                (init_n.clone(), init_p.clone()),
                                                grad_h,
                                                &mut cot_temp_handles,
                                                seed_cotangent,
                                                cache,
                                                runtime,
                                            )?;
                                        }
                                        Source::External(ext_name) => {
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
                                            cot_temp_handles.insert(grad_h);
                                            accumulate_field_cotangent(
                                                &mut ext_cots,
                                                ext_name.clone(),
                                                grad_h,
                                                &mut cot_temp_handles,
                                                seed_cotangent,
                                                cache,
                                                runtime,
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 6b. Differentiate requested node & graph parameters and sum over time.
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
                        cot_temp_handles.insert(grad_h);
                        runtime.materialize(grad_h).map_err(|error| {
                            GraphAdjointError::Execution {
                                node: node.id.clone(),
                                error,
                            }
                        })?;
                        let structs = version
                            .module()
                            .map(|m| m.structs.as_slice())
                            .unwrap_or(&[]);
                        let val = {
                            let data = runtime.host().data(grad_h)?;
                            decode_value(p_decl.ty, structs, data.storage())
                        };
                        if cot_temp_handles.remove(&grad_h) {
                            let _ = runtime.release(grad_h);
                        }
                        if wants_node {
                            accum_param_value(&mut param_grads, node_target, val.clone());
                        }
                        if wants_graph && let Some(gt) = graph_target {
                            accum_param_value(&mut param_grads, gt, val);
                        }
                    }
                }

                // Preserve requested `NodeOutput` target cotangents on step `T - 1`
                // (for final-frame-only nodes) and on step `0` (for initializers /
                // step-0 outputs), releasing all other ephemeral step cotangents.
                if t + 1 == steps {
                    for key in &target_node_outputs {
                        if !step_needed.contains(&key.0)
                            && let Some(h) = step_node_cots.remove(key)
                        {
                            final_target_cots.insert(key.clone(), h);
                        }
                    }
                }
                if t == 0 {
                    for key in &target_node_outputs {
                        if let Some(h) = step_node_cots.remove(key) {
                            step0_target_cots.insert(key.clone(), h);
                        }
                    }
                }
                for (_, h) in step_node_cots {
                    if caller_seed_handle != Some(h) && cot_temp_handles.remove(&h) {
                        let _ = runtime.release(h);
                    }
                }
                carry_state_cots = next_carry_state_cots;
            }

            // Free this segment's forward tapes and its now-consumed checkpoint!
            for tape in seg_tapes.drain(..) {
                release_tape(tape, runtime);
            }
            if let Some(mut cp) = checkpoints[seg_idx].take() {
                release_state_map(&mut cp, runtime);
            }
        }

        // 7. Assemble requested targets, transferring ownership of returned Field handles.
        let mut fields = BTreeMap::new();
        let mut final_params = BTreeMap::new();

        for t in targets {
            match t {
                GradTarget::NodeOutput { node, port } => {
                    let key = (node.clone(), port.clone());
                    let picked = initial_state_cots
                        .remove(&key)
                        .or_else(|| step0_target_cots.remove(&key))
                        .or_else(|| final_target_cots.remove(&key));
                    if let Some(h) = picked {
                        let out_h = if caller_seed_handle == Some(h) {
                            clone_field_handle(runtime, h)?
                        } else {
                            cot_temp_handles.remove(&h);
                            h
                        };
                        fields.insert(t.clone(), out_h);
                    } else if let Some((dom, sch)) = target_layouts.get(&key) {
                        let z = runtime.host_mut().create(sch.clone(), *dom)?;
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
                    if let Some(h) = ext_cots.remove(name) {
                        cot_temp_handles.remove(&h);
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
            steps,
            checkpoints: checkpoints_stored,
            recomputations,
        })
    })();

    // Unconditional cleanup of every remaining owned handle on both Ok and Err.
    release_state_map(&mut working_state, runtime);
    for cp in checkpoints.into_iter().flatten() {
        let mut cp = cp;
        release_state_map(&mut cp, runtime);
    }
    for tape in last_seg_tapes {
        release_tape(tape, runtime);
    }
    for tape in seg_tapes {
        release_tape(tape, runtime);
    }
    for h in cot_temp_handles {
        let _ = runtime.release(h);
    }
    // `carry_state_cots`, `initial_state_cots`, `final_target_cots`,
    // `step0_target_cots`, and `ext_cots` only hold handles already tracked in
    // `cot_temp_handles` (or caller's seed), so dropping them now leaves zero leaks.
    let _ = (
        carry_state_cots,
        initial_state_cots,
        final_target_cots,
        step0_target_cots,
        ext_cots,
    );
    result
}

/// Computes the same-frame `Binding::Now` ancestor closure of `roots`.
fn now_ancestors(
    graph: &Graph,
    by_id: &BTreeMap<&NodeId, usize>,
    roots: impl IntoIterator<Item = NodeId>,
) -> BTreeSet<NodeId> {
    let mut visited = BTreeSet::new();
    let mut stack: Vec<usize> = roots
        .into_iter()
        .filter_map(|id| by_id.get(&id).copied())
        .collect();
    while let Some(idx) = stack.pop() {
        let node = &graph.nodes[idx];
        if !visited.insert(node.id.clone()) {
            continue;
        }
        for binding in node.inputs.values() {
            if let Binding::Now(Source::Node { node: up, .. }) = binding
                && let Some(&up_idx) = by_id.get(up)
            {
                stack.push(up_idx);
            }
        }
    }
    visited
}

/// Expands `base_needed` with `from initial` same-frame ancestors for any
/// `<~` binding whose state port is not yet present in `state`.
fn step_node_set(
    graph: &Graph,
    by_id: &BTreeMap<&NodeId, usize>,
    base_needed: &BTreeSet<NodeId>,
    state: &StateMap,
) -> BTreeSet<NodeId> {
    let mut needed = base_needed.clone();
    let mut stack: Vec<usize> = needed
        .iter()
        .filter_map(|id| by_id.get(id).copied())
        .collect();
    while let Some(idx) = stack.pop() {
        let node = &graph.nodes[idx];
        for binding in node.inputs.values() {
            match binding {
                Binding::Now(Source::Node { node: up, .. }) => {
                    if needed.insert(up.clone())
                        && let Some(&up_idx) = by_id.get(up)
                    {
                        stack.push(up_idx);
                    }
                }
                Binding::Now(Source::External(_)) => {}
                Binding::Previous {
                    source, initial, ..
                } => {
                    let has_state = match source {
                        Source::Node { node: sn, port: sp } => {
                            state.contains_key(&(sn.clone(), sp.clone()))
                        }
                        Source::External(_) => true,
                    };
                    if !has_state
                        && let Source::Node { node: init_up, .. } = initial
                        && needed.insert(init_up.clone())
                        && let Some(&up_idx) = by_id.get(init_up)
                    {
                        stack.push(up_idx);
                    }
                }
            }
        }
    }
    needed
}

/// Advances `context.time` for step `t` (`0`-based) by `t * dt`.
fn step_context(base: &Context, t: usize, dt: f64) -> Context {
    let mut ctx = *base;
    ctx.time = base.time + (t as f64) * dt;
    ctx
}

/// Executes one unfused forward step against `state` without touching `evaluator`.
#[allow(clippy::too_many_arguments)]
fn execute_forward_step(
    graph: &Graph,
    order: &[usize],
    needed: &BTreeSet<NodeId>,
    forward_active: &BTreeSet<NodeId>,
    state: &StateMap,
    externals: &BTreeMap<String, Handle>,
    context: &Context,
    params: &BTreeMap<String, Value>,
    runtime: &mut Runtime,
) -> Result<StepTape, GraphAdjointError> {
    let mut primals: BTreeMap<(NodeId, String), Handle> = BTreeMap::new();
    let mut invocations: BTreeMap<NodeId, (Arc<KernelVersion>, Invocation)> = BTreeMap::new();
    let mut used_state: BTreeSet<(NodeId, String)> = BTreeSet::new();

    let run = (|| -> Result<(), GraphAdjointError> {
        for &idx in order {
            let node = &graph.nodes[idx];
            if !needed.contains(&node.id) {
                continue;
            }
            let version = runtime.kernel(&node.kernel).ok_or_else(|| {
                GraphAdjointError::Invalid(format!(
                    "node `{}` references missing kernel `{}`",
                    node.id, node.kernel
                ))
            })?;
            let inv = resolve_step_invocation(
                graph,
                node,
                &version,
                state,
                &primals,
                externals,
                context,
                params,
                &mut used_state,
                runtime,
            )?;
            let outs =
                runtime
                    .execute(&version, &inv)
                    .map_err(|error| GraphAdjointError::Execution {
                        node: node.id.clone(),
                        error,
                    })?;
            for (out_port, h) in version.manifest().outputs.iter().zip(outs) {
                primals.insert((node.id.clone(), out_port.name.clone()), h);
            }
            if forward_active.contains(&node.id) {
                invocations.insert(node.id.clone(), (version, inv));
            }
        }
        Ok(())
    })();

    if let Err(e) = run {
        for (_, h) in primals {
            let _ = runtime.release(h);
        }
        return Err(e);
    }

    Ok(StepTape {
        primals,
        invocations,
        used_state,
    })
}

/// Resolves one node's forward [`Invocation`] during a BPTT step.
#[allow(clippy::too_many_arguments)]
fn resolve_step_invocation(
    graph: &Graph,
    node: &Node,
    version: &Arc<KernelVersion>,
    state: &StateMap,
    primals: &BTreeMap<(NodeId, String), Handle>,
    externals: &BTreeMap<String, Handle>,
    context: &Context,
    params: &BTreeMap<String, Value>,
    used_state: &mut BTreeSet<(NodeId, String)>,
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
                .ok_or_else(|| {
                    GraphAdjointError::Invalid(format!(
                        "node `{}` reads uncomputed upstream `{src_node}.{port}` in BPTT step",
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
                    Source::Node { node: sn, port: sp } => {
                        state.get(&(sn.clone(), sp.clone())).copied()
                    }
                    Source::External(name) => externals.get(name).copied(),
                };
                match from_state {
                    Some(h) => {
                        used_state.insert((node.id.clone(), port.name.clone()));
                        h
                    }
                    None => resolve_source(initial)?,
                }
            }
        };
        let dom = runtime.host().domain(handle)?;
        input_domains.insert(port.name.clone(), dom);
        inputs.push(handle);
    }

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

fn retain_state_map(src: &StateMap, runtime: &mut Runtime) -> Result<StateMap, GraphAdjointError> {
    let mut out = StateMap::new();
    for (k, &h) in src {
        if let Err(e) = runtime.retain(h) {
            release_state_map(&mut out, runtime);
            return Err(e.into());
        }
        out.insert(k.clone(), h);
    }
    Ok(out)
}

fn advance_state_map(
    state: &mut StateMap,
    state_ports: &BTreeSet<(NodeId, String)>,
    primals: &BTreeMap<(NodeId, String), Handle>,
    runtime: &mut Runtime,
) -> Result<(), GraphAdjointError> {
    for key in state_ports {
        if let Some(&new_h) = primals.get(key) {
            runtime.retain(new_h)?;
            if let Some(old_h) = state.insert(key.clone(), new_h) {
                let _ = runtime.release(old_h);
            }
        }
    }
    Ok(())
}

fn release_state_map(state: &mut StateMap, runtime: &mut Runtime) {
    let handles: Vec<Handle> = state.values().copied().collect();
    state.clear();
    for h in handles {
        let _ = runtime.release(h);
    }
}

fn release_tape(tape: StepTape, runtime: &mut Runtime) {
    for (_, h) in tape.primals {
        let _ = runtime.release(h);
    }
}

fn integer_sqrt(n: usize) -> usize {
    let mut x = (n as f64).sqrt() as usize;
    while x.saturating_add(1).saturating_mul(x.saturating_add(1)) <= n {
        x += 1;
    }
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    x
}
