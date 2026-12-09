//! Expands in-graph reverse-mode differentiation nodes (`node g: grad { ... }`)
//! into concrete Entelechy IR VJP, seed, scatter-accumulator, reconstruct, and
//! fan-out adder nodes registered as internal synthesized Kernels on `Runtime`.
//!
//! Because expanded nodes are ordinary IR Kernels executing on the existing
//! `Evaluator` fast path, they run 100% on-device (GPU, JIT, or CPU) with zero
//! CPU readback, inherit IR fusion and `<~` state semantics automatically,
//! hot-reload seamlessly when any upstream Kernel changes generation, and
//! export cleanly into standalone `.bundle` / single-page `.html` builds.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use entelechy_abi::{
    Capabilities, Capability, Handle, PortType, Scalar, Schema, Shape, Type, Value,
};
use entelechy_ir::adjoint::{AdjointKind, AdjointTarget};
use entelechy_ir::{
    Function, Instruction, KernelId, Manifest, Mode, Module, Op, Port, StructDef, ValueId,
    number_names, optimize, template, validate,
};
use entelechy_kernel::{Generation, KernelVersion, Runtime};

use crate::adjoint::{AdjointCache, GraphAdjointError};
use crate::{
    AdjointNode, Awake, Binding, DomainExpr, DomainOp, DomainSpec, Graph, Node, NodeId, Source,
};

/// Result of expanding every `grad` node in a [`Graph`] into concrete Kernel
/// nodes.
#[derive(Clone)]
pub struct ExpandedAdjoints {
    /// Concrete executable graph containing no `grad` nodes.
    pub graph: Arc<Graph>,
    /// Upstream `(KernelId, Generation)` pairs inspected while expanding; if
    /// any changes on a subsequent frame (via `publish` hot-reload), the
    /// expansion is rebuilt automatically.
    pub watched: Vec<(KernelId, Generation)>,
    /// Port aliases for multi-target `grad` nodes: `(orig_node, orig_port) ->
    /// (expanded_node, "result")`, enabling `read` / `cached` inspection on
    /// authored port names.
    pub port_aliases: BTreeMap<(NodeId, String), (NodeId, String)>,
}

/// Expands all in-graph `grad` nodes in `graph` into concrete reverse-mode
/// VJP subgraphs, preparing and registering synthesized Kernels on `runtime`.
///
/// Returns `Ok(None)` immediately when `graph` declares no `grad` nodes.
pub fn expand_adjoints(
    graph: &Graph,
    runtime: &mut Runtime,
    cache: &mut AdjointCache,
    externals: &BTreeMap<String, Handle>,
) -> Result<Option<ExpandedAdjoints>, GraphAdjointError> {
    if !graph.has_adjoints() {
        return Ok(None);
    }

    let order = graph.order()?;
    let mut expanded_nodes: Vec<Node> = Vec::with_capacity(graph.nodes.len() * 2);
    let mut expanded_index: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut watched_map: BTreeMap<KernelId, Generation> = BTreeMap::new();
    let mut port_aliases: BTreeMap<(NodeId, String), (NodeId, String)> = BTreeMap::new();

    for &idx in &order {
        let orig = &graph.nodes[idx];
        let mut node = orig.clone();
        rewrite_node_sources(&mut node, &port_aliases);

        let Some(adj) = graph.adjoints.get(&node.id) else {
            let pos = expanded_nodes.len();
            expanded_index.insert(node.id.clone(), pos);
            expanded_nodes.push(node);
            continue;
        };

        expand_one_grad(
            &node,
            adj,
            &mut expanded_nodes,
            &mut expanded_index,
            &mut watched_map,
            &mut port_aliases,
            runtime,
            cache,
            externals,
        )?;
    }

    let mut outputs = graph.outputs.clone();
    for (_, src) in &mut outputs {
        rewrite_source(src, &port_aliases);
    }
    let mut fallbacks = graph.fallbacks.clone();
    for (_, src) in &mut fallbacks {
        rewrite_source(src, &port_aliases);
    }
    let mut placed = graph.placed.clone();
    for (_, list) in &mut placed {
        for (_, src) in list {
            rewrite_source(src, &port_aliases);
        }
    }

    let expanded = Graph {
        name: graph.name.clone(),
        externals: graph.externals.clone(),
        texts: graph.texts.clone(),
        params: graph.params.clone(),
        requirements: graph.requirements.clone(),
        times_params: graph.times_params.clone(),
        times_rows: graph.times_rows.clone(),
        nodes: expanded_nodes,
        outputs,
        fallbacks,
        placed,
        repeated: graph.repeated.clone(),
        adjoints: BTreeMap::new(),
    };

    Ok(Some(ExpandedAdjoints {
        graph: Arc::new(expanded),
        watched: watched_map.into_iter().collect(),
        port_aliases,
    }))
}

#[allow(clippy::too_many_arguments)]
fn expand_one_grad(
    grad_node: &Node,
    adj: &AdjointNode,
    expanded_nodes: &mut Vec<Node>,
    expanded_index: &mut BTreeMap<NodeId, usize>,
    watched: &mut BTreeMap<KernelId, Generation>,
    port_aliases: &mut BTreeMap<(NodeId, String), (NodeId, String)>,
    runtime: &mut Runtime,
    cache: &mut AdjointCache,
    externals: &BTreeMap<String, Handle>,
) -> Result<(), GraphAdjointError> {
    let g_name = grad_node.id.0.as_ref();
    let of_src = Graph::adjoint_of(grad_node)
        .ok_or_else(|| GraphAdjointError::Invalid(format!("grad node `{g_name}` missing `of`")))?;
    let cot_src = Graph::adjoint_cotangent(grad_node).cloned();

    let mut targets: Vec<(String, Source)> = Vec::with_capacity(adj.targets.len());
    for port in &adj.targets {
        let src = Graph::adjoint_target(grad_node, port).ok_or_else(|| {
            GraphAdjointError::Invalid(format!(
                "grad node `{g_name}` missing target for port `{port}`"
            ))
        })?;
        targets.push((port.clone(), src.clone()));
    }

    // Resolve `of`: must be a `Source::Node` (a constant external has zero
    // derivative wrt other sources, or identity wrt itself — handled cleanly).
    let (seed_node_id, seed_port_name, seed_port, seed_structs) = match of_src {
        Source::Node { node, port } => {
            let Some(&pos) = expanded_index.get(node) else {
                return Err(GraphAdjointError::Invalid(format!(
                    "grad node `{g_name}` references unknown source `{node}.{port}`"
                )));
            };
            let prod = &expanded_nodes[pos];
            let ver = runtime.kernel(&prod.kernel).ok_or_else(|| {
                GraphAdjointError::Invalid(format!(
                    "grad node `{g_name}`: upstream node `{}` references missing kernel `{}`",
                    prod.id, prod.kernel
                ))
            })?;
            watched.insert(ver.id().clone(), ver.generation());
            let out_port = ver
                .manifest()
                .outputs
                .iter()
                .find(|p| p.name == *port)
                .cloned()
                .ok_or_else(|| {
                    GraphAdjointError::Invalid(format!(
                        "grad node `{g_name}`: node `{node}` has no output port `{port}`"
                    ))
                })?;
            let structs = ver.module().map(|m| m.structs.clone()).unwrap_or_default();
            (node.clone(), port.clone(), out_port, structs)
        }
        Source::External(name) => {
            return Err(GraphAdjointError::Invalid(format!(
                "grad node `{g_name}`: `of` must reference a node output, not external input `{name}`"
            )));
        }
    };

    // 1. Collect ancestors of `seed_node_id` through `Binding::Now` in
    //    `expanded_nodes` (already in topological order).
    let mut ancestors: BTreeSet<NodeId> = BTreeSet::new();
    let mut stack = vec![seed_node_id.clone()];
    while let Some(cur) = stack.pop() {
        if !ancestors.insert(cur.clone()) {
            continue;
        }
        if let Some(&pos) = expanded_index.get(&cur) {
            for binding in expanded_nodes[pos].inputs.values() {
                if let Binding::Now(Source::Node { node: up, .. }) = binding {
                    stack.push(up.clone());
                }
            }
        }
    }

    // 2. Collect forward-active nodes from `targets` through `Binding::Now`.
    let mut target_node_ports: BTreeSet<(NodeId, String)> = BTreeSet::new();
    let mut target_exts: BTreeSet<String> = BTreeSet::new();
    for (_, src) in &targets {
        match src {
            Source::Node { node, port } => {
                target_node_ports.insert((node.clone(), port.clone()));
            }
            Source::External(name) => {
                target_exts.insert(name.clone());
            }
        }
    }

    let mut forward_active: BTreeSet<NodeId> = BTreeSet::new();
    let snapshot_len = expanded_nodes.len();
    for node in &expanded_nodes[..snapshot_len] {
        if !ancestors.contains(&node.id) {
            continue;
        }
        let reads_active = node.inputs.values().any(|binding| match binding {
            Binding::Now(Source::Node { node: up, port }) => {
                forward_active.contains(up)
                    || target_node_ports.contains(&(up.clone(), port.clone()))
            }
            Binding::Now(Source::External(name)) => target_exts.contains(name),
            Binding::Previous { .. } => false,
        });
        if reads_active {
            forward_active.insert(node.id.clone());
        }
    }

    let mut synth_seq = 0usize;

    // 3. Resolve or synthesize the seed cotangent source (100% on-device).
    let seed_source = match cot_src {
        Some(src) => src,
        None => {
            let seed_ver = get_or_prepare_seed(
                cache,
                runtime,
                &seed_node_id,
                &seed_port_name,
                &seed_port,
                &seed_structs,
                adj.field.as_deref(),
                adj.weight,
            )?;
            let seed_id = NodeId::from(format!("__ad.{g_name}.seed"));
            let mut seed_inputs = BTreeMap::new();
            seed_inputs.insert(
                "__like".to_owned(),
                Binding::Now(Source::Node {
                    node: seed_node_id.clone(),
                    port: seed_port_name.clone(),
                }),
            );
            push_synth(
                expanded_nodes,
                expanded_index,
                "result",
                Node {
                    id: seed_id,
                    kernel: seed_ver.id().clone(),
                    inputs: seed_inputs,
                    params: BTreeMap::new(),
                    domain: None,
                    is_async: false,
                    awake: grad_node.awake.clone(),
                    at: grad_node.at.clone(),
                },
            )
        }
    };

    // 4. Reverse topological sweep emitting concrete VJP + fan-out adder nodes.
    let mut node_cots: BTreeMap<(NodeId, String), (Source, Shape, Schema)> = BTreeMap::new();
    let mut ext_cots: BTreeMap<String, (Source, Shape, Schema)> = BTreeMap::new();
    node_cots.insert(
        (seed_node_id.clone(), seed_port_name.clone()),
        (
            seed_source,
            seed_port.ty.shape,
            Schema::new(seed_port.ty.schema.scalars().to_vec()),
        ),
    );

    // Clone active node list in reverse topological order so we can freely push
    // synthetic nodes into `expanded_nodes`.
    let active_rev: Vec<Node> = expanded_nodes[..snapshot_len]
        .iter()
        .rev()
        .filter(|n| forward_active.contains(&n.id))
        .cloned()
        .collect();

    for u in &active_rev {
        let u_ver = runtime.kernel(&u.kernel).ok_or_else(|| {
            GraphAdjointError::Invalid(format!(
                "grad node `{g_name}`: active node `{}` references missing kernel `{}`",
                u.id, u.kernel
            ))
        })?;
        watched.insert(u_ver.id().clone(), u_ver.generation());

        let u_manifest = u_ver.manifest();
        let has_cot = u_manifest
            .outputs
            .iter()
            .any(|p| node_cots.contains_key(&(u.id.clone(), p.name.clone())));
        if !has_cot {
            continue;
        }

        // Dense cotangent sources for every output port of `u`.
        let mut cot_sources: Vec<Source> = Vec::with_capacity(u_manifest.outputs.len());
        for out_port in &u_manifest.outputs {
            if let Some((src, _, _)) = node_cots.get(&(u.id.clone(), out_port.name.clone())) {
                cot_sources.push(src.clone());
            } else {
                let zero_ver =
                    get_or_prepare_zero(cache, runtime, out_port.ty.shape, &out_port.ty.schema)?;
                synth_seq += 1;
                let zid = NodeId::from(format!("__ad.{g_name}.z{synth_seq}"));
                let mut z_inputs = BTreeMap::new();
                z_inputs.insert(
                    "__like".to_owned(),
                    Binding::Now(Source::Node {
                        node: u.id.clone(),
                        port: out_port.name.clone(),
                    }),
                );
                let z_src = push_synth(
                    expanded_nodes,
                    expanded_index,
                    "result",
                    Node {
                        id: zid,
                        kernel: zero_ver.id().clone(),
                        inputs: z_inputs,
                        params: BTreeMap::new(),
                        domain: None,
                        is_async: false,
                        awake: grad_node.awake.clone(),
                        at: grad_node.at.clone(),
                    },
                );
                cot_sources.push(z_src);
            }
        }

        // Execution domain of `u`'s forward pass.
        let u_first_in = u_manifest.inputs.first().map(|p| p.name.clone());
        let exec_domain = match u_manifest.mode {
            Mode::Reduce => u_first_in.map(|p| DomainSpec::Expr(DomainExpr::Size(p))),
            _ => u
                .domain
                .clone()
                .or_else(|| u_first_in.map(|p| DomainSpec::Expr(DomainExpr::Size(p)))),
        };

        for (in_idx, in_port) in u_manifest.inputs.iter().enumerate() {
            let Some(binding) = u.inputs.get(&in_port.name) else {
                continue;
            };
            let Binding::Now(src) = binding else {
                // Single-frame boundary: `<~` stops cleanly here.
                continue;
            };
            let is_wanted = match src {
                Source::Node { node: up, port } => {
                    forward_active.contains(up)
                        || target_node_ports.contains(&(up.clone(), port.clone()))
                }
                Source::External(name) => target_exts.contains(name),
            };
            if !is_wanted {
                continue;
            }

            let compiled = cache.get_or_prepare_vjp(
                &u.id,
                &u_ver,
                AdjointTarget::Input(in_idx as u32),
                runtime,
            )?;
            runtime.register_synthesized(Arc::clone(&compiled.vjp));
            if let Some(ref recon) = compiled.reconstruct {
                runtime.register_synthesized(Arc::clone(recon));
            }

            // Build input bindings for `vjp`: all original forward bindings +
            // cotangent bindings read directly from `compiled.vjp`'s manifest
            // (supporting arbitrary higher-order `grad` of `grad`).
            let mut vjp_inputs = u.inputs.clone();
            let cot_base = if compiled.cotangents_first {
                0usize
            } else {
                u_manifest.inputs.len()
            };
            for (k, cot_s) in cot_sources.iter().enumerate() {
                let cot_port_name = compiled.vjp.manifest().inputs[cot_base + k].name.clone();
                vjp_inputs.insert(cot_port_name, Binding::Now(cot_s.clone()));
            }

            let grad_src = match compiled.kind {
                AdjointKind::PointwiseMap => {
                    synth_seq += 1;
                    let vid = NodeId::from(format!("__ad.{g_name}.v{synth_seq}"));
                    let vjp_out = compiled.vjp.manifest().outputs[0].name.clone();
                    push_synth(
                        expanded_nodes,
                        expanded_index,
                        &vjp_out,
                        Node {
                            id: vid,
                            kernel: compiled.vjp.id().clone(),
                            inputs: vjp_inputs,
                            params: u.params.clone(),
                            domain: exec_domain.clone(),
                            is_async: false,
                            awake: grad_node.awake.clone(),
                            at: grad_node.at.clone(),
                        },
                    )
                }
                AdjointKind::FixedPointScatter { float_words } => {
                    // 1) On-device zero `Rows<IVec4>` accumulator sized
                    //    `max(count(__like) * float_words, 1)`.
                    let acc_ver = get_or_prepare_zero_ivec4(
                        cache,
                        runtime,
                        in_port.ty.shape,
                        &in_port.ty.schema,
                    )?;
                    synth_seq += 1;
                    let acc_id = NodeId::from(format!("__ad.{g_name}.a{synth_seq}"));
                    let mut acc_inputs = BTreeMap::new();
                    acc_inputs.insert("__like".to_owned(), Binding::Now(src.clone()));
                    let acc_domain = DomainSpec::Expr(DomainExpr::Call(
                        "max".to_owned(),
                        vec![
                            DomainExpr::Binary(
                                DomainOp::Mul,
                                Box::new(DomainExpr::Count("__like".to_owned())),
                                Box::new(DomainExpr::Int(i64::from(float_words))),
                            ),
                            DomainExpr::Int(1),
                        ],
                    ));
                    let acc_src = push_synth(
                        expanded_nodes,
                        expanded_index,
                        "result",
                        Node {
                            id: acc_id,
                            kernel: acc_ver.id().clone(),
                            inputs: acc_inputs,
                            params: BTreeMap::new(),
                            domain: Some(acc_domain),
                            is_async: false,
                            awake: grad_node.awake.clone(),
                            at: grad_node.at.clone(),
                        },
                    );

                    // 2) Scatter VJP accumulating fixed-point `IVec4` limbs on GPU.
                    vjp_inputs.insert("__grad_acc".to_owned(), Binding::Now(acc_src));
                    synth_seq += 1;
                    let scat_id = NodeId::from(format!("__ad.{g_name}.s{synth_seq}"));
                    let scat_out = compiled.vjp.manifest().outputs[0].name.clone();
                    let scat_src = push_synth(
                        expanded_nodes,
                        expanded_index,
                        &scat_out,
                        Node {
                            id: scat_id,
                            kernel: compiled.vjp.id().clone(),
                            inputs: vjp_inputs,
                            params: u.params.clone(),
                            domain: exec_domain.clone(),
                            is_async: false,
                            awake: grad_node.awake.clone(),
                            at: grad_node.at.clone(),
                        },
                    );

                    // 3) Reconstruct target `(Shape, Schema, Domain)` from `IVec4` limbs.
                    let recon_ver = compiled
                        .reconstruct
                        .as_ref()
                        .expect("FixedPointScatter carries reconstruct module");
                    synth_seq += 1;
                    let rec_id = NodeId::from(format!("__ad.{g_name}.r{synth_seq}"));
                    let mut rec_inputs = BTreeMap::new();
                    rec_inputs.insert("__grad_acc".to_owned(), Binding::Now(scat_src));
                    rec_inputs.insert("__grad_like".to_owned(), Binding::Now(src.clone()));
                    let recon_out = recon_ver.manifest().outputs[0].name.clone();
                    push_synth(
                        expanded_nodes,
                        expanded_index,
                        &recon_out,
                        Node {
                            id: rec_id,
                            kernel: recon_ver.id().clone(),
                            inputs: rec_inputs,
                            params: BTreeMap::new(),
                            domain: Some(DomainSpec::Expr(DomainExpr::Size(
                                "__grad_like".to_owned(),
                            ))),
                            is_async: false,
                            awake: grad_node.awake.clone(),
                            at: grad_node.at.clone(),
                        },
                    )
                }
                AdjointKind::ParamReduce => {
                    return Err(GraphAdjointError::Invalid(format!(
                        "unexpected ParamReduce for input target on `{}`",
                        u.id
                    )));
                }
            };

            let target_shape = in_port.ty.shape;
            let target_schema = Schema::new(in_port.ty.schema.scalars().to_vec());

            // Accumulate (emitting an on-device fan-out adder node if needed).
            match src {
                Source::Node { node: up, port } => {
                    accumulate_cot_source(
                        &mut node_cots,
                        (up.clone(), port.clone()),
                        grad_src,
                        target_shape,
                        target_schema,
                        g_name,
                        &mut synth_seq,
                        grad_node,
                        expanded_nodes,
                        expanded_index,
                        cache,
                        runtime,
                    )?;
                }
                Source::External(ext_name) => {
                    accumulate_cot_source(
                        &mut ext_cots,
                        ext_name.clone(),
                        grad_src,
                        target_shape,
                        target_schema,
                        g_name,
                        &mut synth_seq,
                        grad_node,
                        expanded_nodes,
                        expanded_index,
                        cache,
                        runtime,
                    )?;
                }
            }
        }
    }

    // 5. Alias or emit output node(s) for each requested target port.
    //    When the target cotangent already comes from a graph node (the normal
    //    case), record a zero-copy port alias instead of synthesizing a
    //    full-field identity copy Kernel. Only fall back to an identity node if
    //    the cotangent is directly an External input.
    let single_result = targets.len() == 1 && targets[0].0 == "result";
    for (out_port_name, target_src) in &targets {
        let (cot_source, shape, schema) = match target_src {
            Source::Node { node, port } => {
                if let Some(entry) = node_cots.get(&(node.clone(), port.clone())) {
                    entry.clone()
                } else {
                    // Disconnected target: synthesize zero Field matching target's layout.
                    let (shape, schema) = resolve_source_layout(
                        target_src,
                        expanded_nodes,
                        expanded_index,
                        runtime,
                        externals,
                    )?;
                    let zero_ver = get_or_prepare_zero(cache, runtime, shape, &schema)?;
                    synth_seq += 1;
                    let zid = NodeId::from(format!("__ad.{g_name}.dz{synth_seq}"));
                    let mut z_inputs = BTreeMap::new();
                    z_inputs.insert("__like".to_owned(), Binding::Now(target_src.clone()));
                    let z_src = push_synth(
                        expanded_nodes,
                        expanded_index,
                        "result",
                        Node {
                            id: zid,
                            kernel: zero_ver.id().clone(),
                            inputs: z_inputs,
                            params: BTreeMap::new(),
                            domain: None,
                            is_async: false,
                            awake: grad_node.awake.clone(),
                            at: grad_node.at.clone(),
                        },
                    );
                    (z_src, shape, schema)
                }
            }
            Source::External(name) => {
                if let Some(entry) = ext_cots.get(name) {
                    entry.clone()
                } else {
                    let (shape, schema) = resolve_source_layout(
                        target_src,
                        expanded_nodes,
                        expanded_index,
                        runtime,
                        externals,
                    )?;
                    let zero_ver = get_or_prepare_zero(cache, runtime, shape, &schema)?;
                    synth_seq += 1;
                    let zid = NodeId::from(format!("__ad.{g_name}.dz{synth_seq}"));
                    let mut z_inputs = BTreeMap::new();
                    z_inputs.insert("__like".to_owned(), Binding::Now(target_src.clone()));
                    let z_src = push_synth(
                        expanded_nodes,
                        expanded_index,
                        "result",
                        Node {
                            id: zid,
                            kernel: zero_ver.id().clone(),
                            inputs: z_inputs,
                            params: BTreeMap::new(),
                            domain: None,
                            is_async: false,
                            awake: grad_node.awake.clone(),
                            at: grad_node.at.clone(),
                        },
                    );
                    (z_src, shape, schema)
                }
            }
        };

        if let Source::Node {
            node: src_node,
            port: src_port,
        } = cot_source
        {
            port_aliases.insert(
                (grad_node.id.clone(), out_port_name.clone()),
                (src_node, src_port),
            );
            continue;
        }

        let id_ver = get_or_prepare_identity(cache, runtime, shape, &schema)?;
        let out_node_id = if single_result {
            grad_node.id.clone()
        } else {
            let oid = NodeId::from(format!("__ad.{g_name}.out.{out_port_name}"));
            port_aliases.insert(
                (grad_node.id.clone(), out_port_name.clone()),
                (oid.clone(), "result".to_owned()),
            );
            oid
        };
        let mut id_inputs = BTreeMap::new();
        id_inputs.insert("__in".to_owned(), Binding::Now(cot_source));
        let pos = expanded_nodes.len();
        expanded_index.insert(out_node_id.clone(), pos);
        expanded_nodes.push(Node {
            id: out_node_id,
            kernel: id_ver.id().clone(),
            inputs: id_inputs,
            params: BTreeMap::new(),
            domain: None,
            is_async: false,
            awake: grad_node.awake.clone(),
            at: grad_node.at.clone(),
        });
    }

    Ok(())
}

fn push_synth(
    nodes: &mut Vec<Node>,
    index: &mut BTreeMap<NodeId, usize>,
    out_port: &str,
    node: Node,
) -> Source {
    let nid = node.id.clone();
    let pos = nodes.len();
    index.insert(nid.clone(), pos);
    nodes.push(node);
    Source::Node {
        node: nid,
        port: out_port.to_owned(),
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_cot_source<K: Ord>(
    map: &mut BTreeMap<K, (Source, Shape, Schema)>,
    key: K,
    delta: Source,
    shape: Shape,
    schema: Schema,
    g_name: &str,
    synth_seq: &mut usize,
    grad_node: &Node,
    expanded_nodes: &mut Vec<Node>,
    expanded_index: &mut BTreeMap<NodeId, usize>,
    cache: &mut AdjointCache,
    runtime: &mut Runtime,
) -> Result<(), GraphAdjointError> {
    let Some((prev_src, _, _)) = map.get(&key).cloned() else {
        map.insert(key, (delta, shape, schema));
        return Ok(());
    };
    let adder = cache.get_or_prepare_adder(shape, &schema, runtime)?;
    runtime.register_synthesized(Arc::clone(&adder));
    *synth_seq += 1;
    let add_id = NodeId::from(format!("__ad.{g_name}.add{synth_seq}"));
    let mut add_inputs = BTreeMap::new();
    add_inputs.insert("a".to_owned(), Binding::Now(prev_src));
    add_inputs.insert("b".to_owned(), Binding::Now(delta));
    let pos = expanded_nodes.len();
    expanded_index.insert(add_id.clone(), pos);
    expanded_nodes.push(Node {
        id: add_id.clone(),
        kernel: adder.id().clone(),
        inputs: add_inputs,
        params: BTreeMap::new(),
        domain: None,
        is_async: false,
        awake: grad_node.awake.clone(),
        at: grad_node.at.clone(),
    });
    map.insert(
        key,
        (
            Source::Node {
                node: add_id,
                port: "out".to_owned(),
            },
            shape,
            schema,
        ),
    );
    Ok(())
}

fn resolve_source_layout(
    src: &Source,
    expanded_nodes: &[Node],
    expanded_index: &BTreeMap<NodeId, usize>,
    runtime: &Runtime,
    externals: &BTreeMap<String, Handle>,
) -> Result<(Shape, Schema), GraphAdjointError> {
    match src {
        Source::Node { node, port } => {
            let Some(&pos) = expanded_index.get(node) else {
                return Err(GraphAdjointError::Invalid(format!(
                    "unknown target node `{node}`"
                )));
            };
            let prod = &expanded_nodes[pos];
            let ver = runtime.kernel(&prod.kernel).ok_or_else(|| {
                GraphAdjointError::Invalid(format!(
                    "target node `{node}` references missing kernel `{}`",
                    prod.kernel
                ))
            })?;
            let out = ver
                .manifest()
                .outputs
                .iter()
                .find(|p| p.name == *port)
                .ok_or_else(|| {
                    GraphAdjointError::Invalid(format!(
                        "target node `{node}` has no output port `{port}`"
                    ))
                })?;
            Ok((out.ty.shape, Schema::new(out.ty.schema.scalars().to_vec())))
        }
        Source::External(name) => {
            if let Some(&h) = externals.get(name) {
                let dom = runtime.host().domain(h)?;
                let sch = runtime.host().schema(h)?.clone();
                return Ok((dom.shape(), sch));
            }
            // Fall back to any node reading this external.
            for n in expanded_nodes {
                if let Some(ver) = runtime.kernel(&n.kernel) {
                    for p in &ver.manifest().inputs {
                        if let Some(Binding::Now(Source::External(ext))) = n.inputs.get(&p.name)
                            && ext == name
                        {
                            return Ok((p.ty.shape, Schema::new(p.ty.schema.scalars().to_vec())));
                        }
                    }
                }
            }
            Err(GraphAdjointError::Invalid(format!(
                "cannot determine layout for external target `{name}`"
            )))
        }
    }
}

fn rewrite_source(src: &mut Source, aliases: &BTreeMap<(NodeId, String), (NodeId, String)>) {
    if let Source::Node { node, port } = src
        && let Some((new_node, new_port)) = aliases.get(&(node.clone(), port.clone()))
    {
        *node = new_node.clone();
        *port = new_port.clone();
    }
}

fn rewrite_node_sources(node: &mut Node, aliases: &BTreeMap<(NodeId, String), (NodeId, String)>) {
    if aliases.is_empty() {
        return;
    }
    for binding in node.inputs.values_mut() {
        match binding {
            Binding::Now(src) => rewrite_source(src, aliases),
            Binding::Previous {
                source, initial, ..
            } => {
                rewrite_source(source, aliases);
                rewrite_source(initial, aliases);
            }
        }
    }
    for awake in &mut node.awake {
        rewrite_awake(awake, aliases);
    }
}

fn rewrite_awake(awake: &mut Awake, aliases: &BTreeMap<(NodeId, String), (NodeId, String)>) {
    rewrite_source(&mut awake.source, aliases);
}

/// Logical scalars extracted from raw schema words (`Double`/`Long` occupy 2
/// words in `Schema::scalars()`).
pub(crate) fn logical_scalars(raw: &[Scalar]) -> Vec<Scalar> {
    let mut out = Vec::with_capacity(raw.len());
    let mut w = 0usize;
    while w < raw.len() {
        let s = raw[w];
        out.push(s);
        w += s.words();
    }
    out
}

/// Flat IR element type matching `logical` scalars word-for-word.
pub(crate) fn flat_type_for_logical(logical: &[Scalar]) -> (Type, Vec<StructDef>) {
    match logical {
        [Scalar::Float] => (Type::Float, Vec::new()),
        [Scalar::Double] => (Type::Double, Vec::new()),
        [Scalar::Int] => (Type::Int, Vec::new()),
        [Scalar::Long] => (Type::Long, Vec::new()),
        [Scalar::Bool] => (Type::Bool, Vec::new()),
        [Scalar::Float, Scalar::Float] => (Type::Vec2, Vec::new()),
        [Scalar::Float, Scalar::Float, Scalar::Float] => (Type::Vec3, Vec::new()),
        [Scalar::Float, Scalar::Float, Scalar::Float, Scalar::Float] => (Type::Vec4, Vec::new()),
        _ => {
            let fields = logical
                .iter()
                .enumerate()
                .map(|(k, &s)| entelechy_ir::Field {
                    name: format!("w{k}"),
                    ty: Type::Scalar(s),
                })
                .collect();
            (
                Type::Struct(0),
                vec![StructDef::record("__grad_flat", fields)],
            )
        }
    }
}

/// Deterministic FNV-1a 64-bit hash over a synthesized helper's layout and tags.
pub(crate) fn hash_layout(tag: &[u8], shape: Shape, scalars: &[Scalar], extra: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(tag);
    mix(&[match shape {
        Shape::Rows => 1,
        Shape::Grid => 2,
        Shape::Volume => 3,
    }]);
    for &s in scalars {
        mix(&[match s {
            Scalar::Float => 1,
            Scalar::Int => 2,
            Scalar::Bool => 3,
            Scalar::Double => 4,
            Scalar::Long => 5,
        }]);
    }
    mix(&[0xff]);
    mix(extra);
    h
}

/// Resolves optional `field` name on `port` (`number_names` + `r/g/b/a`
/// aliases) to the set of logical float/double scalar indices to seed.
pub(crate) fn resolve_seeded_logical_indices(
    node: &NodeId,
    port_name: &str,
    port: &Port,
    structs: &[StructDef],
    field: Option<&str>,
) -> Result<Vec<usize>, GraphAdjointError> {
    let logical = logical_scalars(port.ty.schema.scalars());
    let Some(name) = field else {
        let floats: Vec<usize> = logical
            .iter()
            .enumerate()
            .filter_map(|(i, s)| matches!(s, Scalar::Float | Scalar::Double).then_some(i))
            .collect();
        if floats.is_empty() {
            return Err(GraphAdjointError::Invalid(format!(
                "`{node}.{port_name}` has no floating-point fields to differentiate (schema: {})",
                port.ty.schema
            )));
        }
        return Ok(floats);
    };
    let names = number_names(port.ty.element, structs).unwrap_or_default();
    let idx = names.iter().position(|n| n == name).or_else(|| {
        let is_vec4 = names.len() == 4
            && names[0] == "x"
            && names[1] == "y"
            && names[2] == "z"
            && names[3] == "w";
        let is_vec3 = names.len() == 3 && names[0] == "x" && names[1] == "y" && names[2] == "z";
        if is_vec4 || is_vec3 {
            match name {
                "r" => Some(0),
                "g" => Some(1),
                "b" => Some(2),
                "a" if is_vec4 => Some(3),
                _ => None,
            }
        } else {
            None
        }
    });
    let Some(idx) = idx else {
        let available: Vec<&str> = names
            .iter()
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .collect();
        return Err(GraphAdjointError::Invalid(format!(
            "`{name}` is not a field of `{node}.{port_name}` (fields: {})",
            available.join(", ")
        )));
    };
    let Some(&scalar) = logical.get(idx) else {
        return Err(GraphAdjointError::Invalid(format!(
            "field `{name}` index {idx} is out of range for `{node}.{port_name}`"
        )));
    };
    if !matches!(scalar, Scalar::Float | Scalar::Double) {
        return Err(GraphAdjointError::Invalid(format!(
            "field `{name}` of `{node}.{port_name}` is `{scalar:?}`, which is discrete and not differentiable"
        )));
    }
    Ok(vec![idx])
}

#[allow(clippy::too_many_arguments)]
fn get_or_prepare_seed(
    cache: &mut AdjointCache,
    runtime: &mut Runtime,
    node: &NodeId,
    port_name: &str,
    port: &Port,
    structs: &[StructDef],
    field: Option<&str>,
    weight: f64,
) -> Result<Arc<KernelVersion>, GraphAdjointError> {
    let seeded = resolve_seeded_logical_indices(node, port_name, port, structs, field)?;
    let raw_scalars = port.ty.schema.scalars();
    let mut extra = Vec::with_capacity(8 + seeded.len() * 4);
    extra.extend_from_slice(&weight.to_bits().to_le_bytes());
    for &i in &seeded {
        extra.extend_from_slice(&(i as u32).to_le_bytes());
    }
    let hash = hash_layout(b"seed", port.ty.shape, raw_scalars, &extra);
    if let Some(hit) = cache.helpers.get(&hash) {
        runtime.register_synthesized(Arc::clone(hit));
        return Ok(Arc::clone(hit));
    }

    let logical = logical_scalars(raw_scalars);
    let (elem_ty, flat_structs) = flat_type_for_logical(&logical);

    let mut body = Vec::new();
    let mut next = 0u32;
    let mut push = |ty: Type, op: Op| -> ValueId {
        let id = ValueId(next);
        next += 1;
        body.push(Instruction { id, ty, op });
        id
    };

    let lane_val = |idx: usize, s: Scalar| -> Value {
        if seeded.contains(&idx) {
            match s {
                Scalar::Float => Value::Float(weight as f32),
                Scalar::Double => Value::Double(weight),
                _ => template(Type::Scalar(s), &[]),
            }
        } else {
            template(Type::Scalar(s), &[])
        }
    };

    let res = match elem_ty {
        Type::Float | Type::Double | Type::Int | Type::Long | Type::Bool => {
            push(elem_ty, Op::Const(lane_val(0, logical[0])))
        }
        Type::Vec2 | Type::Vec3 | Type::Vec4 => {
            let parts: Vec<ValueId> = logical
                .iter()
                .enumerate()
                .map(|(k, &s)| push(Type::Scalar(s), Op::Const(lane_val(k, s))))
                .collect();
            push(elem_ty, Op::Construct(parts))
        }
        Type::Struct(_) => {
            let parts: Vec<ValueId> = logical
                .iter()
                .enumerate()
                .map(|(k, &s)| push(Type::Scalar(s), Op::Const(lane_val(k, s))))
                .collect();
            push(elem_ty, Op::Construct(parts))
        }
        _ => unreachable!("flat_type_for_logical returns scalar, vec, or struct"),
    };

    let pty = PortType {
        element: elem_ty,
        shape: port.ty.shape,
        schema: Schema::new(raw_scalars.to_vec()),
    };
    let mut requires = Capabilities::none();
    requires.insert(Capability::FieldRead);
    requires.insert(Capability::FieldWrite);

    let id = KernelId::new(&format!("ad_syn.seed_{hash:016x}"), 1)
        .map_err(|e| GraphAdjointError::Invalid(e.to_string()))?;
    let module = Module {
        manifest: Manifest {
            id: id.clone(),
            mode: Mode::Map,
            requires,
            inputs: vec![Port {
                name: "__like".to_owned(),
                ty: pty.clone(),
            }],
            params: Vec::new(),
            outputs: vec![Port {
                name: "result".to_owned(),
                ty: pty,
            }],
            memories: Vec::new(),
            budget: entelechy_ir::DEFAULT_BUDGET,
        },
        structs: flat_structs,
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
    let validated = validate(optimize(
        (*validate(module).map_err(|e| {
            GraphAdjointError::Invalid(format!("synthesized seed IR invalid: {e}"))
        })?)
        .clone(),
    ))
    .map_err(|e| GraphAdjointError::Invalid(format!("optimized seed IR invalid: {e}")))?;

    let cand = runtime.prepare_module(validated, "")?;
    let ver = runtime.detach(cand, id);
    runtime.register_synthesized(Arc::clone(&ver));
    cache.helpers.insert(hash, Arc::clone(&ver));
    Ok(ver)
}

fn get_or_prepare_zero(
    cache: &mut AdjointCache,
    runtime: &mut Runtime,
    shape: Shape,
    schema: &Schema,
) -> Result<Arc<KernelVersion>, GraphAdjointError> {
    let raw_scalars = schema.scalars();
    let hash = hash_layout(b"zero", shape, raw_scalars, &[]);
    if let Some(hit) = cache.helpers.get(&hash) {
        runtime.register_synthesized(Arc::clone(hit));
        return Ok(Arc::clone(hit));
    }

    let logical = logical_scalars(raw_scalars);
    let (elem_ty, flat_structs) = flat_type_for_logical(&logical);

    let mut body = Vec::new();
    let mut next = 0u32;
    let mut push = |ty: Type, op: Op| -> ValueId {
        let id = ValueId(next);
        next += 1;
        body.push(Instruction { id, ty, op });
        id
    };

    let res = match elem_ty {
        Type::Float | Type::Double | Type::Int | Type::Long | Type::Bool => {
            push(elem_ty, Op::Const(template(elem_ty, &[])))
        }
        Type::Vec2 | Type::Vec3 | Type::Vec4 | Type::Struct(_) => {
            let parts: Vec<ValueId> = logical
                .iter()
                .map(|&s| push(Type::Scalar(s), Op::Const(template(Type::Scalar(s), &[]))))
                .collect();
            push(elem_ty, Op::Construct(parts))
        }
        _ => unreachable!(),
    };

    let pty = PortType {
        element: elem_ty,
        shape,
        schema: Schema::new(raw_scalars.to_vec()),
    };
    let mut requires = Capabilities::none();
    requires.insert(Capability::FieldRead);
    requires.insert(Capability::FieldWrite);

    let id = KernelId::new(&format!("ad_syn.zero_{hash:016x}"), 1)
        .map_err(|e| GraphAdjointError::Invalid(e.to_string()))?;
    let module = Module {
        manifest: Manifest {
            id: id.clone(),
            mode: Mode::Map,
            requires,
            inputs: vec![Port {
                name: "__like".to_owned(),
                ty: pty.clone(),
            }],
            params: Vec::new(),
            outputs: vec![Port {
                name: "result".to_owned(),
                ty: pty,
            }],
            memories: Vec::new(),
            budget: entelechy_ir::DEFAULT_BUDGET,
        },
        structs: flat_structs,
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
    let validated = validate(optimize(
        (*validate(module).map_err(|e| {
            GraphAdjointError::Invalid(format!("synthesized zero IR invalid: {e}"))
        })?)
        .clone(),
    ))
    .map_err(|e| GraphAdjointError::Invalid(format!("optimized zero IR invalid: {e}")))?;

    let cand = runtime.prepare_module(validated, "")?;
    let ver = runtime.detach(cand, id);
    runtime.register_synthesized(Arc::clone(&ver));
    cache.helpers.insert(hash, Arc::clone(&ver));
    Ok(ver)
}

fn get_or_prepare_zero_ivec4(
    cache: &mut AdjointCache,
    runtime: &mut Runtime,
    like_shape: Shape,
    like_schema: &Schema,
) -> Result<Arc<KernelVersion>, GraphAdjointError> {
    let raw_scalars = like_schema.scalars();
    let hash = hash_layout(b"zacc", like_shape, raw_scalars, &[]);
    if let Some(hit) = cache.helpers.get(&hash) {
        runtime.register_synthesized(Arc::clone(hit));
        return Ok(Arc::clone(hit));
    }

    let logical = logical_scalars(raw_scalars);
    let (like_ty, flat_structs) = flat_type_for_logical(&logical);

    let body = vec![
        Instruction {
            id: ValueId(0),
            ty: Type::Int,
            op: Op::Const(Value::Int(0)),
        },
        Instruction {
            id: ValueId(1),
            ty: Type::IVec4,
            op: Op::Construct(vec![ValueId(0), ValueId(0), ValueId(0), ValueId(0)]),
        },
    ];
    let mut requires = Capabilities::none();
    requires.insert(Capability::FieldRead);
    requires.insert(Capability::FieldWrite);

    let id = KernelId::new(&format!("ad_syn.zacc_{hash:016x}"), 1)
        .map_err(|e| GraphAdjointError::Invalid(e.to_string()))?;
    let module = Module {
        manifest: Manifest {
            id: id.clone(),
            mode: Mode::Map,
            requires,
            inputs: vec![Port {
                name: "__like".to_owned(),
                ty: PortType {
                    element: like_ty,
                    shape: like_shape,
                    schema: Schema::new(raw_scalars.to_vec()),
                },
            }],
            params: Vec::new(),
            outputs: vec![Port {
                name: "result".to_owned(),
                ty: PortType {
                    element: Type::IVec4,
                    shape: Shape::Rows,
                    schema: Schema::new(vec![Scalar::Int; 4]),
                },
            }],
            memories: Vec::new(),
            budget: entelechy_ir::DEFAULT_BUDGET,
        },
        structs: flat_structs,
        functions: Vec::new(),
        entry: Function {
            name: "entry".to_owned(),
            args: Vec::new(),
            body,
            results: vec![ValueId(1)],
            bindings: Vec::new(),
        },
        merge: None,
        init: None,
    };
    let validated = validate(optimize(
        (*validate(module).map_err(|e| {
            GraphAdjointError::Invalid(format!("synthesized zero_ivec4 IR invalid: {e}"))
        })?)
        .clone(),
    ))
    .map_err(|e| GraphAdjointError::Invalid(format!("optimized zero_ivec4 IR invalid: {e}")))?;

    let cand = runtime.prepare_module(validated, "")?;
    let ver = runtime.detach(cand, id);
    runtime.register_synthesized(Arc::clone(&ver));
    cache.helpers.insert(hash, Arc::clone(&ver));
    Ok(ver)
}

fn get_or_prepare_identity(
    cache: &mut AdjointCache,
    runtime: &mut Runtime,
    shape: Shape,
    schema: &Schema,
) -> Result<Arc<KernelVersion>, GraphAdjointError> {
    let raw_scalars = schema.scalars();
    let hash = hash_layout(b"ident", shape, raw_scalars, &[]);
    if let Some(hit) = cache.helpers.get(&hash) {
        runtime.register_synthesized(Arc::clone(hit));
        return Ok(Arc::clone(hit));
    }

    let logical = logical_scalars(raw_scalars);
    let (elem_ty, flat_structs) = flat_type_for_logical(&logical);

    let pty = PortType {
        element: elem_ty,
        shape,
        schema: Schema::new(raw_scalars.to_vec()),
    };
    let mut requires = Capabilities::none();
    requires.insert(Capability::FieldRead);
    requires.insert(Capability::FieldWrite);

    let id = KernelId::new(&format!("ad_syn.id_{hash:016x}"), 1)
        .map_err(|e| GraphAdjointError::Invalid(e.to_string()))?;
    let module = Module {
        manifest: Manifest {
            id: id.clone(),
            mode: Mode::Map,
            requires,
            inputs: vec![Port {
                name: "__in".to_owned(),
                ty: pty.clone(),
            }],
            params: Vec::new(),
            outputs: vec![Port {
                name: "result".to_owned(),
                ty: pty,
            }],
            memories: Vec::new(),
            budget: entelechy_ir::DEFAULT_BUDGET,
        },
        structs: flat_structs,
        functions: Vec::new(),
        entry: Function {
            name: "entry".to_owned(),
            args: Vec::new(),
            body: vec![Instruction {
                id: ValueId(0),
                ty: elem_ty,
                op: Op::Sample(0),
            }],
            results: vec![ValueId(0)],
            bindings: Vec::new(),
        },
        merge: None,
        init: None,
    };
    let validated = validate(optimize(
        (*validate(module).map_err(|e| {
            GraphAdjointError::Invalid(format!("synthesized identity IR invalid: {e}"))
        })?)
        .clone(),
    ))
    .map_err(|e| GraphAdjointError::Invalid(format!("optimized identity IR invalid: {e}")))?;

    let cand = runtime.prepare_module(validated, "")?;
    let ver = runtime.detach(cand, id);
    runtime.register_synthesized(Arc::clone(&ver));
    cache.helpers.insert(hash, Arc::clone(&ver));
    Ok(ver)
}
