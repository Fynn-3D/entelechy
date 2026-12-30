//! Pre-execution prediction of nodes that execute on the ordered (CPU/JIT)
//! backend rather than the main device, so unused device pipelines can be
//! skipped at load time and small CPU chains warmed ahead of Frame 1.

use super::*;

/// Nodes predicted before execution to execute on the ordered backend rather
/// than the main device ([`Evaluator::runs_off_device`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OffDevice {
    /// Nodes predicted to execute on the ordered backend unconditionally
    /// (`<= FEW_ELEMENTS` runs whose inputs stay off-device or fit the
    /// long-work `FEW_LONG_WORK` fresh-bytes bound, plus modest pure-host
    /// `host_outputs` producers within `HOST_BOUND_ELEMENTS` / `HOST_BOUND_WORK`).
    /// A Kernel used only by `few` nodes skips eager device pipeline
    /// compilation at load time.
    pub few: BTreeSet<NodeId>,
    /// Nodes outside `few` whose estimated work fits within
    /// [`Runtime::small_budget`] and whose transitive inputs stay off the
    /// device. Callers may warm these on the ordered backend ahead of Frame 1
    /// without skipping device builds.
    pub small: BTreeSet<NodeId>,
}

/// Per-candidate sizing facts cached from the topological pass for fix-point
/// refinement once every node's domain is known.
#[derive(Clone, Copy)]
struct CandidateMeta {
    at: usize,
    elements: u64,
    work: u64,
    is_few_domain: bool,
    is_host_bound: bool,
}

impl Evaluator {
    /// The nodes predicted before execution to run on the ordered backend
    /// rather than the main device ([`OffDevice`]).
    ///
    /// - `few`: nodes whose runtime placement in `entelechy_kernel::Placer`
    ///   routes them to the ordered backend (`<= FEW_ELEMENTS` with zero
    ///   device-held inputs or `work > FEW_LONG_WORK` within
    ///   `FEW_FRESH_BYTES` / `GPU_BATCH_FRESH_BYTES`, plus pure-host
    ///   `host_outputs` producers within `HOST_BOUND_ELEMENTS` /
    ///   `HOST_BOUND_WORK`). A Kernel used only by `few` nodes needs no
    ///   eager device pipeline built at load time.
    /// - `small`: nodes outside `few` whose estimated work fits within
    ///   [`Runtime::small_budget`] and whose transitive inputs stay off the
    ///   device. Callers may warm these on the ordered backend in parallel
    ///   ahead of Frame 1 without suppressing device pipelines.
    pub fn runs_off_device(
        &mut self,
        graph: &impl AsGraph,
        runtime: &Runtime,
        externals: &BTreeMap<String, Handle>,
        overrides: &BTreeMap<String, Value>,
        context: &Context,
    ) -> OffDevice {
        let mut out = OffDevice::default();
        if !runtime.routes_few() {
            return out;
        }
        let substituted = self.with_fallbacks(graph, externals);
        let shared = match &substituted {
            Some(substituted) => Some(substituted),
            None => graph.shared(),
        };
        let graph = substituted.as_deref().unwrap_or(graph.graph());
        let Ok(order) = self.order_of(graph, shared) else {
            return out;
        };
        let nodes: BTreeMap<&NodeId, usize> = graph
            .nodes
            .iter()
            .enumerate()
            .map(|(at, node)| (&node.id, at))
            .collect();
        let host_output_nodes: BTreeSet<NodeId> = graph
            .outputs
            .iter()
            .filter(|(name, _)| self.host_outputs.contains(name))
            .filter_map(|(_, source)| match source {
                Source::Node { node, .. } => Some(node.clone()),
                Source::External(_) => None,
            })
            .collect();
        let small_budget = runtime.small_budget();
        let promote_cap = runtime.static_promote_cap();

        let estimated_node_bytes = |node_id: &NodeId,
                                    port_name: &str,
                                    domains: &BTreeMap<NodeId, Domain>|
         -> Option<u64> {
            let domain = domains.get(node_id)?;
            let &idx = nodes.get(node_id)?;
            let version = runtime.kernel(&graph.nodes[idx].kernel)?;
            let port = version
                .manifest()
                .outputs
                .iter()
                .find(|p| p.name == port_name)?;
            Some((port.ty.schema.storage_words(domain.count()) as u64).saturating_mul(4))
        };

        // Estimates total device-resident input bytes read by `node` under
        // `off_device` and `max_promote`. Returns `Some(0)` when every input
        // stays off-device or is promotable, `Some(bytes)` when every device
        // source has a known byte size, or `None` when a device source's size
        // cannot be bounded statically.
        let node_device_bytes = |node: &Node,
                                 off_device: &BTreeSet<NodeId>,
                                 domains: &BTreeMap<NodeId, Domain>,
                                 check_state_source: bool,
                                 max_promote: u64|
         -> Option<u64> {
            let mut handles: Vec<Handle> = Vec::new();
            let mut node_bytes = 0u64;
            let add_source =
                |source: &Source, handles: &mut Vec<Handle>, node_bytes: &mut u64| -> bool {
                    match source {
                        Source::Node { node: src, port } => {
                            if off_device.contains(src) {
                                return true;
                            }
                            let Some(bytes) = estimated_node_bytes(src, port, domains) else {
                                return false;
                            };
                            *node_bytes = node_bytes.saturating_add(bytes);
                            true
                        }
                        Source::External(name) => {
                            if let Some(&handle) = externals.get(name) {
                                handles.push(handle);
                            }
                            true
                        }
                    }
                };
            for binding in node.inputs.values() {
                match binding {
                    Binding::Now(source) => {
                        if !add_source(source, &mut handles, &mut node_bytes) {
                            return None;
                        }
                    }
                    Binding::Previous {
                        source, initial, ..
                    } => {
                        if let Source::Node { node: src, port } = source
                            && let Some(committed) =
                                self.ledger.committed(&(src.clone(), port.clone()))
                        {
                            handles.push(committed);
                        }
                        if !add_source(initial, &mut handles, &mut node_bytes) {
                            return None;
                        }
                        if check_state_source && !add_source(source, &mut handles, &mut node_bytes)
                        {
                            return None;
                        }
                    }
                }
            }
            let ext_bytes = runtime
                .device_inputs_bytes(handles, max_promote)
                .unwrap_or(0);
            Some(node_bytes.saturating_add(ext_bytes))
        };

        let few_accepts = |meta: CandidateMeta, device_bytes: Option<u64>| -> bool {
            let Some(bytes) = device_bytes else {
                return false;
            };
            if bytes == 0 {
                return true;
            }
            if !meta.is_few_domain {
                return false;
            }
            let max_fresh = if meta.elements >= entelechy_kernel::GPU_BATCH_MIN_ELEMENTS {
                entelechy_kernel::GPU_BATCH_FRESH_BYTES
            } else {
                entelechy_kernel::FEW_FRESH_BYTES
            };
            meta.work > entelechy_kernel::FEW_LONG_WORK && bytes <= max_fresh
        };

        let mut domains = BTreeMap::new();
        // `off_device_few` holds statically routed nodes plus `few` candidates
        // alone, so `few` stays strictly conservative about skipping device
        // pipeline builds. `off_device_any` additionally includes `small`
        // candidates so chains of small CPU/JIT nodes are warmed together.
        let mut off_device_few = BTreeSet::new();
        let mut off_device_any = BTreeSet::new();
        let mut few_candidates: Vec<CandidateMeta> = Vec::new();
        let mut small_candidates: Vec<usize> = Vec::new();

        for &at in order.iter() {
            let node = &graph.nodes[at];
            let Some(version) = runtime.kernel(&node.kernel) else {
                continue;
            };
            let planned = self.planned(
                graph, &nodes, node, &version, runtime, externals, &domains, overrides, context,
            );
            if let Some(extent) = planned.extent {
                domains.insert(node.id.clone(), extent);
            }
            if runtime.placement(&version).routed.is_some() {
                off_device_few.insert(node.id.clone());
                off_device_any.insert(node.id.clone());
                continue;
            }
            let Some(module) = version.module() else {
                continue;
            };
            let (Some(elements), Some(carried)) = (planned.elements, planned.carried) else {
                continue;
            };
            let typical = if module.typical_reads_params() {
                plan::resolved_params(graph, node, module, overrides)
                    .map(|resolved| module.typical_work_given(&resolved))
            } else {
                Some(module.typical_work())
            };
            let work = typical.map(|t| elements.saturating_mul(t).saturating_add(carried));
            let is_map_or_scan = matches!(
                module.manifest.mode,
                entelechy_ir::Mode::Map | entelechy_ir::Mode::Scan
            );
            let is_few_domain = if is_map_or_scan {
                planned
                    .runs
                    .is_some_and(|runs| runs.count() as u64 <= entelechy_kernel::FEW_ELEMENTS)
            } else {
                elements.max(carried) <= entelechy_kernel::FEW_ELEMENTS
            };
            let is_host_bound = is_map_or_scan
                && host_output_nodes.contains(&node.id)
                && elements.max(carried) <= entelechy_kernel::HOST_BOUND_ELEMENTS
                && work.is_some_and(|w| w <= entelechy_kernel::HOST_BOUND_WORK);

            if is_few_domain || is_host_bound {
                let meta = CandidateMeta {
                    at,
                    elements,
                    work: work.unwrap_or(0),
                    is_few_domain,
                    is_host_bound,
                };
                let dev_bytes =
                    node_device_bytes(node, &off_device_few, &domains, false, promote_cap);
                if few_accepts(meta, dev_bytes) {
                    off_device_few.insert(node.id.clone());
                    off_device_any.insert(node.id.clone());
                    few_candidates.push(meta);
                    continue;
                }
            }
            let Some(work) = work else {
                continue;
            };
            let cap = if is_few_domain || is_host_bound {
                promote_cap
            } else {
                0
            };
            if node_device_bytes(node, &off_device_any, &domains, false, cap) != Some(0) {
                continue;
            }
            if is_few_domain || is_host_bound || work <= small_budget {
                off_device_any.insert(node.id.clone());
                small_candidates.push(at);
            }
        }

        // Fix-point pass: drop any `few` candidate whose `<~` state source (or
        // transitively invalidated upstream input) exceeds its allowed device
        // input bytes, so device-held state readers build their device
        // pipelines ahead of time.
        loop {
            let mut changed = false;
            few_candidates.retain(|&meta| {
                let node = &graph.nodes[meta.at];
                let dev_bytes =
                    node_device_bytes(node, &off_device_few, &domains, true, promote_cap);
                if !few_accepts(meta, dev_bytes) {
                    off_device_few.remove(&node.id);
                    if meta.is_few_domain || meta.is_host_bound {
                        small_candidates.push(meta.at);
                    }
                    changed = true;
                    false
                } else {
                    true
                }
            });
            if !changed {
                break;
            }
        }
        loop {
            let mut changed = false;
            small_candidates.retain(|&at| {
                let node = &graph.nodes[at];
                let cap = if domains
                    .get(&node.id)
                    .is_some_and(|d| d.count() as u64 <= entelechy_kernel::FEW_ELEMENTS)
                    || host_output_nodes.contains(&node.id)
                {
                    promote_cap
                } else {
                    0
                };
                if node_device_bytes(node, &off_device_any, &domains, true, cap) != Some(0) {
                    off_device_any.remove(&node.id);
                    changed = true;
                    false
                } else {
                    true
                }
            });
            if !changed {
                break;
            }
        }

        out.few = few_candidates
            .into_iter()
            .map(|meta| graph.nodes[meta.at].id.clone())
            .collect();
        out.small = small_candidates
            .into_iter()
            .map(|at| graph.nodes[at].id.clone())
            .collect();
        out
    }

    /// The nodes the runtime will give its ordered backend however the
    /// graph is placed, as far as is known before anything runs: each runs
    /// over [`entelechy_kernel::FEW_ELEMENTS`] or fewer elements, and what
    /// it reads now or through `<~` state is off the device (or within the
    /// long-work fresh-bytes cap). None where the runtime keeps every run
    /// on its main backend. A Kernel only these run needs nothing built on
    /// the main backend's device.
    pub fn runs_few(
        &mut self,
        graph: &impl AsGraph,
        runtime: &Runtime,
        externals: &BTreeMap<String, Handle>,
        overrides: &BTreeMap<String, Value>,
        context: &Context,
    ) -> BTreeSet<NodeId> {
        self.runs_off_device(graph, runtime, externals, overrides, context)
            .few
    }
}
