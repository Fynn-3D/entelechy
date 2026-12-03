//! Pre-execution prediction of nodes that execute on the ordered (CPU/JIT)
//! backend rather than the main device, so unused device pipelines can be
//! skipped at load time and small CPU chains warmed ahead of Frame 1.

use super::*;

/// Nodes predicted before execution to execute on the ordered backend rather
/// than the main device ([`Evaluator::runs_off_device`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OffDevice {
    /// `Map`/`Scan` nodes over [`entelechy_kernel::FEW_ELEMENTS`] or fewer
    /// elements whose transitive inputs stay off the device. A Kernel used
    /// only by `few` nodes skips device pipeline compilation at load time.
    pub few: BTreeSet<NodeId>,
    /// Nodes outside `few` whose estimated work fits within
    /// [`Runtime::small_budget`] (or `<= FEW_ELEMENTS` for reductions,
    /// prefixes, and scatters) and whose transitive inputs stay off the
    /// device. Callers may warm these on the ordered backend ahead of Frame 1
    /// without skipping device builds.
    pub small: BTreeSet<NodeId>,
}

impl Evaluator {
    /// The nodes predicted before execution to run on the ordered backend
    /// rather than the main device ([`OffDevice`]).
    ///
    /// - `few`: `Map`/`Scan` nodes over [`entelechy_kernel::FEW_ELEMENTS`] or
    ///   fewer elements that read nothing living on the device (neither a
    ///   device node, nor a device-only external input, nor a `<~` state edge
    ///   fed by a device node or device-only Field). A Kernel used only by
    ///   `few` nodes needs no device pipeline built at load time.
    /// - `small`: nodes outside `few` whose estimated work fits within
    ///   [`Runtime::small_budget`] (or `<= FEW_ELEMENTS` for reductions,
    ///   prefixes, and scatters) and whose transitive inputs stay off the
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
        let small_budget = runtime.small_budget();
        let promote_cap = runtime.static_promote_cap();
        let node_reads_device = |node: &Node,
                                 off_device: &BTreeSet<NodeId>,
                                 check_state_source: bool,
                                 max_promote: u64|
         -> bool {
            let mut handles: Vec<Handle> = Vec::new();
            let source_on_device = |source: &Source, handles: &mut Vec<Handle>| -> bool {
                match source {
                    Source::Node { node, .. } => !off_device.contains(node),
                    Source::External(name) => {
                        if let Some(&handle) = externals.get(name) {
                            handles.push(handle);
                        }
                        false
                    }
                }
            };
            for binding in node.inputs.values() {
                match binding {
                    Binding::Now(source) => {
                        if source_on_device(source, &mut handles) {
                            return true;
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
                        if source_on_device(initial, &mut handles)
                            || (check_state_source && source_on_device(source, &mut handles))
                        {
                            return true;
                        }
                    }
                }
            }
            runtime.device_inputs_bytes(handles, max_promote).is_some()
        };

        let mut domains = BTreeMap::new();
        // `off_device_few` holds statically routed nodes plus `few` candidates
        // alone, so `few` stays strictly conservative about skipping device
        // pipeline builds. `off_device_any` additionally includes `small`
        // candidates so chains of small CPU/JIT nodes are warmed together.
        let mut off_device_few = BTreeSet::new();
        let mut off_device_any = BTreeSet::new();
        let mut few_candidates: Vec<usize> = Vec::new();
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
            // A reduction, a prefix and a scatter run over more than their
            // output says: only a map's and a scan's runs skip device builds.
            let counted = matches!(
                module.manifest.mode,
                entelechy_ir::Mode::Map | entelechy_ir::Mode::Scan
            );
            if counted
                && planned
                    .runs
                    .is_some_and(|runs| runs.count() as u64 <= entelechy_kernel::FEW_ELEMENTS)
                && !node_reads_device(node, &off_device_few, false, promote_cap)
            {
                off_device_few.insert(node.id.clone());
                off_device_any.insert(node.id.clone());
                few_candidates.push(at);
                continue;
            }
            let (Some(elements), Some(carried)) = (planned.elements, planned.carried) else {
                continue;
            };
            let is_few_domain = elements.max(carried) <= entelechy_kernel::FEW_ELEMENTS;
            let cap = if is_few_domain { promote_cap } else { 0 };
            if node_reads_device(node, &off_device_any, false, cap) {
                continue;
            }
            let typical = if module.typical_reads_params() {
                let Some(resolved) = plan::resolved_params(graph, node, module, overrides) else {
                    continue;
                };
                module.typical_work_given(&resolved)
            } else {
                module.typical_work()
            };
            let work = elements.saturating_mul(typical).saturating_add(carried);
            if is_few_domain || work <= small_budget {
                off_device_any.insert(node.id.clone());
                small_candidates.push(at);
            }
        }

        // Fix-point pass: drop any `few` candidate whose `<~` state source (or
        // transitively invalidated upstream input) lives on the device, so
        // device-held state readers build their device pipelines ahead of time.
        loop {
            let mut changed = false;
            few_candidates.retain(|&at| {
                let node = &graph.nodes[at];
                if node_reads_device(node, &off_device_few, true, promote_cap) {
                    off_device_few.remove(&node.id);
                    small_candidates.push(at);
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
                {
                    promote_cap
                } else {
                    0
                };
                if node_reads_device(node, &off_device_any, true, cap) {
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
            .map(|at| graph.nodes[at].id.clone())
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
    /// it reads now or through `<~` state is off the device. None where the
    /// runtime keeps every run on its main backend. A Kernel only these run
    /// needs nothing built on the main backend's device.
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
