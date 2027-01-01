//! Background Kernel preparation, turn-based page pipeline pre-warming, and
//! GPU compute-gating analysis.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use entelechy_graph::Graph;
use entelechy_kernel::{Handle, KernelId, Value};

use super::{Backing, Session};

/// How long a sync prepares Kernels where no thread can start, at least
/// one each.
pub(crate) const TURN: std::time::Duration = std::time::Duration::from_millis(12);
/// How many Kernels at most warm their device pipelines concurrently ahead
/// of [`Session::finish_turn`] in a page, feeding the browser's multi-threaded
/// shader compiler pool while capping concurrent heavy shaders at
/// [`MAX_HEAVY_IN_FLIGHT`].
const WARM_AHEAD: usize = 8;
/// Maximum heavy shaders permitted in flight concurrently in a browser page.
/// With literal-selector specialization and WGSL multi-call outlining keeping
/// individual heavy shaders bounded, three concurrent heavy builds saturate
/// browser DXC/Metal compiler workers while staying clear of Dawn watchdogs.
const MAX_HEAVY_IN_FLIGHT: usize = 3;

/// Estimated shader compile weight for LPT (longest-processing-time-first)
/// ordering in page turn queues.
///
/// Large shaders (`total > 1_200`) have multi-call fanout capped by WGSL
/// outlining, so emitted IR size (`total`) tracks GPU driver compile time
/// monotonically. Compact shaders (`total <= 1_200`, such as procedural
/// noise/FBM kernels) often inline helpers directly in DXC, so their flattened
/// call-graph size (`total.max(flat)`) better predicts compile time.
fn shader_compile_weight(version: &entelechy_kernel::KernelVersion) -> u64 {
    version.module().map_or(0, |m| {
        let total = entelechy_ir::sizes(m).total() as u64;
        if total > 1_200 {
            total
        } else {
            total.max(entelechy_ir::flattened_instructions(m))
        }
    })
}

/// Whether `version` is genuinely heavy to compile on a GPU driver: measured
/// by actual emitted IR size (`sizes(m).total() > 1_200`), since WGSL
/// multi-call outlining bounds call-graph expansion for compact shaders.
fn is_heavy_shader(version: &entelechy_kernel::KernelVersion) -> bool {
    version
        .module()
        .is_some_and(|m| entelechy_ir::sizes(m).total() > 1_200)
}

/// Orders turn-based pipeline compilation for work-stealing LPT backfill:
///
/// 1. Both heavy and light shaders are sorted longest-first (`H_0 >= H_1 >= ...`,
///    `L_0 >= L_1 >= ...`).
/// 2. The opening wave of `k = min(heavy.len(), MAX_HEAVY_IN_FLIGHT)` heaviest
///    shaders is placed in ascending order `[H_{k-1}, ..., H_0]` at the front,
///    followed by the `WARM_AHEAD - k` heaviest light shaders so all `k` heavy
///    shaders (including the single heaviest `H_0`) and the slowest light
///    shaders launch immediately at `t = 0`, while [`Session::finish_turn`]
///    wakes up on the shortest of the wave (`H_{k-1}`) and immediately
///    backfills `H_k` onto the freed compiler thread instead of idling behind
///    `H_0`.
/// 3. Remaining heavy shaders sit at the backfill horizon (`WARM_AHEAD`) in
///    LPT order, followed by remaining light shaders.
fn interleave_heavy_and_light(
    versions: Vec<Arc<entelechy_kernel::KernelVersion>>,
) -> Vec<Arc<entelechy_kernel::KernelVersion>> {
    let mut heavy = Vec::new();
    let mut light = Vec::new();
    for version in versions {
        if is_heavy_shader(&version) {
            heavy.push(version);
        } else {
            light.push(version);
        }
    }
    heavy.sort_by_key(|a| std::cmp::Reverse(shader_compile_weight(a)));
    light.sort_by_key(|a| std::cmp::Reverse(shader_compile_weight(a)));
    if heavy.is_empty() {
        return light;
    }
    let mut out = Vec::with_capacity(heavy.len() + light.len());
    let mut heavy_iter = heavy.into_iter();
    let mut wave: Vec<_> = heavy_iter.by_ref().take(MAX_HEAVY_IN_FLIGHT).collect();
    wave.reverse();
    let wave_len = wave.len();
    out.extend(wave);
    let opening_lights = WARM_AHEAD.saturating_sub(wave_len);
    let mut light_iter = light.into_iter();
    out.extend(light_iter.by_ref().take(opening_lights));
    out.extend(heavy_iter);
    out.extend(light_iter);
    out
}

impl Session {
    pub(super) fn finish_used(&mut self) {
        if self.runtime.prepares_in_turns() && self.runtime.prepare_queued() > 0 {
            return;
        }
        let Some(shared) = self.world.backing.shared_graph().cloned() else {
            self.finish_used_key = None;
            return;
        };
        let mut warm_context = self.last_context;
        if warm_context.window[0] <= 0.0 || warm_context.window[1] <= 0.0 {
            warm_context.window = [1280.0, 720.0];
            if warm_context.scale <= 0.0 {
                warm_context.scale = 1.0;
            }
        }
        let revision = self.runtime.revision();
        let routes_few = self.runtime.routes_few();
        let small_budget = self.runtime.small_budget();
        let prepares_in_turns = self.runtime.prepares_in_turns();
        let fusion = self.world.evaluator.fusion();
        let window_bits = [
            warm_context.window[0].to_bits(),
            warm_context.window[1].to_bits(),
        ];
        let scale_bits = warm_context.scale.to_bits();
        let in_flight_before = self.in_flight_finishes.load(Ordering::Acquire) > 0;
        let handles = self.world.backing.handles();
        let params = self.world.backing.params();
        if !in_flight_before
            && self.finish_used_key.as_ref().is_some_and(|cached| {
                !cached.in_flight
                    && Arc::ptr_eq(&cached.graph, &shared)
                    && cached.revision == revision
                    && cached.routes_few == routes_few
                    && cached.small_budget == small_budget
                    && cached.prepares_in_turns == prepares_in_turns
                    && cached.fusion == fusion
                    && cached.shown_while_building == self.shown_while_building
                    && cached.window == window_bits
                    && cached.scale == scale_bits
                    && cached.pins == self.pins
                    && cached.handles == *handles
                    && cached.params == *params
            })
        {
            return;
        }
        self.repin();
        let handles = self.world.backing.handles();
        let params = self.world.backing.params();
        let output_seeds = shared
            .outputs
            .iter()
            .filter_map(|(_, source)| match source {
                entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
                entelechy_graph::Source::External(_) => None,
            });
        let fallback_seeds = shared
            .fallbacks
            .iter()
            .filter(|(name, _)| !handles.contains_key(name))
            .filter_map(|(_, source)| match source {
                entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
                entelechy_graph::Source::External(_) => None,
            });
        let reached = shared.read_through(
            self.pins
                .iter()
                .cloned()
                .chain(output_seeds)
                .chain(fallback_seeds),
        );
        let off = self.world.evaluator.runs_off_device(
            &shared,
            &self.runtime,
            handles,
            params,
            &warm_context,
        );
        let planned = self.world.evaluator.plan_ahead(
            &shared,
            &mut self.runtime,
            handles,
            params,
            &warm_context,
        );
        let graph: &Graph = &shared;
        // Per reached executing Kernel: `(version, raw_kernel_ids, needs_main, needs_ordered)`.
        // - Pre-fusing ahead of finishing lets us warm only the executing fused
        //   Kernels and skip raw producers that fusion absorbs.
        // - `few`-only Kernels need only `ordered` (skipping device pipelines).
        // - `small`-budget Kernels keep their device pipeline if needed while
        //   also warming `ordered` in parallel ahead of Frame 1.
        let mut order_ids: Vec<entelechy_ir::KernelId> = Vec::new();
        let mut wanted: BTreeMap<
            entelechy_ir::KernelId,
            (
                Arc<entelechy_kernel::KernelVersion>,
                Vec<entelechy_ir::KernelId>,
                bool,
                bool,
            ),
        > = BTreeMap::new();
        if let Some(groups) = planned {
            for group in groups {
                let is_reached = reached.contains(&group.node)
                    || group.absorbed.iter().any(|id| reached.contains(id));
                if !is_reached {
                    continue;
                }
                let in_few = off.few.contains(&group.node)
                    && group.absorbed.iter().all(|id| off.few.contains(id));
                let in_small = off.small.contains(&group.node);
                let id = group.version.id().clone();
                let entry = wanted.entry(id.clone()).or_insert_with(|| {
                    order_ids.push(id);
                    (group.version, Vec::new(), false, false)
                });
                entry.1.push(group.kernel);
                entry.2 |= !in_few;
                entry.3 |= in_few || in_small;
            }
        } else {
            for node in &graph.nodes {
                if !reached.contains(&node.id) {
                    continue;
                }
                let Some(version) = self.runtime.kernel(&node.kernel) else {
                    continue;
                };
                let in_few = off.few.contains(&node.id);
                let in_small = off.small.contains(&node.id);
                let id = version.id().clone();
                let entry = wanted.entry(id.clone()).or_insert_with(|| {
                    order_ids.push(id);
                    (version, Vec::new(), false, false)
                });
                entry.1.push(node.kernel.clone());
                entry.2 |= !in_few;
                entry.3 |= in_few || in_small;
            }
        }
        let preparer = self.runtime.preparer();
        let mut now = BTreeMap::new();
        let mut now_ordered = BTreeMap::new();
        let mut first = Vec::new();
        let mut first_ordered = Vec::new();
        for id in &order_ids {
            let (version, _, needs_main, needs_ordered) = &wanted[id];
            let generation = version.generation();
            if *needs_main
                && now.insert(id.clone(), generation).is_none()
                && self.used.get(id) != Some(&generation)
            {
                first.push(Arc::clone(version));
            }
            if *needs_ordered
                && routes_few
                && now_ordered.insert(id.clone(), generation).is_none()
                && self.used_ordered.get(id) != Some(&generation)
            {
                first_ordered.push(Arc::clone(version));
            }
        }
        if prepares_in_turns {
            if !first.is_empty() {
                let first = interleave_heavy_and_light(first);
                preparer.expect(first.iter().map(|version| version.id()));
                self.finishing.extend(first);
                self.warm_finishing(&preparer);
            }
            if !first_ordered.is_empty() {
                self.finishing_ordered.extend(first_ordered);
            }
            self.used = now;
            self.used_ordered = now_ordered;
            self.finish_used_key = Some(FinishUsedKey {
                graph: shared,
                revision,
                routes_few,
                small_budget,
                prepares_in_turns,
                fusion,
                shown_while_building: self.shown_while_building,
                in_flight: in_flight_before,
                window: window_bits,
                scale: scale_bits,
                pins: self.pins.clone(),
                handles: self.world.backing.handles().clone(),
                params: self.world.backing.params().clone(),
            });
            return;
        }
        let mut shown = if self.shown_while_building {
            match &self.world.backing {
                #[cfg(feature = "documents")]
                Backing::Documents(docs) => shown_kernels(
                    graph,
                    docs.scene
                        .files()
                        .presented
                        .iter()
                        .map(|p| (p.output.as_str(), p.device.as_str())),
                ),
                Backing::Bundled(b) => shown_kernels(
                    graph,
                    b.presented
                        .iter()
                        .map(|(out, dev)| (out.as_str(), dev.as_str())),
                ),
            }
        } else {
            BTreeSet::new()
        };
        if !shown.is_empty() {
            for (id, (_, raw_ids, _, _)) in &wanted {
                if raw_ids.iter().any(|raw| shown.contains(raw)) {
                    shown.insert(id.clone());
                }
            }
        }
        let (later, now_first): (Vec<_>, Vec<_>) = first
            .into_iter()
            .partition(|version| shown.contains(version.id()));
        if !now_first.is_empty() {
            preparer.expect(now_first.iter().map(|version| version.id()));
        }
        if !now_first.is_empty() || !first_ordered.is_empty() {
            let mut work = Vec::with_capacity(now_first.len() + first_ordered.len());
            work.extend(now_first.into_iter().map(FinishWork::Main));
            work.extend(first_ordered.into_iter().map(FinishWork::Ordered));
            finish_each(&work, |item| match item {
                FinishWork::Main(version) => preparer.finish(version),
                FinishWork::Ordered(version) => preparer.finish_ordered(version),
            });
        }
        let handed_now: Vec<_> = later.iter().map(|version| version.id().clone()).collect();
        let mut spawned_now = false;
        if !later.is_empty() {
            preparer.expect(later.iter().map(|version| version.id()));
            let guard = InFlightGuard::new(Arc::clone(&self.in_flight_finishes));
            let started = std::thread::Builder::new()
                .name("entelechy-finish".into())
                .spawn(move || {
                    let _guard = guard;
                    finish_each(&later, |version| preparer.finish(version));
                });
            if started.is_ok() {
                self.handed.extend(handed_now);
                spawned_now = true;
            }
        }
        self.runtime
            .set_shown_while_building(shown.intersection(&self.handed).cloned().collect());
        self.used = now;
        self.used_ordered = now_ordered;
        self.finish_used_key = Some(FinishUsedKey {
            graph: shared,
            revision,
            routes_few,
            small_budget,
            prepares_in_turns,
            fusion,
            shown_while_building: self.shown_while_building,
            in_flight: in_flight_before || spawned_now,
            window: window_bits,
            scale: scale_bits,
            pins: self.pins.clone(),
            handles: self.world.backing.handles().clone(),
            params: self.world.backing.params().clone(),
        });
    }

    fn warm_finishing(&mut self, preparer: &entelechy_kernel::Preparer) {
        let mut heavy_in_flight = self
            .finishing
            .iter()
            .take(self.warmed)
            .filter(|version| is_heavy_shader(version))
            .count();
        let target = self.finishing.len().min(WARM_AHEAD);
        while self.warmed < target {
            let next = &self.finishing[self.warmed];
            let next_heavy = is_heavy_shader(next);
            if next_heavy && heavy_in_flight >= MAX_HEAVY_IN_FLIGHT {
                break;
            }
            preparer.warm(next);
            if next_heavy {
                heavy_in_flight += 1;
            }
            self.warmed += 1;
        }
    }

    pub(super) fn finish_turn(&mut self) {
        if self.finishing.is_empty() && self.finishing_ordered.is_empty() {
            self.warmed = 0;
            return;
        }
        let preparer = self.runtime.preparer();
        self.warm_finishing(&preparer);
        let began = entelechy_kernel::clock::now();
        let mut did_work = false;
        while let Some(version) = self.finishing.pop_front() {
            did_work = true;
            self.warmed = self.warmed.saturating_sub(1);
            preparer.finish(&version);
            self.warm_finishing(&preparer);
            if self.finishing.is_empty() || entelechy_kernel::clock::since(began) >= TURN {
                break;
            }
        }
        if self.finishing.is_empty() {
            self.warmed = 0;
            while !did_work || entelechy_kernel::clock::since(began) < TURN {
                let Some(version) = self.finishing_ordered.pop_front() else {
                    break;
                };
                preparer.finish_ordered(&version);
                did_work = true;
            }
        }
    }

    pub(super) fn finish_all_turns(&mut self) {
        if self.finishing.is_empty() && self.finishing_ordered.is_empty() {
            self.warmed = 0;
            return;
        }
        let preparer = self.runtime.preparer();
        self.warm_finishing(&preparer);
        while let Some(version) = self.finishing.pop_front() {
            self.warmed = self.warmed.saturating_sub(1);
            preparer.finish(&version);
            self.warm_finishing(&preparer);
        }
        self.warmed = 0;
        while let Some(version) = self.finishing_ordered.pop_front() {
            preparer.finish_ordered(&version);
        }
    }

    /// Whether the loaded scene requires a real compute GPU (`wgpu`) to run
    /// interactively without locking up a single-threaded browser main thread:
    /// true for 3D worlds using `Volume` fields, `Group` workgroups, hardware
    /// ray tracing (`native.trace`), heavy parallel shaders over large domains,
    /// or large multi-pass hardware rasterization.
    pub fn needs_compute_gpu(&self) -> bool {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(_) => {}
            Backing::Bundled(b) if b.graph.is_none() || self.pins.is_empty() => {
                return b.needs_compute_gpu;
            }
            Backing::Bundled(_) => {}
        }
        let Some(graph) = self.graph() else {
            return false;
        };
        let handles = self.world.backing.handles();
        let overrides = self.world.backing.params();
        graph_needs_compute_gpu(
            graph,
            &self.pins,
            handles,
            self.runtime.host(),
            overrides,
            |id| self.runtime.kernel(id).map(GateKernel::Version),
        )
    }

    /// Shows what only shows from the processor while the device's
    /// compiler builds it.
    pub fn show_while_building(&mut self, on: bool) {
        self.shown_while_building = on;
    }

    /// Prepares replacements of Kernels and fused groups on a worker
    /// thread.
    pub fn set_background(&mut self, enabled: bool) {
        self.runtime.set_background(enabled);
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.inputs.set_background(enabled);
        }
    }

    /// Whether replacements prepare on a worker thread.
    pub fn background(&self) -> bool {
        self.runtime.background()
    }

    /// Prepares Kernels a few each sync instead of on workers, as where no
    /// thread can start (a page).
    pub fn prepare_in_turns(&mut self) {
        self.runtime.prepare_in_turns();
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.inputs.set_background(true);
        }
    }

    /// One wait for a preparation to finish.
    pub fn wait_a_turn(&mut self) {
        if self.runtime.prepares_in_turns() {
            self.runtime.prepare_turn(usize::MAX);
            self.finish_all_turns();
        } else {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// What preparing the scene's Kernels is doing, readable from any
    /// thread while a sync prepares them ([`entelechy_kernel::Progress`]).
    pub fn progress(&self) -> entelechy_kernel::Progress {
        self.runtime.progress()
    }

    /// The Kernels still waiting their turn to prepare or finish where no
    /// thread can start, and one more while what they prepare for has yet
    /// to land; zero elsewhere.
    pub fn preparing_left(&self) -> usize {
        let waiting = match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => docs.scene.waiting() || docs.kernels.preparing(),
            Backing::Bundled(b) => b.pending.is_some(),
        };
        let landing = self.runtime.prepares_in_turns() && waiting;
        self.runtime.prepare_queued()
            + self.finishing.len()
            + self.finishing_ordered.len()
            + usize::from(landing)
    }

    /// Whether the scene last read waits for its Kernels before it
    /// replaces the running one.
    pub fn scene_waiting(&self) -> bool {
        !self.finishing.is_empty()
            || !self.finishing_ordered.is_empty()
            || match &self.world.backing {
                #[cfg(feature = "documents")]
                Backing::Documents(docs) => docs.scene.waiting() || docs.kernels.preparing(),
                Backing::Bundled(b) => b.pending.is_some(),
            }
    }
}

pub(crate) struct FinishUsedKey {
    graph: Arc<Graph>,
    revision: u64,
    routes_few: bool,
    small_budget: u64,
    prepares_in_turns: bool,
    fusion: bool,
    shown_while_building: bool,
    in_flight: bool,
    window: [u32; 2],
    scale: u32,
    pins: Vec<entelechy_graph::NodeId>,
    handles: BTreeMap<String, Handle>,
    params: BTreeMap<String, Value>,
}

enum FinishWork {
    Main(Arc<entelechy_kernel::KernelVersion>),
    Ordered(Arc<entelechy_kernel::KernelVersion>),
}

struct InFlightGuard(Arc<AtomicUsize>);

impl InFlightGuard {
    fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn finish_each<T: Sync>(items: &[T], f: impl Fn(&T) + Sync) {
    #[cfg(feature = "documents")]
    {
        entelechy_documents::spread::map(items, f);
    }
    #[cfg(not(feature = "documents"))]
    for item in items {
        f(item);
    }
}

fn shown_kernels<'a>(
    graph: &Graph,
    devices: impl Iterator<Item = (&'a str, &'a str)>,
) -> BTreeSet<KernelId> {
    let mut presented: BTreeSet<String> = graph
        .outputs
        .iter()
        .take(1)
        .map(|(name, _)| name.clone())
        .collect();
    presented.extend(
        devices
            .filter(|(_, device)| crate::devices::every_frame(device))
            .map(|(output, _)| output.to_owned()),
    );
    let shown = graph.shown_only(&presented);
    let mut kernels: BTreeMap<&KernelId, bool> = BTreeMap::new();
    for node in &graph.nodes {
        *kernels.entry(&node.kernel).or_insert(true) &= shown.contains(&node.id);
    }
    kernels
        .into_iter()
        .filter(|(_, only)| *only)
        .map(|(id, _)| id.clone())
        .collect()
}

/// Kernel reference seen by [`graph_needs_compute_gpu`]: either a published
/// runtime [`entelechy_kernel::KernelVersion`] or a pre-publish bundled module
/// / native op.
pub(crate) enum GateKernel<'a> {
    Native(entelechy_kernel::NativeOp),
    Borrowed(&'a entelechy_ir::Validated),
    Version(Arc<entelechy_kernel::KernelVersion>),
}

impl GateKernel<'_> {
    fn native(&self) -> Option<entelechy_kernel::NativeOp> {
        match self {
            Self::Native(op) => Some(*op),
            Self::Borrowed(_) => None,
            Self::Version(v) => v.native(),
        }
    }

    fn module(&self) -> Option<&entelechy_ir::Validated> {
        match self {
            Self::Native(_) => None,
            Self::Borrowed(m) => Some(m),
            Self::Version(v) => v.module(),
        }
    }
}

/// Conservative reference viewport (`960 x 540`) used when estimating the
/// domain of `window()`-sized shaders before a window opens.
const GATE_REF_WINDOW: [f32; 2] = [960.0, 540.0];
const GATE_FALLBACK_GRID_ELEMENTS: u64 = 960 * 540;
const GATE_FALLBACK_ROWS_ELEMENTS: u64 = 4_096;
/// Summed per-element work threshold across distinct large-domain parallel
/// kernels before classifying a multi-pass scene as requiring a compute GPU.
const GATE_SUM_TYPICAL_LIMIT: u64 = 20_000;
/// Summed total element-operations across those same large-domain parallel
/// kernels, preventing small serial/control kernels from triggering the gate.
const GATE_SUM_PARALLEL_WORK_LIMIT: u64 = 64_000_000;
/// Single-kernel per-element work threshold for large-domain parallel shaders.
const GATE_SINGLE_TYPICAL_LIMIT: u64 = 6_000;

struct GateEnv<'a> {
    graph: &'a Graph,
    domains: BTreeMap<entelechy_graph::NodeId, entelechy_abi::Domain>,
    handles: &'a BTreeMap<String, Handle>,
    host: &'a entelechy_kernel::Host,
    overrides: &'a BTreeMap<String, Value>,
}

impl GateEnv<'_> {
    fn source_domain(
        &self,
        source: &entelechy_graph::Source,
        depth: usize,
    ) -> Option<entelechy_abi::Domain> {
        if depth > 16 {
            return None;
        }
        match source {
            entelechy_graph::Source::Node { node, .. } => self.domains.get(node).copied(),
            entelechy_graph::Source::External(name) => {
                if let Some(&handle) = self.handles.get(name) {
                    self.host.domain(handle).ok()
                } else if let Some((_, fb)) = self.graph.fallbacks.iter().find(|(n, _)| n == name) {
                    self.source_domain(fb, depth + 1)
                } else {
                    None
                }
            }
        }
    }

    fn binding_domain(&self, binding: &entelechy_graph::Binding) -> Option<entelechy_abi::Domain> {
        match binding {
            entelechy_graph::Binding::Now(source) => self.source_domain(source, 0),
            entelechy_graph::Binding::Previous {
                initial, source, ..
            } => self
                .source_domain(initial, 0)
                .or_else(|| self.source_domain(source, 0)),
        }
    }

    fn resolve_spec(
        &self,
        spec: &entelechy_graph::DomainSpec,
        node: &entelechy_graph::Node,
        manifest: Option<&entelechy_ir::Manifest>,
    ) -> Option<entelechy_abi::Domain> {
        match spec {
            entelechy_graph::DomainSpec::Literal(domain) => Some(*domain),
            entelechy_graph::DomainSpec::Expr(expr) => {
                let port = |name: &str| node.inputs.get(name).and_then(|b| self.binding_domain(b));
                let graph_param = |name: &str| {
                    self.overrides.get(name).cloned().or_else(|| {
                        self.graph
                            .params
                            .iter()
                            .find(|p| p.name == name)
                            .map(|p| p.default.clone())
                    })
                };
                let param = |name: &str| match node.params.get(name) {
                    Some(entelechy_graph::ParamValue::Literal(v)) => Some(v.clone()),
                    Some(entelechy_graph::ParamValue::Graph(g)) => graph_param(g),
                    None => graph_param(name).or_else(|| {
                        manifest.and_then(|m| {
                            m.params
                                .iter()
                                .find(|p| p.name == name)
                                .map(|p| p.default.clone())
                        })
                    }),
                };
                let context = |name: &str| match name {
                    "window" => Some(Value::Vec2(GATE_REF_WINDOW)),
                    "scale" => Some(Value::Float(1.0)),
                    _ => None,
                };
                let element = |_: &str, _: u32| None;
                if let Ok(resolved) = expr.resolve(&port, &param, &context, &element) {
                    return Some(resolved);
                }
                // Fall back to the static upper clamp of an indirect rows expression
                // when the runtime `value(...)` count is unknown before Frame 1.
                expr.indirect_rows_spec()
                    .and_then(|indirect| indirect.max_expr)
                    .and_then(|max_expr| max_expr.resolve(&port, &param, &context, &element).ok())
            }
        }
    }
}

fn gate_fallback_elements(shape: Option<entelechy_abi::Shape>) -> u64 {
    match shape {
        Some(entelechy_abi::Shape::Grid) => GATE_FALLBACK_GRID_ELEMENTS,
        Some(entelechy_abi::Shape::Rows) => GATE_FALLBACK_ROWS_ELEMENTS,
        Some(entelechy_abi::Shape::Volume) => 64 * 64 * 64,
        None => 1,
    }
}

/// Single-owner compute-GPU gate shared by live document sessions and bundled
/// `.entc` sessions: classifies whether the reached subgraph needs a compute
/// GPU (`wgpu`) based on hardware ray tracing, `Volume` fields, `Group`
/// workgroups, large multi-pass native rasterization, or heavy parallel shader
/// work scaled by each node's resolved domain extent.
pub(crate) fn graph_needs_compute_gpu<'a>(
    graph: &Graph,
    pins: &[entelechy_graph::NodeId],
    handles: &BTreeMap<String, Handle>,
    host: &entelechy_kernel::Host,
    overrides: &BTreeMap<String, Value>,
    resolve: impl Fn(&KernelId) -> Option<GateKernel<'a>>,
) -> bool {
    let output_seeds = graph.outputs.iter().filter_map(|(_, source)| match source {
        entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
        entelechy_graph::Source::External(_) => None,
    });
    let fallback_seeds = graph
        .fallbacks
        .iter()
        .filter(|(name, _)| !handles.contains_key(name))
        .filter_map(|(_, source)| match source {
            entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
            entelechy_graph::Source::External(_) => None,
        });
    let reached = graph.read_through(
        pins.iter()
            .cloned()
            .chain(output_seeds)
            .chain(fallback_seeds),
    );
    let order = graph
        .order()
        .unwrap_or_else(|_| (0..graph.nodes.len()).collect());

    let mut env = GateEnv {
        graph,
        domains: BTreeMap::new(),
        handles,
        host,
        overrides,
    };
    let mut parallel_kernels: BTreeMap<KernelId, (u64, u64)> = BTreeMap::new();
    let mut has_native_raster = false;
    let mut has_non_map = false;

    for at in order {
        let node = &graph.nodes[at];
        if !reached.contains(&node.id) {
            continue;
        }
        let Some(kernel) = resolve(&node.kernel) else {
            continue;
        };
        if let Some(op) = kernel.native() {
            if matches!(
                op,
                entelechy_kernel::NativeOp::Trace | entelechy_kernel::NativeOp::TraceInstances
            ) {
                return true;
            }
            has_native_raster = true;
            let native_domain = node
                .domain
                .as_ref()
                .and_then(|spec| env.resolve_spec(spec, node, None))
                .or_else(|| {
                    ["canvas", "surface"]
                        .into_iter()
                        .find_map(|port| node.inputs.get(port))
                        .and_then(|b| env.binding_domain(b))
                });
            if let Some(d) = native_domain {
                env.domains.insert(node.id.clone(), d);
            }
            continue;
        }
        let Some(module) = kernel.module() else {
            continue;
        };
        let manifest = &module.manifest;
        if matches!(manifest.mode, entelechy_ir::Mode::Group { .. }) {
            return true;
        }
        if !matches!(
            manifest.mode,
            entelechy_ir::Mode::Map | entelechy_ir::Mode::Scan
        ) {
            has_non_map = true;
        }
        if manifest
            .inputs
            .iter()
            .chain(&manifest.outputs)
            .any(|port| port.shape() == entelechy_abi::Shape::Volume)
        {
            return true;
        }

        let first_input_domain = manifest
            .inputs
            .first()
            .and_then(|p| node.inputs.get(&p.name))
            .or_else(|| node.inputs.values().next())
            .and_then(|b| env.binding_domain(b));

        let output_domain = match manifest.mode {
            entelechy_ir::Mode::Reduce => Some(entelechy_abi::Domain::Rows(1)),
            entelechy_ir::Mode::Scatter { base, .. } => node
                .domain
                .as_ref()
                .and_then(|spec| env.resolve_spec(spec, node, Some(manifest)))
                .or_else(|| {
                    manifest
                        .inputs
                        .get(base as usize)
                        .and_then(|p| node.inputs.get(&p.name))
                        .and_then(|b| env.binding_domain(b))
                }),
            _ => node
                .domain
                .as_ref()
                .and_then(|spec| env.resolve_spec(spec, node, Some(manifest)))
                .or(first_input_domain),
        };
        if let Some(d) = output_domain {
            env.domains.insert(node.id.clone(), d);
        }

        let run_elements = match manifest.mode {
            entelechy_ir::Mode::Reduce | entelechy_ir::Mode::Scatter { .. } => first_input_domain
                .map(|d| d.count() as u64)
                .unwrap_or_else(|| {
                    gate_fallback_elements(manifest.inputs.first().map(|p| p.shape()))
                }),
            _ => output_domain.map(|d| d.count() as u64).unwrap_or_else(|| {
                gate_fallback_elements(
                    manifest
                        .outputs
                        .first()
                        .or_else(|| manifest.inputs.first())
                        .map(|p| p.shape()),
                )
            }),
        };

        let typ = module.typical_work();
        let node_work = run_elements.saturating_mul(typ);
        if run_elements > entelechy_kernel::FEW_ELEMENTS
            && typ > GATE_SINGLE_TYPICAL_LIMIT
            && node_work > entelechy_kernel::HOST_BOUND_WORK
        {
            return true;
        }
        let entry = parallel_kernels
            .entry(manifest.id.clone())
            .or_insert((typ, 0u64));
        entry.1 = entry.1.max(run_elements);
    }

    let mut sum_typical = 0u64;
    let mut sum_parallel_work = 0u64;
    for (typ, max_elements) in parallel_kernels.values().copied() {
        let work = max_elements.saturating_mul(typ);
        if max_elements > entelechy_kernel::FEW_ELEMENTS && work > entelechy_kernel::DEFAULT_SMALL {
            sum_typical = sum_typical.saturating_add(typ);
            sum_parallel_work = sum_parallel_work.saturating_add(work);
        }
    }
    (sum_typical > GATE_SUM_TYPICAL_LIMIT && sum_parallel_work > GATE_SUM_PARALLEL_WORK_LIMIT)
        || (has_native_raster && (reached.len() > 24 || has_non_map))
}
