//! Frame evaluation, device clocking, async settling, pinning, and output feeding.

use std::collections::BTreeSet;
#[cfg(feature = "documents")]
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(feature = "documents")]
use entelechy_documents::Event;
use entelechy_graph::{EvaluateError, Report};
use entelechy_kernel::Context;

use super::{Backing, Session, bundled, no_scene};

impl Session {
    /// Makes `node.port` readable when it was let go cold, skipped by an
    /// offloaded audio cone, or deferred by a headless [`Session::step_state`]:
    /// runs a pure non-committing trial under the last frame's context without
    /// disturbing committed state or the real-time sound worker.
    pub fn warm(
        &mut self,
        node: &entelechy_graph::NodeId,
        port: &str,
    ) -> Result<(), EvaluateError> {
        let (producer, port_name) = self.producer(node, port);
        let producer = self
            .world
            .evaluator
            .resolve_port_alias(&producer, &port_name)
            .map(|(n, _)| n)
            .unwrap_or(producer);
        if self.has_evaluated && self.world.evaluator.outputs_deferred() {
            self.repin();
            let graph = self
                .world
                .backing
                .shared_graph()
                .cloned()
                .ok_or_else(no_scene)?;
            let mut context = self.last_context;
            let is_sound_target = self.is_offloaded_node(&producer)
                || self
                    .sound_output_name()
                    .and_then(|name| self.output_source(Some(name)))
                    .is_some_and(|(sound_node, sound_port)| {
                        let (sound_prod, _) = self.producer(&sound_node, &sound_port);
                        sound_prod == producer
                    });
            if context.rate <= 0.0 && is_sound_target {
                context.rate = 48_000.0;
            }
            return self.world.evaluator.materialize_deferred_for_reading(
                &graph,
                &mut self.runtime,
                self.world.backing.handles(),
                &context,
                self.world.backing.params(),
                &producer,
            );
        }
        if self.world.evaluator.is_cold(&producer) {
            let graph = self.world.backing.graph().ok_or_else(no_scene)?;
            let context = self.last_context;
            return self.world.evaluator.warm_for_reading(
                graph,
                &mut self.runtime,
                self.world.backing.handles(),
                &context,
                self.world.backing.params(),
                &producer,
            );
        }
        if self.has_evaluated && self.is_offloaded_node(&producer) {
            let refresh = self.offloaded_nodes();
            let graph = self.world.backing.graph().ok_or_else(no_scene)?;
            let mut context = self.last_context;
            if context.rate <= 0.0 {
                context.rate = 48_000.0;
            }
            return self.world.evaluator.materialize_for_reading(
                graph,
                &mut self.runtime,
                self.world.backing.handles(),
                &context,
                self.world.backing.params(),
                &producer,
                &refresh,
            );
        }
        Ok(())
    }

    /// Waits for every `async` node's run and takes it in; see
    /// [`entelechy_graph::Evaluator::settle`].
    pub fn settle(&mut self) -> Result<Vec<entelechy_graph::NodeId>, EvaluateError> {
        self.world.evaluator.settle(&mut self.runtime)
    }

    /// Whether any `async` node's run is still going.
    pub fn has_running(&self) -> bool {
        self.world.evaluator.has_running()
    }

    /// Whether the session has no background work in flight: no `async`
    /// node running, no fused Kernel preparing, and no scene waiting to
    /// prepare or land.
    pub fn is_quiescent(&self) -> bool {
        !self.world.evaluator.has_running()
            && !self.world.evaluator.has_pending_fusions()
            && self.preparing_left() == 0
            && !self.scene_waiting()
    }

    /// Whether any node reached by a frame (`demand` `None`) or by a state
    /// step (`demand` `Some`) reads the clock (`time.read`) or a timed
    /// image sequence.
    pub fn reads_clock_for(&self, demand: Option<&BTreeSet<entelechy_graph::NodeId>>) -> bool {
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &self.world.backing
            && !docs.scene.files().sequences.is_empty()
        {
            return true;
        }
        let Some(graph) = self.graph() else {
            return false;
        };
        let handles = self.world.backing.handles();
        let fallbacks = graph
            .fallbacks
            .iter()
            .filter(|(name, _)| !handles.contains_key(name))
            .filter_map(|(_, source)| match source {
                entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
                entelechy_graph::Source::External(_) => None,
            });
        let reached = match demand {
            None => graph.read_through(self.pins.iter().cloned().chain(fallbacks)),
            Some(extra) => {
                graph.read_state_awake(extra.iter().cloned().chain(fallbacks), &BTreeSet::new())
            }
        };
        let at = graph.index();
        reached.iter().any(|id| {
            at.get(id)
                .and_then(|idx| self.runtime.kernel(&graph.nodes[*idx].kernel))
                .is_some_and(|version| {
                    version
                        .manifest()
                        .requires
                        .contains(entelechy_abi::Capability::TimeRead)
                })
        })
    }

    pub(super) fn one_frame_in_flight(&self) {
        if self.runtime.has_device() {
            self.runtime.settle_device();
        }
    }

    /// Whether later evaluations overlap the device's work on the frame
    /// before; see [`entelechy_graph::Evaluator::set_overlap`].
    pub fn set_overlap(&mut self, on: bool) -> Result<(), EvaluateError> {
        let set = self.world.evaluator.set_overlap(on, &mut self.runtime);
        self.tally();
        set
    }

    /// Whether evaluations overlap ([`Session::set_overlap`]).
    pub fn overlaps(&self) -> bool {
        self.world.evaluator.overlaps()
    }

    /// Whether frames are clocked on the device as they run; see
    /// [`entelechy_kernel::Runtime::set_clocked`].
    pub fn set_clocked(&mut self, on: bool) {
        self.runtime.set_clocked(on);
        if !on {
            self.node_clock.clear();
        }
    }

    /// Whether asynchronous device frame clocking is active.
    pub fn is_clocked(&self) -> bool {
        self.runtime.is_clocked()
    }

    /// Clock source backing asynchronous device timings (`"gpu_timestamp"` or
    /// `"queue_wait"`), or `None` when unclocked / CPU.
    pub fn device_clock_source(&self) -> Option<&'static str> {
        self.runtime.device_clock_source()
    }

    /// The device's busy time for the latest clocked frame this session ran.
    pub fn frame_device_time(&self) -> Option<std::time::Duration> {
        if !self.is_clocked() {
            return None;
        }
        if !self.node_clock.is_empty() {
            return self.device_times().map(|times| times.busy);
        }
        self.runtime.frame_device_time()
    }

    /// The latest clocked frame the device has done for this session, node by
    /// node. On a warm device shared by multiple sessions (e.g. Multiverse
    /// branches), matches only frames ended by this session.
    pub fn device_times(&self) -> Option<crate::DeviceTimes> {
        if !self.is_clocked() {
            return None;
        }
        let frames = self.runtime.clocked_frames();
        self.node_clock.latest_times(&frames)
    }

    /// How long callers have been blocked on the device's work in all.
    pub fn device_waited(&self) -> std::time::Duration {
        self.runtime.device_waited()
    }

    /// Confirms the frame in flight, if any; see
    /// [`entelechy_graph::Evaluator::confirm`].
    pub fn confirm(&mut self) -> Result<(), EvaluateError> {
        let confirmed = self.world.evaluator.confirm(&mut self.runtime);
        self.tally();
        #[cfg(feature = "documents")]
        self.write_confirmed();
        self.write_bundled_confirmed();
        confirmed
    }

    pub(super) fn tally(&mut self) {
        let taken = self.world.evaluator.take_taken_back();
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.history.taken_back(taken);
        }
        #[cfg(not(feature = "documents"))]
        let _ = taken;
    }

    pub(super) fn before_tick(&mut self, time: f64, force_wait: bool) {
        #[cfg(not(feature = "documents"))]
        let _ = time;
        #[cfg(feature = "documents")]
        self.place_by_rows();
        if force_wait || !self.world.evaluator.overlaps() {
            self.one_frame_in_flight();
        }
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing
            && !docs.scene.files().sequences.is_empty()
        {
            let store = Arc::clone(docs.scene.store());
            docs.inputs
                .select_frames(store.as_ref(), self.runtime.host_mut(), time);
        }
        self.hold_progress();
        self.repin();
        self.await_written();
    }

    pub(super) fn after_tick_committed(&mut self) {
        self.failing = None;
        self.has_evaluated = true;
        self.eval_frames = self.eval_frames.wrapping_add(1);
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &mut self.world.backing {
            docs.history.ran();
        }
        self.feed_fonts();
        #[cfg(feature = "documents")]
        {
            self.feed_file_nodes();
            self.feed_field_nodes();
        }
        self.let_go_of_input_copies();
    }

    /// Evaluates the current graph under `context`.
    pub fn evaluate(&mut self, context: &Context) -> Result<Report, EvaluateError> {
        self.before_tick(context.time, false);
        self.last_context = *context;
        let current = self
            .world
            .backing
            .shared_graph()
            .cloned()
            .ok_or_else(no_scene)?;
        let graph = match &self.audio_offload {
            Some((for_graph, main_graph)) if Arc::ptr_eq(for_graph, &current) => {
                Arc::clone(main_graph)
            }
            _ => current,
        };
        let evaluated = self.world.evaluator.evaluate(
            &graph,
            &mut self.runtime,
            self.world.backing.handles(),
            context,
            self.world.backing.params(),
        );
        let report = match evaluated {
            Ok(report) => report,
            Err(error) => {
                self.tally();
                let error = self.with_refusal(error);
                self.failing = Some(self.told(&error));
                return Err(error);
            }
        };
        self.after_tick_committed();
        if let Some(frame) = self.runtime.end_frame() {
            self.node_clock.ended(frame, report.clocked.clone());
        }
        self.written_after(&report);
        #[cfg(feature = "documents")]
        self.follow_rows();
        self.last_report = Some(report.clone());
        Ok(report)
    }

    pub(super) fn written_after(&mut self, report: &Report) {
        match &mut self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => {
                if !docs.scene.files().writes.is_empty() {
                    docs.writes
                        .ask(&docs.scene.files().writes, &report.outputs, &self.runtime);
                    self.write_confirmed();
                }
                if let Backing::Documents(docs) = &self.world.backing {
                    self.board.after(
                        docs.scene
                            .files()
                            .presented
                            .iter()
                            .filter(|p| p.device == crate::devices::CLIPBOARD)
                            .map(|p| p.output.as_str()),
                        report,
                        &mut self.runtime,
                    );
                }
            }
            Backing::Bundled(b) => {
                self.board.after(
                    b.presented
                        .iter()
                        .filter(|(_, dev)| dev == crate::devices::CLIPBOARD)
                        .map(|(out, _)| out.as_str()),
                    report,
                    &mut self.runtime,
                );
                if !b.saves.is_empty() {
                    self.ask_bundled_saves(&report.outputs);
                    self.write_bundled_confirmed();
                }
            }
        }
    }

    /// A failed evaluation as it is said: a node that ran others fused
    /// into it names them, as the fault may be any of theirs.
    pub fn told(&self, error: &EvaluateError) -> String {
        let said = error.to_string();
        let EvaluateError::Execution { node, .. } = error else {
            return said;
        };
        let parts = self.world.evaluator.fused_parts(node);
        if parts.is_empty() {
            return said;
        }
        let parts: Vec<String> = parts.iter().map(|part| format!("`{part}`")).collect();
        format!(
            "{said} (it ran {} fused into it: the fault may be any of theirs)",
            parts.join(", ")
        )
    }

    pub(super) fn with_refusal(&self, error: EvaluateError) -> EvaluateError {
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &self.world.backing
            && let EvaluateError::UnknownKernel {
                node,
                kernel,
                near,
                refused: None,
            } = error
        {
            let refused = docs.kernels.refused(&kernel).map(str::to_owned);
            return EvaluateError::UnknownKernel {
                node,
                kernel,
                near,
                refused,
            };
        }
        error
    }

    pub(super) fn hold_progress(&mut self) {
        match &mut self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => {
                if !docs
                    .scene
                    .files()
                    .feeds
                    .iter()
                    .any(|feed| feed.device == crate::devices::PROGRESS)
                {
                    return;
                }
                let own = self.runtime.progress();
                let progresses = docs.scene.files().fed_by(crate::devices::PROGRESS);
                let already = progresses.iter().all(|name| docs.inputs.holds(name));
                let inputs = &mut docs.inputs;
                let said = self.watched.sync(
                    &progresses,
                    already,
                    &own,
                    self.runtime.host_mut(),
                    |host, name, h| inputs.hold(host, name, h),
                );
                docs.later
                    .extend(said.into_iter().map(|why| Event::Rejected {
                        path: PathBuf::from(crate::devices::PROGRESS),
                        error: crate::Diagnostic::new(why),
                    }));
            }
            Backing::Bundled(b) => {
                if !b
                    .feeds
                    .iter()
                    .any(|(_, dev)| dev == crate::devices::PROGRESS)
                {
                    return;
                }
                let own = self.runtime.progress();
                let progresses: Vec<String> = b
                    .feeds
                    .iter()
                    .filter(|(_, dev)| dev == crate::devices::PROGRESS)
                    .map(|(inp, _)| inp.clone())
                    .collect();
                let already = progresses.iter().all(|name| b.handles.contains_key(name));
                let handles = &mut b.handles;
                let said = self.watched.sync(
                    &progresses,
                    already,
                    &own,
                    self.runtime.host_mut(),
                    |host, name, h| bundled::hold_in(handles, host, name, h),
                );
                b.said
                    .extend(said.into_iter().map(|why| format!("progress: {why}")));
            }
        }
    }

    /// Keeps what `node` names materialized so it can be read.
    pub fn pin(&mut self, node: entelechy_graph::NodeId) {
        if !self.pins.contains(&node) {
            self.pins.push(node);
            self.repin_at = None;
        }
        self.repin();
    }

    /// What would execute right now, in order, with fusion applied.
    pub fn plan(&mut self) -> Result<Vec<entelechy_graph::PlanEntry>, EvaluateError> {
        if self.is_audio_offloaded() {
            self.repin_at = None;
        }
        self.repin();
        let graph = self
            .world
            .backing
            .shared_graph()
            .cloned()
            .ok_or_else(no_scene)?;
        let mut context = self.last_context;
        if context.window == [0.0, 0.0]
            && let Some((size, scale)) = self.window
        {
            context.window = size;
            context.scale = scale;
        }
        self.world.evaluator.plan_summary(
            &graph,
            &mut self.runtime,
            self.world.backing.handles(),
            self.world.backing.params(),
            &context,
        )
    }

    /// Lets fusion have what `node` names back.
    pub fn unpin(&mut self, node: &entelechy_graph::NodeId) {
        self.pins.retain(|pinned| pinned != node);
        for inner in self.pinned_by(node) {
            self.world.evaluator.unpin(&inner);
        }
        self.repin_at = None;
    }

    pub(super) fn pinned_by(&self, name: &entelechy_graph::NodeId) -> Vec<entelechy_graph::NodeId> {
        let graph = self.graph();
        let last = graph
            .and_then(|graph| {
                graph
                    .repeated
                    .iter()
                    .find(|(repeated, _)| *repeated == name.0)
            })
            .map_or_else(|| name.clone(), |(_, last)| last.clone());
        let name = &last;
        let placed = graph.and_then(|graph| graph.placed.iter().find(|(id, _)| *id == name.0));
        match placed {
            Some((_, outputs)) => outputs
                .iter()
                .filter_map(|(_, source)| match source {
                    entelechy_graph::Source::Node { node, .. } => Some(node.clone()),
                    entelechy_graph::Source::External(_) => None,
                })
                .collect(),
            None => vec![name.clone()],
        }
    }

    pub(super) fn repin(&mut self) {
        let key = (!self.scene_waiting())
            .then(|| self.world.backing.shared_graph().cloned())
            .flatten();
        if let (Some(current), Some(cached)) = (&key, &self.repin_at)
            && Arc::ptr_eq(current, cached)
        {
            return;
        }
        for name in self.pins.clone() {
            for node in self.pinned_by(&name) {
                self.world.evaluator.pin(node);
            }
        }
        for node in self.fed_sources() {
            self.world.evaluator.pin(node);
        }
        for node in self.written_sources() {
            self.world.evaluator.pin(node);
        }
        #[cfg(feature = "documents")]
        if let Backing::Documents(docs) = &self.world.backing {
            let rows = docs.scene.times_rows();
            for (row, _) in rows {
                let source = entelechy_graph::NodeId(row.source.0.as_str().into());
                for node in self.pinned_by(&source) {
                    self.world.evaluator.pin(node);
                }
            }
        }
        let mut host_out_names = BTreeSet::new();
        for device in [
            crate::devices::CLIPBOARD,
            crate::devices::SOUND,
            crate::devices::POINTER_TIP,
        ] {
            if let Some(out_name) = self.world.backing.presented_output(device) {
                host_out_names.insert(out_name.to_owned());
            }
        }
        self.world.evaluator.set_host_outputs(host_out_names);
        self.repin_at = key;
    }

    pub(super) fn await_written(&mut self) {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => {
                let writes = &docs.scene.files().writes;
                self.world
                    .evaluator
                    .await_outputs(writes.iter().map(|write| write.output.as_str()));
            }
            Backing::Bundled(b) => {
                self.world
                    .evaluator
                    .await_outputs(b.saves.iter().map(|save| save.output.as_str()));
            }
        }
    }

    pub(super) fn written_sources(&self) -> Vec<entelechy_graph::NodeId> {
        let Some(graph) = self.graph() else {
            return Vec::new();
        };
        let resolve =
            |output_name: &str| match graph.outputs.iter().find(|(name, _)| name == output_name)? {
                (_, entelechy_graph::Source::Node { node, port }) => {
                    Some(self.producer(node, port).0)
                }
                (_, entelechy_graph::Source::External(_)) => None,
            };
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => docs
                .scene
                .files()
                .writes
                .iter()
                .filter_map(|write| resolve(&write.output))
                .collect(),
            Backing::Bundled(b) => b
                .saves
                .iter()
                .filter_map(|save| resolve(&save.output))
                .collect(),
        }
    }

    pub(super) fn fed_sources(&self) -> Vec<entelechy_graph::NodeId> {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(docs) => {
                let files = docs.scene.files();
                files
                    .fonts
                    .iter()
                    .map(|font| &font.codes)
                    .chain(files.file_nodes.iter().map(|node| &node.paths))
                    .chain(files.field_nodes.iter().map(|node| &node.paths))
                    .filter_map(|source| match source {
                        entelechy_graph::Source::Node { node, port } => {
                            Some(self.producer(node, port).0)
                        }
                        entelechy_graph::Source::External(_) => None,
                    })
                    .collect()
            }
            Backing::Bundled(b) => b
                .fonts
                .iter()
                .filter_map(|font| match &font.atlas.codes {
                    entelechy_graph::Source::Node { node, port } => {
                        Some(self.producer(node, port).0)
                    }
                    entelechy_graph::Source::External(_) => None,
                })
                .collect(),
        }
    }

    pub(super) fn feed_fonts(&mut self) {
        match &self.world.backing {
            #[cfg(feature = "documents")]
            Backing::Documents(_) => self.feed_document_fonts(),
            Backing::Bundled(_) => self.feed_bundled_fonts(),
        }
    }
}
